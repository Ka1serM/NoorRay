#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <format>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "DiffRenderer.Tests/Tests.h"
#include "DiffRenderer/Methods/GaussianSplatting/Shaders/TileSplatting.h"
#include "DiffRenderer/Training/PrefixScan.h"
#include "DiffRenderer/Training/RadixSort.h"
#include "FasterSplatting.slang.h"

namespace DiffRenderer::Tests {

using namespace NoorRHI;

namespace {

constexpr std::uint32_t tileSize = 8;
constexpr std::uint32_t bucketSize = 32;
constexpr std::uint32_t width = 64;
constexpr std::uint32_t height = 48;
constexpr std::uint32_t tilesX = width / tileSize;
constexpr std::uint32_t tilesY = height / tileSize;
constexpr std::size_t pixels = std::size_t{width} * height;
constexpr std::uint32_t count = 24;
constexpr std::uint32_t instanceCapacity = count * tilesX * tilesY;
constexpr std::size_t checkpointCount = (std::size_t{instanceCapacity} / bucketSize + tilesX * tilesY + 1) * tileSize * tileSize;
constexpr std::uint32_t gradientsPerSplat = 9;
constexpr int trials = 8;
constexpr float epsilon = 5e-4f;
constexpr double tolerance = 0.005;
constexpr float jumpThreshold = 5e-5f;

struct Group {
    std::string_view name;
    std::uint32_t stride;
    float center;
    float spread;
};

//! Gaussians about ten pixels wide keep the compensation that Faster-GS detaches within a few thousandths of one, below the tolerance.
constexpr std::array<Group, 6> groups{{{"means", 3, 0.0f, 0.5f},
                                       {"features dc", 3, 0.4f, 0.8f},
                                       {"features rest", 45, 0.0f, 0.3f},
                                       {"opacities", 1, 0.0f, 1.0f},
                                       {"scales", 3, -0.8f, 0.2f},
                                       {"rotations", 4, 0.3f, 1.0f}}};

using Gaussians = std::array<std::vector<float>, 6>;

class SplatKernel {
public:
    Result open(Device& target) {
        device = &target;
        for (auto [pipeline, shader] : std::array<std::pair<ComputePipeline*, const Shader*>, 9>{{{&preprocess, &FasterSplatting::preprocess},
                                                                                                  {&gatherTiles, &FasterSplatting::gatherTiles},
                                                                                                  {&countInstances, &FasterSplatting::countInstances},
                                                                                                  {&duplicateKeys, &FasterSplatting::duplicateKeys},
                                                                                                  {&clearRanges, &FasterSplatting::clearRanges},
                                                                                                  {&identifyRanges, &FasterSplatting::identifyRanges},
                                                                                                  {&blend, &FasterSplatting::blend},
                                                                                                  {&blendBackward, &FasterSplatting::blendBackward},
                                                                                                  {&preprocessBackward, &FasterSplatting::preprocessBackward}}})
            if (Result opened = check(pipeline->open(target, *shader)); !opened)
                return opened;
        for (std::size_t group = 0; group < groups.size(); ++group) {
            for (Buffer<float>* buffer : {&parameters[group], &gradients[group]})
                if (Result opened = check(buffer->open(target, std::size_t{count} * groups[group].stride)); !opened)
                    return opened;
            if (Result opened = check(gradientReadbacks[group].open(target, std::size_t{count} * groups[group].stride)); !opened)
                return opened;
        }
        for (std::expected<void, Error> step : {scan.open(target, count),
                                                sort.open(target, instanceCapacity),
                                                depthSort.open(target, count),
                                                depthKeys.open(target, count),
                                                depthOrder.open(target, count),
                                                checkpoints.open(target, checkpointCount),
                                                projected.open(target, count),
                                                conics.open(target, count),
                                                colors.open(target, std::size_t{count} * 3),
                                                tilesTouched.open(target, count),
                                                offsets.open(target, count),
                                                keys.open(target, instanceCapacity),
                                                values.open(target, instanceCapacity),
                                                instanceCounts.open(target, 2),
                                                ranges.open(target, std::size_t{tilesX} * tilesY * 2),
                                                image.open(target, pixels * 3),
                                                finalTransmittance.open(target, pixels),
                                                lastContributors.open(target, pixels),
                                                imageGradient.open(target, pixels * 3),
                                                splatGradients.open(target, std::size_t{count} * gradientsPerSplat),
                                                imageReadback.open(target, pixels * 3)})
            if (!step)
                return check(step);
        return {};
    }

    std::expected<std::vector<float>, std::string> render(const Gaussians& gaussians) {
        if (Result uploaded = upload(gaussians); !uploaded)
            return std::unexpected(uploaded.error());
        CommandList list(*device);
        if (Result recorded = recordForward(list); !recorded)
            return std::unexpected(recorded.error());
        list.download(image, imageReadback);
        if (Result submitted = submit(*device, std::move(list)); !submitted)
            return std::unexpected(submitted.error());
        const std::expected<std::span<const float>, Error> colours = imageReadback.read();
        if (!colours)
            return std::unexpected(colours.error().message);
        return std::vector<float>(colours->begin(), colours->end());
    }

    //! The weights are dL/dimage; the result is dL/d of every parameter of each group.
    std::expected<Gaussians, std::string> differentiate(const Gaussians& gaussians, const std::span<const float> weights) {
        if (Result uploaded = upload(gaussians); !uploaded)
            return std::unexpected(uploaded.error());
        if (Result uploaded = check(imageGradient.upload(weights)); !uploaded)
            return std::unexpected(uploaded.error());
        CommandList list(*device);
        if (Result recorded = recordForward(list); !recorded)
            return std::unexpected(recorded.error());
        const TileSplatting::Arguments arguments = getArguments(count);
        list.dispatch(blendBackward, {width, height}, arguments);
        list.dispatch(preprocessBackward, {count}, arguments);
        for (std::size_t group = 0; group < groups.size(); ++group)
            list.download(gradients[group], gradientReadbacks[group]);
        if (Result submitted = submit(*device, std::move(list)); !submitted)
            return std::unexpected(submitted.error());
        Gaussians result;
        for (std::size_t group = 0; group < groups.size(); ++group) {
            const std::expected<std::span<const float>, Error> read = gradientReadbacks[group].read();
            if (!read)
                return std::unexpected(read.error().message);
            result[group].assign(read->begin(), read->end());
        }
        return result;
    }

private:
    Result upload(const Gaussians& gaussians) {
        for (std::size_t group = 0; group < groups.size(); ++group)
            if (Result uploaded = check(parameters[group].upload(std::span<const float>(gaussians[group]))); !uploaded)
                return uploaded;
        return {};
    }

    Result recordForward(CommandList& list) {
        const TileSplatting::Arguments arguments = getArguments(count);
        list.dispatch(preprocess, {count}, arguments);
        if (Result sorted = check(depthSort.record(list, depthKeys.getPtr(), depthOrder.getPtr(), count, 32)); !sorted)
            return sorted;
        list.dispatch(gatherTiles, {count}, arguments);
        if (Result scanned = check(scan.record(list, offsets.getPtr(), offsets.getPtr(), count)); !scanned)
            return scanned;
        list.dispatch(countInstances, {1}, arguments);
        list.dispatch(duplicateKeys, {count}, arguments);
        if (Result sorted =
                check(sort.record(list, keys.getPtr(), values.getPtr(), instanceCapacity, std::bit_width(tilesX * tilesY), instanceCounts.getPtr()));
            !sorted)
            return sorted;
        list.dispatch(clearRanges, {tilesX * tilesY}, arguments);
        list.dispatch(identifyRanges, {instanceCapacity}, getArguments(instanceCapacity));
        list.dispatch(blend, {width, height}, arguments);
        return {};
    }

    static TileSplatting::Parameters getPointers(const std::array<Buffer<float>, 6>& buffers) {
        return {buffers[0].getPtr(), buffers[1].getPtr(), buffers[2].getPtr(), buffers[3].getPtr(), buffers[4].getPtr(), buffers[5].getPtr()};
    }

    TileSplatting::Arguments getArguments(const std::uint32_t threads) const {
        TileSplatting::Arguments arguments{};
        arguments.view = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 3}}, {64.0f, 64.0f, 32.0f, 24.0f}, {0.2f, 0.5f, 0.7f, 0}, width, height, tilesX, tilesY};
        arguments.parameters = getPointers(parameters);
        arguments.gradients = getPointers(gradients);
        arguments.projected = projected.getPtr();
        arguments.conics = conics.getPtr();
        arguments.colors = colors.getPtr();
        arguments.tilesTouched = tilesTouched.getPtr();
        arguments.offsets = offsets.getPtr();
        arguments.keys = keys.getPtr();
        arguments.values = values.getPtr();
        arguments.depthKeys = depthKeys.getPtr();
        arguments.depthOrder = depthOrder.getPtr();
        arguments.checkpoints = checkpoints.getPtr();
        arguments.instanceCount = instanceCounts.getPtr();
        arguments.instanceTotal = instanceCounts.getPtr() + 1;
        arguments.ranges = ranges.getPtr();
        arguments.image = image.getPtr();
        arguments.finalTransmittance = finalTransmittance.getPtr();
        arguments.lastContributors = lastContributors.getPtr();
        arguments.imageGradient = imageGradient.getPtr();
        arguments.splatGradients = splatGradients.getPtr();
        arguments.count = count;
        arguments.threads = threads;
        arguments.instanceCapacity = instanceCapacity;
        arguments.shDegree = 3;
        arguments.accumulate = 0;
        return arguments;
    }

    Device* device = nullptr;
    ComputePipeline preprocess;
    ComputePipeline gatherTiles;
    ComputePipeline countInstances;
    ComputePipeline duplicateKeys;
    ComputePipeline clearRanges;
    ComputePipeline identifyRanges;
    ComputePipeline blend;
    ComputePipeline blendBackward;
    ComputePipeline preprocessBackward;
    Training::PrefixScan scan;
    Training::RadixSort sort;
    Training::RadixSort depthSort;
    std::array<Buffer<float>, 6> parameters;
    std::array<Buffer<float>, 6> gradients;
    std::array<Readback<float>, 6> gradientReadbacks;
    Buffer<float4> projected;
    Buffer<float4> conics;
    Buffer<float> colors;
    Buffer<uint> tilesTouched;
    Buffer<uint> offsets;
    Buffer<uint> keys;
    Buffer<uint> values;
    Buffer<uint> depthKeys;
    Buffer<uint> depthOrder;
    Buffer<float4> checkpoints;
    Buffer<uint> instanceCounts;
    Buffer<uint> ranges;
    Buffer<float> image;
    Buffer<float> finalTransmittance;
    Buffer<uint> lastContributors;
    Buffer<float> imageGradient;
    Buffer<Atomic<float>> splatGradients;
    Readback<float> imageReadback;
};

//! A pixel jumps where its second difference lies far above that of a smooth pixel, as at an order swap, a tile cutoff or the alpha threshold.
std::size_t maskJumps(const std::span<const float> high, const std::span<const float> middle, const std::span<const float> low, std::vector<float>& weights) {
    std::size_t masked = 0;
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        bool jumps = false;
        for (std::size_t index = pixel * 3; index < pixel * 3 + 3; ++index)
            jumps |= std::abs(high[index] - 2.0f * middle[index] + low[index]) > jumpThreshold;
        if (!jumps)
            continue;
        std::fill_n(weights.begin() + static_cast<std::ptrdiff_t>(pixel * 3), 3, 0.0f);
        ++masked;
    }
    return masked;
}

}

//! Checks the gradient of each parameter group of Faster-GS against central differences along random directions, without pixels that jump.
Result testFasterSplatting(Device& device) {
    SplatKernel kernel;
    if (Result opened = kernel.open(device); !opened)
        return opened;
    std::mt19937 random(17);
    std::normal_distribution<float> normal;
    Gaussians gaussians;
    for (std::size_t group = 0; group < groups.size(); ++group) {
        gaussians[group].resize(std::size_t{count} * groups[group].stride);
        for (float& value : gaussians[group])
            value = groups[group].center + groups[group].spread * normal(random);
    }
    const auto middle = kernel.render(gaussians);
    if (!middle)
        return std::unexpected(middle.error());
    std::vector<float> weights(pixels * 3);
    for (std::size_t index = 0; index < weights.size(); ++index)
        weights[index] = 1.0f + 0.5f * std::sin(static_cast<float>(index) * 0.013f);
    std::string failures;
    for (std::size_t group = 0; group < groups.size(); ++group) {
        double error = 0.0;
        double scale = 0.0;
        std::size_t masked = 0;
        for (int trial = 0; trial < trials; ++trial) {
            Gaussians high = gaussians;
            Gaussians low = gaussians;
            std::vector<float> direction(gaussians[group].size());
            for (std::size_t index = 0; index < direction.size(); ++index) {
                direction[index] = normal(random);
                high[group][index] += epsilon * direction[index];
                low[group][index] -= epsilon * direction[index];
            }
            const auto highRender = kernel.render(high);
            if (!highRender)
                return std::unexpected(highRender.error());
            const auto lowRender = kernel.render(low);
            if (!lowRender)
                return std::unexpected(lowRender.error());
            std::vector<float> smoothWeights = weights;
            masked += maskJumps(*highRender, *middle, *lowRender, smoothWeights);
            double difference = 0.0;
            for (std::size_t index = 0; index < smoothWeights.size(); ++index)
                difference += (static_cast<double>((*highRender)[index]) - (*lowRender)[index]) * smoothWeights[index];
            const double numeric = difference / (2.0 * static_cast<double>(epsilon));
            const auto gradient = kernel.differentiate(gaussians, smoothWeights);
            if (!gradient)
                return std::unexpected(gradient.error());
            double analytic = 0.0;
            for (std::size_t index = 0; index < direction.size(); ++index)
                analytic += static_cast<double>((*gradient)[group][index]) * static_cast<double>(direction[index]);
            error += (analytic - numeric) * (analytic - numeric);
            scale += numeric * numeric;
        }
        const double relative = std::sqrt(error / scale);
        const double share = static_cast<double>(masked) / (static_cast<double>(trials) * pixels);
        std::println("{:<16} relative error {:.4f}, {:.2f} % of the pixels jump", groups[group].name, relative, share * 100.0);
        if (!(relative < tolerance))
            failures += std::format("{} {:.4f} ", groups[group].name, relative);
    }
    if (!failures.empty())
        return std::unexpected("the gradient differs from finite differences: " + failures);
    return {};
}

}
