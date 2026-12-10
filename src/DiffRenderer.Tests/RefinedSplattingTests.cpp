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
#include "RefinedSplatting.slang.h"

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
constexpr std::size_t checkpointCount = (std::size_t{instanceCapacity} / bucketSize + tilesX * tilesY + 1) * tileSize * tileSize * 2;
constexpr std::uint32_t poseSums = 12;
constexpr std::uint32_t gradientsPerSplat = 12;
constexpr int trials = 8;
constexpr float epsilon = 5e-4f;
constexpr double tolerance = 0.005;
constexpr float jumpThreshold = 5e-5f;
//! The weight decay of the log gains and the thresholds of the normal loss in TileRendering.slang, which the loss on the CPU repeats.
constexpr float exposureDecay = 0.002f;
constexpr float minNormalAlpha = 0.001f;
constexpr float minPriorLength = 0.5f;
constexpr float minNormalLength = 0.1f;
constexpr std::array<float, 6> poseDelta{0.03f, -0.02f, 0.04f, 0.05f, -0.04f, 0.02f};
constexpr std::array<float, 3> logGain{0.15f, -0.1f, 0.05f};

struct Group {
    std::uint32_t stride;
    float center;
    float spread;
};

//! The means sit about the origin three units in front of the camera; large SH rest coefficients make the view direction count.
constexpr std::array<Group, 6> groups{{{3, 0.0f, 0.5f}, {3, 0.4f, 0.8f}, {45, 0.0f, 0.3f}, {1, 0.0f, 1.0f}, {3, -1.2f, 0.4f}, {4, 0.3f, 1.0f}}};

struct Render {
    std::vector<float> image;
    std::vector<float> normals;
};

struct Gradients {
    std::array<float, 6> pose{};
    std::array<float, 3> exposure{};
};

class SplatKernel {
public:
    Result open(Device& target) {
        device = &target;
        for (auto [pipeline, shader] : std::array<std::pair<ComputePipeline*, const Shader*>, 14>{{{&begin, &RefinedSplatting::begin},
                                                                                                   {&preprocess, &RefinedSplatting::preprocess},
                                                                                                   {&gatherTiles, &RefinedSplatting::gatherTiles},
                                                                                                   {&countInstances, &RefinedSplatting::countInstances},
                                                                                                   {&duplicateKeys, &RefinedSplatting::duplicateKeys},
                                                                                                   {&clearRanges, &RefinedSplatting::clearRanges},
                                                                                                   {&identifyRanges, &RefinedSplatting::identifyRanges},
                                                                                                   {&blend, &RefinedSplatting::blend},
                                                                                                   {&expose, &RefinedSplatting::expose},
                                                                                                   {&normalLoss, &RefinedSplatting::normalLoss},
                                                                                                   {&exposeBackward, &RefinedSplatting::exposeBackward},
                                                                                                   {&blendBackward, &RefinedSplatting::blendBackward},
                                                                                                   {&preprocessBackward, &RefinedSplatting::preprocessBackward},
                                                                                                   {&finish, &RefinedSplatting::finish}}})
            if (Result opened = check(pipeline->open(target, *shader)); !opened)
                return opened;
        for (std::size_t group = 0; group < groups.size(); ++group)
            for (Buffer<float>* buffer : {&parameters[group], &gradients[group]})
                if (Result opened = check(buffer->open(target, std::size_t{count} * groups[group].stride)); !opened)
                    return opened;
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
                                                gradientSums.open(target, count),
                                                gradientCounts.open(target, count),
                                                normals.open(target, std::size_t{count} * 3),
                                                normalImage.open(target, pixels * 3),
                                                normalGradient.open(target, pixels * 3),
                                                frame.open(target, 1),
                                                sums.open(target, poseSums + 3),
                                                poses.open(target, 6),
                                                poseGradient.open(target, 6),
                                                exposures.open(target, 3),
                                                exposureGradient.open(target, 3),
                                                normalTarget.open(target, pixels),
                                                alphaTarget.open(target, pixels),
                                                imageReadback.open(target, pixels * 3),
                                                normalReadback.open(target, pixels * 3),
                                                poseReadback.open(target, 6),
                                                exposureReadback.open(target, 3)})
            if (!step)
                return check(step);
        return {};
    }

    Result setScene(const std::array<std::vector<float>, 6>& gaussians, const std::span<const uint> priors) {
        for (std::size_t group = 0; group < groups.size(); ++group)
            if (Result uploaded = check(parameters[group].upload(std::span<const float>(gaussians[group]))); !uploaded)
                return uploaded;
        return check(normalTarget.upload(priors));
    }

    std::expected<Render, std::string> render(const std::span<const float> pose, const std::span<const float> gain) {
        if (Result uploaded = upload(pose, gain); !uploaded)
            return std::unexpected(uploaded.error());
        CommandList list(*device);
        if (Result recorded = recordForward(list); !recorded)
            return std::unexpected(recorded.error());
        list.download(image, imageReadback);
        list.download(normalImage, normalReadback);
        if (Result submitted = submit(*device, std::move(list)); !submitted)
            return std::unexpected(submitted.error());
        const std::expected<std::span<const float>, Error> colours = imageReadback.read();
        if (!colours)
            return std::unexpected(colours.error().message);
        const std::expected<std::span<const float>, Error> rendered = normalReadback.read();
        if (!rendered)
            return std::unexpected(rendered.error().message);
        return Render{{colours->begin(), colours->end()}, {rendered->begin(), rendered->end()}};
    }

    //! The image weights are dL/dimage; the alphas of the target weight the normal loss.
    std::expected<Gradients, std::string> differentiate(const std::span<const float> weights, const std::span<const uint> alphas, const float scale) {
        normalScale = scale;
        if (Result uploaded = check(imageGradient.upload(weights)); !uploaded)
            return std::unexpected(uploaded.error());
        if (Result uploaded = check(alphaTarget.upload(alphas)); !uploaded)
            return std::unexpected(uploaded.error());
        if (Result uploaded = upload(poseDelta, logGain); !uploaded)
            return std::unexpected(uploaded.error());
        CommandList list(*device);
        if (Result recorded = recordForward(list); !recorded)
            return std::unexpected(recorded.error());
        const TileSplatting::Arguments arguments = getArguments(count);
        list.dispatch(normalLoss, {width, height}, arguments);
        list.dispatch(exposeBackward, {width, height}, arguments);
        list.dispatch(blendBackward, {width, height}, arguments);
        list.dispatch(preprocessBackward, {count}, arguments);
        list.dispatch(finish, {1}, arguments);
        list.download(poseGradient, poseReadback);
        list.download(exposureGradient, exposureReadback);
        if (Result submitted = submit(*device, std::move(list)); !submitted)
            return std::unexpected(submitted.error());
        const std::expected<std::span<const float>, Error> pose = poseReadback.read();
        if (!pose)
            return std::unexpected(pose.error().message);
        const std::expected<std::span<const float>, Error> exposure = exposureReadback.read();
        if (!exposure)
            return std::unexpected(exposure.error().message);
        Gradients result;
        std::ranges::copy(*pose, result.pose.begin());
        std::ranges::copy(*exposure, result.exposure.begin());
        return result;
    }

private:
    Result upload(const std::span<const float> pose, const std::span<const float> gain) {
        if (Result uploaded = check(poses.upload(pose)); !uploaded)
            return uploaded;
        return check(exposures.upload(gain));
    }

    Result recordForward(CommandList& list) {
        const TileSplatting::Arguments arguments = getArguments(count);
        list.dispatch(begin, {1}, arguments);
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
        list.dispatch(expose, {width, height}, arguments);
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
        arguments.gradientSums = gradientSums.getPtr();
        arguments.gradientCounts = gradientCounts.getPtr();
        arguments.normals = normals.getPtr();
        arguments.normalImage = normalImage.getPtr();
        arguments.normalGradient = normalGradient.getPtr();
        arguments.frame = frame.getPtr();
        arguments.refinement = {poses.getPtr(),
                                poseGradient.getPtr(),
                                exposures.getPtr(),
                                exposureGradient.getPtr(),
                                sums.getPtr(),
                                normalTarget.getPtr(),
                                alphaTarget.getPtr(),
                                normalScale,
                                1};
        arguments.count = count;
        arguments.threads = threads;
        arguments.instanceCapacity = instanceCapacity;
        arguments.shDegree = 3;
        arguments.accumulate = 0;
        return arguments;
    }

    Device* device = nullptr;
    ComputePipeline begin;
    ComputePipeline preprocess;
    ComputePipeline gatherTiles;
    ComputePipeline countInstances;
    ComputePipeline duplicateKeys;
    ComputePipeline clearRanges;
    ComputePipeline identifyRanges;
    ComputePipeline blend;
    ComputePipeline expose;
    ComputePipeline normalLoss;
    ComputePipeline exposeBackward;
    ComputePipeline blendBackward;
    ComputePipeline preprocessBackward;
    ComputePipeline finish;
    Training::PrefixScan scan;
    Training::RadixSort sort;
    Training::RadixSort depthSort;
    std::array<Buffer<float>, 6> parameters;
    std::array<Buffer<float>, 6> gradients;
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
    Buffer<float> gradientSums;
    Buffer<float> gradientCounts;
    Buffer<float> normals;
    Buffer<float> normalImage;
    Buffer<float> normalGradient;
    Buffer<TileSplatting::Frame> frame;
    Buffer<Atomic<float>> sums;
    Buffer<float> poses;
    Buffer<float> poseGradient;
    Buffer<float> exposures;
    Buffer<float> exposureGradient;
    Buffer<uint> normalTarget;
    Buffer<uint> alphaTarget;
    Readback<float> imageReadback;
    Readback<float> normalReadback;
    Readback<float> poseReadback;
    Readback<float> exposureReadback;
    float normalScale = 0.0f;
};

std::array<float, 3> unpackNormal(const uint packed) {
    if ((packed >> 24) == 0)
        return {};
    return {static_cast<float>(packed & 0xff) / 255.0f * 2.0f - 1.0f, static_cast<float>((packed >> 8) & 0xff) / 255.0f * 2.0f - 1.0f,
            static_cast<float>((packed >> 16) & 0xff) / 255.0f * 2.0f - 1.0f};
}

//! The alpha-weighted cosine loss of each pixel as writeNormalGradient differentiates it.
std::vector<double> getNormalLosses(const std::span<const float> rendered, const std::span<const uint> priors, const std::span<const uint> alphas,
                                    const float scale) {
    std::vector<double> losses(pixels, 0.0);
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        const double alpha = static_cast<double>(alphas[pixel] >> 24) / 255.0;
        const std::array<float, 3> prior = unpackNormal(priors[pixel]);
        const std::span<const float> normal = rendered.subspan(pixel * 3, 3);
        const double priorLength = std::sqrt(double{prior[0]} * prior[0] + double{prior[1]} * prior[1] + double{prior[2]} * prior[2]);
        const double normalLength = std::sqrt(double{normal[0]} * normal[0] + double{normal[1]} * normal[1] + double{normal[2]} * normal[2]);
        if (alpha < minNormalAlpha || priorLength < minPriorLength || normalLength < minNormalLength)
            continue;
        const double cosine = (double{prior[0]} * normal[0] + double{prior[1]} * normal[1] + double{prior[2]} * normal[2]) / (priorLength * normalLength);
        losses[pixel] = scale * alpha * (1.0 - cosine);
    }
    return losses;
}

double getDecay(const std::span<const float> gain) {
    double sum = 0.0;
    for (const float value : gain)
        sum += 0.5 * exposureDecay * double{value} * value;
    return sum;
}

//! A pixel jumps where its second difference lies far above that of a smooth pixel; a jump in either loss masks the pixel from both.
std::size_t maskJumps(const Render& high, const Render& middle, const Render& low, const std::span<const double> highLosses,
                      const std::span<const double> middleLosses, const std::span<const double> lowLosses, std::vector<float>& weights,
                      std::vector<uint>& alphas) {
    std::size_t masked = 0;
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        bool jumps = std::abs(highLosses[pixel] - 2.0 * middleLosses[pixel] + lowLosses[pixel]) > jumpThreshold;
        for (std::size_t index = pixel * 3; index < pixel * 3 + 3; ++index)
            jumps |= std::abs(high.image[index] - 2.0f * middle.image[index] + low.image[index]) > jumpThreshold;
        if (!jumps)
            continue;
        std::fill_n(weights.begin() + static_cast<std::ptrdiff_t>(pixel * 3), 3, 0.0f);
        alphas[pixel] &= 0x00ffffffu;
        ++masked;
    }
    return masked;
}

struct Case {
    std::string_view name;
    float imageWeight;
    float normalScale;
    bool pose;
};

}

//! Checks the pose and log gain gradients against central differences along random directions, without pixels that jump at an order swap or a cutoff.
Result testRefinedSplatting(Device& device) {
    SplatKernel kernel;
    if (Result opened = kernel.open(device); !opened)
        return opened;
    std::mt19937 random(11);
    std::normal_distribution<float> normal;
    std::array<std::vector<float>, 6> gaussians;
    for (std::size_t group = 0; group < groups.size(); ++group) {
        gaussians[group].resize(std::size_t{count} * groups[group].stride);
        for (float& value : gaussians[group])
            value = groups[group].center + groups[group].spread * normal(random);
    }
    std::vector<uint> priors(pixels);
    std::vector<uint> alphas(pixels);
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        std::array<float, 3> facing{0.4f * normal(random), 0.4f * normal(random), -1.0f};
        const float length = std::sqrt(facing[0] * facing[0] + facing[1] * facing[1] + facing[2] * facing[2]);
        uint packed = 0xff000000u;
        for (std::size_t axis = 0; axis < 3; ++axis)
            packed |= static_cast<uint>(std::lround((facing[axis] / length + 1.0f) * 0.5f * 255.0f)) << (8 * axis);
        priors[pixel] = packed;
        alphas[pixel] = static_cast<uint>(64 + pixel * 37 % 192) << 24;
    }
    if (Result set = kernel.setScene(gaussians, priors); !set)
        return set;
    const auto middle = kernel.render(poseDelta, logGain);
    if (!middle)
        return std::unexpected(middle.error());
    constexpr std::array<Case, 4> cases{
        {{"image pose", 1.0f, 0.0f, true}, {"image exposure", 1.0f, 0.0f, false}, {"normal pose", 0.0f, 1.0f, true}, {"normal exposure", 0.0f, 1.0f, false}}};
    std::string failures;
    for (const Case& test : cases) {
        std::vector<float> weights(pixels * 3);
        for (std::size_t index = 0; index < weights.size(); ++index)
            weights[index] = test.imageWeight * (1.0f + 0.5f * std::sin(static_cast<float>(index) * 0.013f));
        const std::vector<double> middleLosses = getNormalLosses(middle->normals, priors, alphas, test.normalScale);
        double error = 0.0;
        double scale = 0.0;
        std::size_t masked = 0;
        for (int trial = 0; trial < trials; ++trial) {
            std::array<float, 6> highPose = poseDelta;
            std::array<float, 6> lowPose = poseDelta;
            std::array<float, 3> highGain = logGain;
            std::array<float, 3> lowGain = logGain;
            const std::span<float> high = test.pose ? std::span<float>(highPose) : std::span<float>(highGain);
            const std::span<float> low = test.pose ? std::span<float>(lowPose) : std::span<float>(lowGain);
            std::vector<float> direction(high.size());
            for (std::size_t index = 0; index < direction.size(); ++index) {
                direction[index] = normal(random);
                high[index] += epsilon * direction[index];
                low[index] -= epsilon * direction[index];
            }
            const auto highRender = kernel.render(highPose, highGain);
            if (!highRender)
                return std::unexpected(highRender.error());
            const auto lowRender = kernel.render(lowPose, lowGain);
            if (!lowRender)
                return std::unexpected(lowRender.error());
            std::vector<float> smoothWeights = weights;
            std::vector<uint> smoothAlphas = alphas;
            const std::vector<double> highLosses = getNormalLosses(highRender->normals, priors, alphas, test.normalScale);
            const std::vector<double> lowLosses = getNormalLosses(lowRender->normals, priors, alphas, test.normalScale);
            masked += maskJumps(*highRender, *middle, *lowRender, highLosses, middleLosses, lowLosses, smoothWeights, smoothAlphas);
            double difference = getDecay(highGain) - getDecay(lowGain);
            for (std::size_t index = 0; index < smoothWeights.size(); ++index)
                difference += (static_cast<double>(highRender->image[index]) - lowRender->image[index]) * smoothWeights[index];
            for (std::size_t pixel = 0; pixel < pixels; ++pixel)
                if ((smoothAlphas[pixel] >> 24) != 0)
                    difference += highLosses[pixel] - lowLosses[pixel];
            const double numeric = difference / (2.0 * static_cast<double>(epsilon));
            const auto gradient = kernel.differentiate(smoothWeights, smoothAlphas, test.normalScale);
            if (!gradient)
                return std::unexpected(gradient.error());
            const std::span<const float> analyticValues = test.pose ? std::span<const float>(gradient->pose) : std::span<const float>(gradient->exposure);
            double analytic = 0.0;
            for (std::size_t index = 0; index < direction.size(); ++index)
                analytic += static_cast<double>(analyticValues[index]) * static_cast<double>(direction[index]);
            error += (analytic - numeric) * (analytic - numeric);
            scale += numeric * numeric;
        }
        const double relative = std::sqrt(error / scale);
        const double share = static_cast<double>(masked) / (static_cast<double>(trials) * pixels);
        std::println("{:<16} relative error {:.4f}, {:.2f} % of the pixels jump", test.name, relative, share * 100.0);
        if (!(relative < tolerance))
            failures += std::format("{} {:.4f} ", test.name, relative);
    }
    if (!failures.empty())
        return std::unexpected("the gradient differs from finite differences: " + failures);
    return {};
}

}
