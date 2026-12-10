#include <algorithm>
#include <array>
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
#include "DiffRenderer/Methods/SdfGrid/SdfGrid.h"
#include "DiffRenderer/Methods/SdfGrid/SurfaceKernels.h"

namespace DiffRenderer::Tests {

using namespace NoorRHI;

namespace {

constexpr std::uint32_t size = 64;
constexpr float focal = 80.0f;
constexpr std::uint32_t edge = 24;
constexpr float sphereRadius = 0.6f;
constexpr std::uint32_t environmentWidth = 32;
constexpr std::uint32_t environmentHeight = 16;
constexpr std::uint32_t interiorSamplesPerSide = 4;
constexpr std::uint32_t boundarySamplesPerSide = 32;
constexpr float sdfThreshold = 2e-4f;
constexpr float hitThreshold = 2e-5f;
constexpr float interiorHitThreshold = 1e-6f;
constexpr float rayOffset = 2e-3f;
constexpr float jumpThreshold = 0.01f;

struct Check {
    std::string_view name;
    float step;
    float tolerance;
};

float getSphere(const float x, const float y, const float z) {
    return std::sqrt((x - 0.05f) * (x - 0.05f) + (y + 0.03f) * (y + 0.03f) + (z - 0.02f) * (z - 0.02f)) - sphereRadius;
}

SurfaceRendering::Grid getGrid() {
    const float voxel = 2.0f / static_cast<float>(edge - 1);
    return {{-1.0f, -1.0f, -1.0f, voxel}, {edge, edge, edge, edge * edge * edge}};
}

class GradientFixture {
public:
    [[nodiscard]] Result open(Device& target) {
        device = &target;
        if (Result opened = check(kernels.open(target)); !opened)
            return opened;
        const SurfaceRendering::Grid grid = getGrid();
        const std::size_t texels = std::size_t{environmentWidth} * environmentHeight;
        for (std::expected<void, Error> opened :
             {sdf.open(target, grid.size.w), material.open(target, std::size_t{grid.size.w} * SurfaceRendering::materialChannels),
              environment.open(target, texels * 3), environmentRows.open(target, texels), environmentMarginal.open(target, environmentHeight),
              image.open(target, std::size_t{size} * size * 3), imageGradient.open(target, std::size_t{size} * size * 3)})
            if (Result checked = check(opened); !checked)
                return checked;
        sdfValues.resize(grid.size.w);
        materialValues.resize(std::size_t{grid.size.w} * SurfaceRendering::materialChannels);
        for (std::uint32_t z = 0; z < edge; ++z)
            for (std::uint32_t y = 0; y < edge; ++y)
                for (std::uint32_t x = 0; x < edge; ++x) {
                    const std::size_t index = (std::size_t{z} * edge + y) * edge + x;
                    const float px = grid.origin.x + static_cast<float>(x) * grid.origin.w;
                    const float py = grid.origin.y + static_cast<float>(y) * grid.origin.w;
                    const float pz = grid.origin.z + static_cast<float>(z) * grid.origin.w;
                    sdfValues[index] = getSphere(px, py, pz);
                    const std::span<float> node(materialValues.data() + index * SurfaceRendering::materialChannels, SurfaceRendering::materialChannels);
                    node[0] = 0.5f + 0.3f * std::sin(3.0f * px);
                    node[1] = 0.5f + 0.3f * std::sin(3.0f * py + 1.0f);
                    node[2] = 0.5f + 0.3f * std::sin(3.0f * pz + 2.0f);
                    node[3] = 0.4f + 0.2f * std::sin(2.0f * (px + pz));
                    node[4] = 0.3f + 0.2f * std::sin(2.0f * (py - pz));
                }
        environmentValues.resize(texels * 3);
        for (std::uint32_t row = 0; row < environmentHeight; ++row)
            for (std::uint32_t column = 0; column < environmentWidth; ++column) {
                const float u = (static_cast<float>(column) + 0.5f) / environmentWidth;
                const float v = (static_cast<float>(row) + 0.5f) / environmentHeight;
                const float sun = std::exp(-40.0f * ((u - 0.3f) * (u - 0.3f) + (v - 0.3f) * (v - 0.3f)));
                const std::size_t texel = (std::size_t{row} * environmentWidth + column) * 3;
                environmentValues[texel] = 0.4f + 0.3f * u + 4.0f * sun;
                environmentValues[texel + 1] = 0.5f + 0.2f * v + 4.0f * sun;
                environmentValues[texel + 2] = 0.6f - 0.3f * v + 3.0f * sun;
            }
        for (std::expected<void, Error> uploaded :
             {sdf.values.upload(sdfValues), material.values.upload(materialValues), environment.values.upload(environmentValues)})
            if (Result checked = check(uploaded); !checked)
                return checked;
        std::mt19937 random(11);
        std::uniform_real_distribution<float> uniform(0.5f, 1.0f);
        weights.resize(std::size_t{size} * size * 3);
        for (float& weight : weights)
            weight = uniform(random);
        CommandList list(target);
        kernels.recordEnvironmentSums(list, getArguments(interiorSamplesPerSide, false, hitThreshold));
        return submit(target, std::move(list));
    }

    SurfaceRendering::Arguments getArguments(const std::uint32_t samplesPerSide, const bool boundaryTerm, const float hit) const {
        const float eye[3]{0.4f, -2.9f, 0.6f};
        const float length = std::sqrt(eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]);
        const float forward[3]{-eye[0] / length, -eye[1] / length, -eye[2] / length};
        const float rightLength = std::hypot(forward[1], forward[0]);
        const float right[3]{forward[1] / rightLength, -forward[0] / rightLength, 0.0f};
        const float down[3]{forward[1] * right[2] - forward[2] * right[1], forward[2] * right[0] - forward[0] * right[2],
                            forward[0] * right[1] - forward[1] * right[0]};
        SurfaceRendering::Arguments arguments{};
        arguments.cameraRight = {right[0], right[1], right[2], 0.0f};
        arguments.cameraDown = {down[0], down[1], down[2], 0.0f};
        arguments.cameraForward = {forward[0], forward[1], forward[2], 0.0f};
        arguments.cameraPosition = {eye[0], eye[1], eye[2], 0.0f};
        arguments.intrinsics = {focal, focal, 0.5f * size, 0.5f * size};
        arguments.background = {0.0f, 0.0f, 0.0f, 0.0f};
        arguments.grid = getGrid();
        arguments.sdf = sdf.values.getPtr();
        arguments.material = material.values.getPtr();
        arguments.environment = environment.values.getPtr();
        arguments.sdfGradient = sdf.gradients.getPtr();
        arguments.materialGradient = material.gradients.getPtr();
        arguments.environmentGradient = environment.gradients.getPtr();
        arguments.environmentRows = environmentRows.getPtr();
        arguments.environmentMarginal = environmentMarginal.getPtr();
        arguments.image = image.getPtr();
        arguments.imageGradient = imageGradient.getPtr();
        arguments.width = size;
        arguments.height = size;
        arguments.seed = 0x2545f491u;
        arguments.environmentWidth = environmentWidth;
        arguments.environmentHeight = environmentHeight;
        arguments.samplesPerSide = samplesPerSide;
        arguments.boundaryTerm = boundaryTerm ? 1 : 0;
        arguments.sdfThreshold = sdfThreshold;
        arguments.hitThreshold = hit;
        arguments.rayOffset = rayOffset;
        arguments.gradientScale = 1.0f;
        return arguments;
    }

    [[nodiscard]] std::expected<std::vector<float>, std::string> render(const SurfaceRendering::Arguments& arguments) {
        CommandList list(*device);
        kernels.recordRender(list, arguments);
        if (Result submitted = submit(*device, std::move(list)); !submitted)
            return std::unexpected(submitted.error());
        std::vector<float> values(image.getSize());
        if (Result downloaded = check(image.download(values)); !downloaded)
            return std::unexpected(downloaded.error());
        return values;
    }

    [[nodiscard]] Result backward(const SurfaceRendering::Arguments& arguments, const std::vector<float>& lossWeights) {
        if (Result uploaded = check(imageGradient.upload(lossWeights)); !uploaded)
            return uploaded;
        CommandList list(*device);
        for (const Methods::GridParameters* parameters : {&sdf, &material, &environment})
            kernels.recordClear(list, parameters->getGradientPtr(), parameters->values.getSize());
        kernels.recordRender(list, arguments);
        kernels.recordBackward(list, arguments);
        return submit(*device, std::move(list));
    }

    [[nodiscard]] std::expected<double, std::string> getDirectional(const Methods::GridParameters& parameters, const std::vector<float>& direction) const {
        std::vector<Atomic<float>> gradients(parameters.gradients.getSize());
        if (Result downloaded = check(parameters.gradients.download(gradients)); !downloaded)
            return std::unexpected(downloaded.error());
        double sum = 0.0;
        for (std::size_t index = 0; index < gradients.size(); ++index)
            sum += static_cast<double>(gradients[index].value) * direction[index];
        return sum;
    }

    [[nodiscard]] std::expected<std::pair<std::vector<float>, std::vector<float>>, std::string>
    renderPair(Methods::GridParameters& parameters, const std::vector<float>& start, const std::vector<float>& direction, const float step,
               const SurfaceRendering::Arguments& arguments) {
        std::pair<std::vector<float>, std::vector<float>> images;
        for (const float sign : {1.0f, -1.0f}) {
            std::vector<float> moved = start;
            for (std::size_t index = 0; index < moved.size(); ++index)
                moved[index] += sign * step * direction[index];
            if (Result uploaded = check(parameters.values.upload(moved)); !uploaded)
                return std::unexpected(uploaded.error());
            std::expected<std::vector<float>, std::string> rendered = render(arguments);
            if (!rendered)
                return std::unexpected(rendered.error());
            (sign > 0.0f ? images.first : images.second) = std::move(*rendered);
        }
        if (Result restored = check(parameters.values.upload(start)); !restored)
            return std::unexpected(restored.error());
        return images;
    }

    [[nodiscard]] Result compare(const Check& chosen, Methods::GridParameters& parameters, const std::vector<float>& start, const std::vector<float>& direction,
                                 const SurfaceRendering::Arguments& arguments, const bool maskJumps) {
        std::expected<std::pair<std::vector<float>, std::vector<float>>, std::string> images = renderPair(parameters, start, direction, chosen.step, arguments);
        if (!images)
            return std::unexpected(images.error());
        std::vector<float> lossWeights = weights;
        double numeric = 0.0;
        std::size_t masked = 0;
        for (std::size_t index = 0; index < lossWeights.size(); ++index) {
            const float difference = images->first[index] - images->second[index];
            if (maskJumps && std::abs(difference) > jumpThreshold) {
                lossWeights[index] = 0.0f;
                ++masked;
                continue;
            }
            numeric += static_cast<double>(lossWeights[index]) * difference / (2.0 * chosen.step);
        }
        if (Result computed = backward(arguments, lossWeights); !computed)
            return computed;
        std::expected<double, std::string> analytic = getDirectional(parameters, direction);
        if (!analytic)
            return std::unexpected(analytic.error());
        const double error = std::abs(*analytic - numeric) / std::max(std::abs(numeric), 1e-6);
        std::println("{:<18} analytic {:>12.5f}  central difference {:>12.5f}  relative error {:.4f}  masked values {}", chosen.name, *analytic, numeric, error,
                     masked);
        if (!std::isfinite(error) || error > chosen.tolerance)
            return std::unexpected(std::format("the {} gradient is off by {:.2f} %, more than {:.1f} %", chosen.name, 100.0 * error, 100.0 * chosen.tolerance));
        return {};
    }

    std::vector<float> getChannelDirection(const std::uint32_t firstChannel, const std::uint32_t channels, const std::uint32_t seed) const {
        std::mt19937 random(seed);
        std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
        std::vector<float> direction(materialValues.size(), 0.0f);
        for (std::size_t index = 0; index < direction.size(); ++index) {
            const auto channel = static_cast<std::uint32_t>(index % SurfaceRendering::materialChannels);
            const float value = uniform(random);
            if (channel >= firstChannel && channel < firstChannel + channels)
                direction[index] = value;
        }
        return direction;
    }

    Device* device = nullptr;
    Methods::SurfaceKernels kernels;
    Methods::GridParameters sdf;
    Methods::GridParameters material;
    Methods::GridParameters environment;
    Buffer<float> environmentRows;
    Buffer<float> environmentMarginal;
    Buffer<float> image;
    Buffer<float> imageGradient;
    std::vector<float> sdfValues;
    std::vector<float> materialValues;
    std::vector<float> environmentValues;
    std::vector<float> weights;
};

std::vector<float> getRandomDirection(const std::size_t count, const std::uint32_t seed) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> direction(count);
    for (float& value : direction)
        value = uniform(random);
    return direction;
}

}

//! Central differences of the same renders against the material, environment, interior SDF and relaxed boundary gradients.
Result testSdfGradients(Device& device) {
    GradientFixture fixture;
    if (Result opened = fixture.open(device); !opened)
        return opened;
    const SurfaceRendering::Arguments interior = fixture.getArguments(interiorSamplesPerSide, false, hitThreshold);
    const std::array<std::pair<Check, std::vector<float>>, 3> materialChecks{{
        {{"albedo", 1e-2f, 0.01f}, fixture.getChannelDirection(0, 3, 21)},
        {{"roughness", 1e-3f, 0.05f}, fixture.getChannelDirection(3, 1, 22)},
        {{"metallic", 1e-2f, 0.01f}, fixture.getChannelDirection(4, 1, 23)},
    }};
    for (const auto& [chosen, direction] : materialChecks)
        if (Result compared = fixture.compare(chosen, fixture.material, fixture.materialValues, direction, interior, false); !compared)
            return compared;
    if (Result compared = fixture.compare({"environment", 1e-2f, 0.01f}, fixture.environment, fixture.environmentValues,
                                          getRandomDirection(fixture.environmentValues.size(), 24), interior, false);
        !compared)
        return compared;
    const SurfaceRendering::Arguments exactHits = fixture.getArguments(interiorSamplesPerSide, false, interiorHitThreshold);
    if (Result compared =
            fixture.compare({"sdf interior", 3e-5f, 0.1f}, fixture.sdf, fixture.sdfValues, getRandomDirection(fixture.sdfValues.size(), 25), exactHits, true);
        !compared)
        return compared;
    const SurfaceRendering::Arguments boundary = fixture.getArguments(boundarySamplesPerSide, true, hitThreshold);
    const std::vector<float> shift(fixture.sdfValues.size(), 1.0f);
    return fixture.compare({"sdf boundary", 1e-2f, 0.2f}, fixture.sdf, fixture.sdfValues, shift, boundary, false);
}

}
