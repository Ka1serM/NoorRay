#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <numbers>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "DiffRenderer.Tests/Tests.h"
#include "DiffRenderer/Methods/SparseVoxels/SparseVoxels.h"
#include "DiffRenderer/Training/Targets.h"

namespace DiffRenderer::Tests {

using namespace NoorRHI;

namespace {

constexpr std::uint32_t size = 64;
constexpr float focal = 60.0f;
constexpr float cameraDistance = 3.2f;
constexpr std::uint32_t viewCount = 4;
//! One planned iteration scales the start of the distortion loss to zero, so that the check covers it.
constexpr int plannedIterations = 1;
//! The supersampling that SVRaster draws after the first thousand iterations; it exercises the resampling and its backward.
constexpr double supersampling = 1.25;
//! Raw densities in this range keep the alpha of a voxel small enough that no ray reaches the early stop.
constexpr float minDensity = -8.0f;
constexpr float maxDensity = -4.0f;
//! The colour stays far from the clamp at zero, whose gradient SVRaster does not mask.
constexpr float sh0Spread = 0.8f;
constexpr float shRestSpread = 0.05f;
constexpr float densityEpsilon = 0.05f;
constexpr float shEpsilon = 0.01f;
constexpr std::size_t largestCount = 4;
constexpr std::size_t randomCount = 4;
//! Random entries come from those with a gradient above this fraction of the largest one, so that the central difference rises above the rounding.
constexpr float minGradientFraction = 1e-2f;
constexpr double relativeTolerance = 0.05;
constexpr double absoluteToleranceFraction = 1e-3;

struct Vector {
    float x;
    float y;
    float z;
};

Vector operator*(const Vector a, const float b) {
    return {a.x * b, a.y * b, a.z * b};
}

float dot(const Vector a, const Vector b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vector cross(const Vector a, const Vector b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

Vector normalize(const Vector a) {
    return a * (1.0f / std::sqrt(dot(a, a)));
}

//! A view on a Fibonacci sphere about the origin whose image is a smooth colour pattern; the gradients need a target, not a consistent scene.
Scenes::View makeView(const std::uint32_t index) {
    const float height = 1.0f - 2.0f * (static_cast<float>(index) + 0.5f) / static_cast<float>(viewCount);
    const float angle = static_cast<float>(index) * std::numbers::pi_v<float> * (3.0f - std::sqrt(5.0f));
    const float radius = std::sqrt(1.0f - height * height);
    const Vector eye = Vector{radius * std::cos(angle), radius * std::sin(angle), height} * cameraDistance;
    const Vector forward = normalize(eye * -1.0f);
    const Vector up = std::abs(forward.z) > 0.99f ? Vector{1.0f, 0.0f, 0.0f} : Vector{0.0f, 0.0f, 1.0f};
    const Vector right = normalize(cross(forward, up));
    const Vector down = cross(forward, right);
    Scenes::View view;
    view.name = std::format("view{}", index);
    view.camera.worldToCamera = {
        {{right.x, right.y, right.z, -dot(right, eye)}, {down.x, down.y, down.z, -dot(down, eye)}, {forward.x, forward.y, forward.z, -dot(forward, eye)}}};
    view.camera.intrinsics = {focal, focal, 0.5f * size, 0.5f * size};
    view.camera.width = size;
    view.camera.height = size;
    view.image = Core::Image(size, size);
    std::span<float> pixels = view.image.getPixels();
    const float phase = static_cast<float>(index);
    for (std::uint32_t y = 0; y < size; ++y)
        for (std::uint32_t x = 0; x < size; ++x) {
            const float u = static_cast<float>(x) / size;
            const float v = static_cast<float>(y) / size;
            const std::size_t pixel = (std::size_t{y} * size + x) * 3;
            pixels[pixel] = 0.5f + 0.4f * std::sin(6.0f * u + phase);
            pixels[pixel + 1] = 0.5f + 0.4f * std::sin(5.0f * v + 2.0f * phase);
            pixels[pixel + 2] = 0.5f + 0.4f * std::cos(4.0f * (u + v) + phase);
        }
    return view;
}

Scenes::Dataset makeDataset(const Scenes::Kind kind) {
    Scenes::Dataset dataset;
    dataset.id = "svraster-gradients";
    dataset.name = "SVRaster gradient check";
    dataset.kind = kind;
    dataset.background = {1.0f, 1.0f, 1.0f};
    dataset.extent = cameraDistance;
    for (std::uint32_t index = 0; index < viewCount; ++index)
        dataset.train.push_back(makeView(index));
    dataset.test.push_back(makeView(0));
    return dataset;
}

void randomize(std::vector<float>& values, std::mt19937& random, const float low, const float high) {
    std::uniform_real_distribution<float> uniform(low, high);
    for (float& value : values)
        value = uniform(random);
}

//! The entries with the largest gradients and a few random ones of those with a clear gradient.
std::vector<std::size_t> chooseEntries(const std::vector<float>& gradients, std::mt19937& random) {
    std::vector<std::size_t> order(gradients.size());
    for (std::size_t index = 0; index < order.size(); ++index)
        order[index] = index;
    std::ranges::sort(order, [&](const std::size_t a, const std::size_t b) { return std::abs(gradients[a]) > std::abs(gradients[b]); });
    if (order.empty() || gradients[order.front()] == 0.0f)
        return {};
    const float threshold = minGradientFraction * std::abs(gradients[order.front()]);
    std::size_t clear = 0;
    while (clear < order.size() && std::abs(gradients[order[clear]]) > threshold)
        ++clear;
    std::vector<std::size_t> chosen(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(std::min(largestCount, clear)));
    if (clear > largestCount) {
        std::uniform_int_distribution<std::size_t> pick(largestCount, clear - 1);
        for (std::size_t draw = 0; draw < randomCount; ++draw)
            chosen.push_back(order[pick(random)]);
    }
    return chosen;
}

class Checker {
public:
    Checker(Methods::SparseVoxels& method, const Methods::Target& target, const Methods::SparseVoxels::Regularizers regularizers)
        : method(method), target(target), regularizers(regularizers) {}

    //! Compares the gradients of the chosen entries of one field with central differences of the loss.
    Result check(const std::string_view name, std::vector<float> Methods::SparseVoxels::Fields::* field, const float epsilon, std::mt19937& random) {
        std::expected<double, Error> loss = method.computeLoss(target, supersampling, regularizers);
        if (!loss)
            return std::unexpected(loss.error().message);
        std::expected<Methods::SparseVoxels::Fields, Error> gradients = method.readGradients();
        if (!gradients)
            return std::unexpected(gradients.error().message);
        std::expected<Methods::SparseVoxels::Fields, Error> parameters = method.readParameters();
        if (!parameters)
            return std::unexpected(parameters.error().message);
        const std::vector<float>& analytic = (*gradients).*field;
        const std::vector<std::size_t> entries = chooseEntries(analytic, random);
        if (entries.empty())
            return std::unexpected(std::format("the {} have no gradient", name));
        const double tolerance = absoluteToleranceFraction * std::abs(analytic[entries.front()]);
        Methods::SparseVoxels::Fields shifted = *parameters;
        std::vector<float>& values = shifted.*field;
        std::string failures;
        for (const std::size_t entry : entries) {
            const float original = values[entry];
            values[entry] = original + epsilon;
            const std::expected<double, std::string> plus = evaluate(shifted);
            values[entry] = original - epsilon;
            const std::expected<double, std::string> minus = evaluate(shifted);
            values[entry] = original;
            if (!plus)
                return std::unexpected(plus.error());
            if (!minus)
                return std::unexpected(minus.error());
            const double numeric = (*plus - *minus) / (2.0 * epsilon);
            const double difference = std::abs(numeric - analytic[entry]);
            const double relative = difference / std::max(std::abs(numeric), std::abs(static_cast<double>(analytic[entry])));
            std::println("  {} {}: analytic {:.6e}, numeric {:.6e}, relative error {:.4f}", name, entry, analytic[entry], numeric, relative);
            if (relative > relativeTolerance && difference > tolerance)
                failures += std::format(" {}[{}]", name, entry);
        }
        if (std::expected<void, Error> restored = method.writeParameters(*parameters); !restored)
            return std::unexpected(restored.error().message);
        if (!failures.empty())
            return std::unexpected(std::format("the gradients of{} differ from the central differences", failures));
        return {};
    }

private:
    std::expected<double, std::string> evaluate(const Methods::SparseVoxels::Fields& fields) {
        if (std::expected<void, Error> written = method.writeParameters(fields); !written)
            return std::unexpected(written.error().message);
        std::expected<double, Error> loss = method.computeLoss(target, supersampling, regularizers);
        if (!loss)
            return std::unexpected(loss.error().message);
        return *loss;
    }

    Methods::SparseVoxels& method;
    Methods::Target target;
    Methods::SparseVoxels::Regularizers regularizers;
};

Result checkKind(Device& device, const Scenes::Kind kind, const std::string_view name) {
    std::println("{}:", name);
    const Scenes::Dataset dataset = makeDataset(kind);
    Methods::SparseVoxels method;
    const Methods::Settings settings{.seed = 7, .iterations = plannedIterations};
    if (Result opened = Tests::check(method.open(device, dataset, settings)); !opened)
        return opened;
    Training::Targets targets;
    if (Result opened = Tests::check(targets.open(device, dataset)); !opened)
        return opened;
    std::expected<Methods::SparseVoxels::Fields, Error> parameters = method.readParameters();
    if (!parameters)
        return std::unexpected(parameters.error().message);
    std::mt19937 random(11);
    randomize(parameters->densities, random, minDensity, maxDensity);
    randomize(parameters->sh0, random, -sh0Spread, sh0Spread);
    randomize(parameters->shRest, random, -shRestSpread, shRestSpread);
    if (Result written = Tests::check(method.writeParameters(*parameters)); !written)
        return written;
    std::println("  {} voxels, {} grid points", parameters->sh0.size() / 3, parameters->densities.size());
    const Methods::Target target = targets.get(1);
    Checker colors(method, target, {.distortion = true, .colorConcentration = true});
    if (Result checked = colors.check("sh0", &Methods::SparseVoxels::Fields::sh0, shEpsilon, random); !checked)
        return checked;
    if (kind == Scenes::Kind::Scene)
        if (Result checked = colors.check("shRest", &Methods::SparseVoxels::Fields::shRest, shEpsilon, random); !checked)
            return checked;
    Checker geometry(method, target, {.distortion = true, .colorConcentration = false});
    return geometry.check("densities", &Methods::SparseVoxels::Fields::densities, densityEpsilon, random);
}

}

//! Checks the gradients of SVRaster by central differences, on an object (white background, concentration) and a scene (mean background, SH degree 3).
Result testSparseVoxels(Device& device) {
    if (Result checked = checkKind(device, Scenes::Kind::Object, "object"); !checked)
        return checked;
    return checkKind(device, Scenes::Kind::Scene, "scene");
}

}
