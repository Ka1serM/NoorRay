#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <functional>
#include <print>
#include <vector>

#include "DiffRenderer.Tests/Tests.h"
#include "DiffRenderer/Algorithms/RadiantFoam/FoamTracer.h"
#include "DiffRenderer/Algorithms/Rasterization/SoftRasterizer.h"
#include "DiffRenderer/Algorithms/SurfelSplatting/SurfelSplatter.h"

namespace DiffRenderer::Tests {

using namespace NoorRHI;

namespace {

constexpr double tolerance = 0.05;

using Objective = std::function<std::expected<double, std::string>()>;

std::vector<float> makeWeights(std::size_t size, std::uint64_t seed) {
    Core::Random random(seed);
    std::vector<float> weights(size);
    for (float& weight : weights)
        weight = random.uniform(0.0f, 1.0f);
    return weights;
}

double getWeightedSum(const std::vector<float>& image, const std::vector<float>& weights) {
    double sum = 0.0;
    for (std::size_t index = 0; index < image.size(); ++index)
        sum += double{image[index]} * weights[index];
    return sum;
}

std::array<float, 4> toArray(float4 value) {
    return {value.x, value.y, value.z, value.w};
}

std::size_t findLargest(const std::vector<float>& gradient) {
    std::size_t largest = 0;
    for (std::size_t index = 1; index < gradient.size(); ++index)
        if (std::abs(gradient[index]) > std::abs(gradient[largest]))
            largest = index;
    return largest;
}

//! Compares the gradient of the largest magnitude in a group with the central difference of the objective.
Result probe(const char* name, std::vector<float>& values, const std::vector<float>& gradient, float step, const Objective& objective) {
    const std::size_t index = findLargest(gradient);
    const float start = values[index];
    values[index] = start + step;
    const std::expected<double, std::string> upper = objective();
    values[index] = start - step;
    const std::expected<double, std::string> lower = objective();
    values[index] = start;
    if (!upper || !lower)
        return std::unexpected(!upper ? upper.error() : lower.error());
    const double difference = (*upper - *lower) / (2.0 * step);
    const double error = std::abs(gradient[index] - difference) / std::max(std::abs(difference), 1e-6);
    std::println("{} [{}]: gradient {:.5g}, central difference {:.5g}, relative error {:.4f}", name, index, gradient[index], difference, error);
    if (!(error < tolerance))
        return std::unexpected(std::format("the {} gradient differs from the central difference by {:.4f}", name, error));
    return {};
}

}

Result testSurfelSplatting(Device& device) {
    Core::Random random(5);
    const Algorithms::Surfels truth = Algorithms::makeSphereSurfels(400, random);
    Algorithms::Surfels surfels = Algorithms::perturbSurfels(truth, random);
    const Algorithms::SurfelCamera camera;
    Algorithms::SurfelSplatter splatter;
    if (Result opened = check(splatter.open(device, surfels.getCount(), camera, {})); !opened)
        return opened;
    std::vector<float> image(std::size_t{3} * camera.width * camera.height);
    const std::vector<float> weights = makeWeights(image.size(), 9);
    const Objective objective = [&]() -> std::expected<double, std::string> {
        const std::expected<double, Error> regularization = splatter.render(surfels, image);
        if (!regularization)
            return std::unexpected(regularization.error().message);
        return getWeightedSum(image, weights) + *regularization;
    };
    if (std::expected<double, std::string> rendered = objective(); !rendered)
        return std::unexpected(rendered.error());
    Algorithms::Surfels gradients(surfels.getCount());
    if (Result derived = check(splatter.backward(weights, gradients)); !derived)
        return derived;
    const char* names[] = {"mean", "quaternion", "scale", "opacity", "colour"};
    const float steps[] = {1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-2f};
    for (std::size_t group = 0; group < 5; ++group)
        if (Result probed = probe(names[group], *surfels.getGroups()[group], *gradients.getGroups()[group], steps[group], objective); !probed)
            return probed;
    return {};
}

Result testRadiantFoam(Device& device) {
    Core::Random random(5);
    const Algorithms::Foam truth = Algorithms::makeBallFoam(6, Algorithms::FoamTracer::boxSize, random);
    Algorithms::Foam foam = Algorithms::perturbFoam(truth, random);
    Algorithms::FoamTracer tracer;
    if (Result opened = check(tracer.open(device, foam.getCount())); !opened)
        return opened;
    std::vector<float> mosaic(std::size_t{3} * Algorithms::FoamTracer::mosaicSize * Algorithms::FoamTracer::mosaicSize);
    const std::vector<float> weights = makeWeights(mosaic.size(), 9);
    const Objective objective = [&]() -> std::expected<double, std::string> {
        if (Result rendered = check(tracer.render(foam, mosaic)); !rendered)
            return std::unexpected(rendered.error());
        return getWeightedSum(mosaic, weights);
    };
    if (std::expected<double, std::string> rendered = objective(); !rendered)
        return std::unexpected(rendered.error());
    Algorithms::Foam gradients(foam.getCount());
    if (Result derived = check(tracer.backward(weights, gradients)); !derived)
        return derived;
    const char* names[] = {"position", "density", "colour"};
    const float steps[] = {1e-3f, 1e-2f, 1e-2f};
    for (std::size_t group = 0; group < 3; ++group)
        if (Result probed = probe(names[group], *foam.getGroups()[group], *gradients.getGroups()[group], steps[group], objective); !probed)
            return probed;
    return {};
}

Result testSoftRasterization(Device& device) {
    const Algorithms::TexturedCube cube;
    Core::Random random(5);
    const std::vector<float> positions = cube.perturb(random);
    std::vector<float4> clip(cube.getVertexCount());
    cube.project(positions, clip);
    Algorithms::SoftRasterizer rasterizer;
    if (Result opened = check(rasterizer.open(device, cube)); !opened)
        return opened;
    std::vector<float> image(std::size_t{3} * Algorithms::TexturedCube::width * Algorithms::TexturedCube::height);
    const std::vector<float> weights = makeWeights(image.size(), 9);
    std::vector<float> values(clip.size() * 4);
    const Objective objective = [&]() -> std::expected<double, std::string> {
        for (std::size_t vertex = 0; vertex < clip.size(); ++vertex)
            clip[vertex] = {values[vertex * 4], values[vertex * 4 + 1], values[vertex * 4 + 2], values[vertex * 4 + 3]};
        if (Result rendered = check(rasterizer.render(clip, image)); !rendered)
            return std::unexpected(rendered.error());
        return getWeightedSum(image, weights);
    };
    for (std::size_t vertex = 0; vertex < clip.size(); ++vertex)
        std::ranges::copy(toArray(clip[vertex]), values.begin() + static_cast<std::ptrdiff_t>(vertex * 4));
    if (std::expected<double, std::string> rendered = objective(); !rendered)
        return std::unexpected(rendered.error());
    std::vector<float4> clipGradient(clip.size());
    if (Result derived = check(rasterizer.backward(weights, clipGradient)); !derived)
        return derived;
    std::vector<float> gradient(values.size());
    for (std::size_t vertex = 0; vertex < clip.size(); ++vertex)
        std::ranges::copy(toArray(clipGradient[vertex]), gradient.begin() + static_cast<std::ptrdiff_t>(vertex * 4));
    return probe("clip position", values, gradient, 1e-3f, objective);
}

}
