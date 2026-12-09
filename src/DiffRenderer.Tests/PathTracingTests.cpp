#include <cmath>
#include <format>
#include <numeric>
#include <print>
#include <vector>

#include "DiffRenderer.Tests/Tests.h"
#include "DiffRenderer/Algorithms/PathTracing/PathTracer.h"

namespace DiffRenderer::Tests {

using namespace NoorRHI;

namespace {

constexpr std::uint32_t samples = 4096;
constexpr float step = 0.02f;
constexpr double tolerance = 0.02;
constexpr std::size_t pixelValues = std::size_t{3} * Algorithms::PathTracer::width * Algorithms::PathTracer::height;

struct Probe {
    const char* name;
    float* value;
    const float* gradient;
};

std::expected<double, std::string> renderSum(Algorithms::PathTracer& tracer, const Algorithms::PathParameters& parameters, std::vector<float>& image) {
    if (Result rendered = check(tracer.render(parameters, {.samples = samples, .seed = 11}, image)); !rendered)
        return std::unexpected(rendered.error());
    return std::accumulate(image.begin(), image.end(), 0.0);
}

}

Result testPathTracing(Device& device) {
    Core::Random random(7);
    const Algorithms::PathScene scene(random);
    Algorithms::PathTracer tracer;
    if (Result opened = check(tracer.open(device, scene)); !opened)
        return opened;
    Algorithms::PathParameters parameters = scene.truth;
    std::vector<float> image(pixelValues);
    if (std::expected<double, std::string> rendered = renderSum(tracer, parameters, image); !rendered)
        return std::unexpected(rendered.error());
    const std::vector<float> ones(pixelValues, 1.0f);
    Algorithms::PathParameters gradients;
    if (Result derived = check(tracer.backward(ones, {.samples = samples, .seed = 23, .boundary = false}, gradients)); !derived)
        return derived;
    const Probe probes[] = {{"roughness", &parameters.specular[0], &gradients.specular[0]},
                            {"F0", &parameters.specular[1], &gradients.specular[1]},
                            {"object albedo", &parameters.albedos[0], &gradients.albedos[0]}};
    for (const Probe& probe : probes) {
        const float start = *probe.value;
        *probe.value = start + step;
        const std::expected<double, std::string> upper = renderSum(tracer, parameters, image);
        *probe.value = start - step;
        const std::expected<double, std::string> lower = renderSum(tracer, parameters, image);
        *probe.value = start;
        if (!upper || !lower)
            return std::unexpected(!upper ? upper.error() : lower.error());
        const double difference = (*upper - *lower) / (2.0 * step);
        const double error = std::abs(*probe.gradient - difference) / std::abs(difference);
        std::println("{}: MIS gradient {:.2f}, central difference {:.2f}, relative error {:.4f}", probe.name, *probe.gradient, difference, error);
        if (!(error < tolerance))
            return std::unexpected(std::format("the {} gradient differs from the central difference by {:.4f}", probe.name, error));
    }
    return {};
}

}
