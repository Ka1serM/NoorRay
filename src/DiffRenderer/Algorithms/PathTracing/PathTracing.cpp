#include "DiffRenderer/Algorithms/PathTracing/PathTracing.h"

#include <algorithm>
#include <cmath>

namespace DiffRenderer::Algorithms {

namespace {

constexpr float albedoRate = 0.02f;
constexpr float translationRate = 0.01f;
constexpr float specularRate = 0.01f;
constexpr float minimumRoughness = 0.05f;
constexpr PathSampling targetSampling{.samples = 1024, .seed = 1};

const Description description{
    .id = "path-tracing",
    .name = "Path tracing",
    .representation = "a glossy triangle-mesh sphere (Lambert + GGX) above a diffuse ground plane, lit by a rectangular area light; light and GGX VNDF samples "
                      "combined by the balance heuristic",
    .parameters = "object albedo, ground albedo, object translation, object GGX roughness and F0",
    .discontinuities = "edge sampling of the mesh edges adds the boundary terms of the object silhouette in the image and of the shadow edges on the light",
    .reference = "Li et al. 2018, edge sampling, on direct lighting only",
    .hasBoundaryTerm = true,
};

}

const Description& PathTracing::getDescription() const {
    return description;
}

std::expected<void, NoorRHI::Error> PathTracing::open(NoorRHI::Device& device, const Settings& settings) {
    Core::Random random(settings.seed);
    scene.emplace(random);
    parameters = scene->perturb(random);
    boundaryTerm = settings.boundaryTerm;
    iteration = 0;
    if (std::expected<void, NoorRHI::Error> opened = tracer.open(device, *scene); !opened)
        return opened;
    target = Core::Image(PathTracer::width, PathTracer::height);
    current = Core::Image(PathTracer::width, PathTracer::height);
    imageGradient.assign(target.getPixels().size(), 0.0f);
    albedoOptimizer.reset();
    albedoOptimizer.setLearningRate(albedoRate * settings.learningRateScale);
    translationOptimizer.reset();
    translationOptimizer.setLearningRate(translationRate * settings.learningRateScale);
    specularOptimizer.reset();
    specularOptimizer.setLearningRate(specularRate * settings.learningRateScale);
    return tracer.render(scene->truth, targetSampling, target.getPixels());
}

std::expected<Step, NoorRHI::Error> PathTracing::step() {
    const std::uint32_t seed = 2 * iteration + 5000;
    ++iteration;
    if (std::expected<void, NoorRHI::Error> rendered = tracer.render(parameters, {.samples = 16, .seed = seed}, current.getPixels()); !rendered)
        return std::unexpected(std::move(rendered.error()));
    const double loss = Core::getL2Loss(current, target, imageGradient);
    const PathSampling sampling{.samples = 16, .lightSamples = 4, .edgeSamples = 512, .seed = seed + 1, .boundary = boundaryTerm};
    if (std::expected<void, NoorRHI::Error> derived = tracer.backward(imageGradient, sampling, gradients); !derived)
        return std::unexpected(std::move(derived.error()));
    albedoOptimizer.step(parameters.albedos, gradients.albedos);
    translationOptimizer.step(parameters.translation, gradients.translation);
    specularOptimizer.step(parameters.specular, gradients.specular);
    for (float& albedo : parameters.albedos)
        albedo = std::clamp(albedo, 0.0f, 1.0f);
    parameters.specular[0] = std::clamp(parameters.specular[0], minimumRoughness, 1.0f);
    parameters.specular[1] = std::clamp(parameters.specular[1], 0.0f, 1.0f);
    double error = 0.0;
    for (std::size_t axis = 0; axis < 3; ++axis)
        error += std::abs(double{parameters.translation[axis]} - scene->truth.translation[axis]);
    for (std::size_t index = 0; index < 2; ++index)
        error += std::abs(double{parameters.specular[index]} - scene->truth.specular[index]);
    return Step{.loss = loss, .parameterError = error / 5.0};
}

}
