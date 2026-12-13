#include "DiffRenderer/Algorithms/SurfelSplatting/SurfelSplatting.h"

#include <cmath>

namespace DiffRenderer::Algorithms {

namespace {

constexpr std::array<float, 5> learningRates{0.002f, 0.005f, 0.001f, 0.01f, 0.01f};

const Description description{
    .id = "surfel-splatting",
    .name = "2D Gaussian splatting",
    .representation = "400 2D Gaussian surfels tangent to a sphere",
    .parameters = "positions, rotations, two scales, opacities, colours",
    .discontinuities = "none: each surfel is evaluated at its exact ray-splat intersection and blended by alpha; the object-space low-pass filter keeps "
                       "surfels seen edge-on smooth",
    .reference = "Huang et al. 2024, 2D Gaussian Splatting (depth distortion 1000, normal consistency 0.05)",
};

double getMeanError(const std::vector<float>& values, const std::vector<float>& expected) {
    double sum = 0.0;
    for (std::size_t index = 0; index < values.size(); ++index)
        sum += std::abs(double{values[index]} - expected[index]);
    return sum / static_cast<double>(values.size());
}

}

const Description& SurfelSplatting::getDescription() const {
    return description;
}

std::expected<void, NoorRHI::Error> SurfelSplatting::open(NoorRHI::Device& device, const Settings& settings) {
    Core::Random random(settings.seed);
    truth = makeSphereSurfels(count, random);
    parameters = perturbSurfels(*truth, random);
    gradients.emplace(count);
    if (std::expected<void, NoorRHI::Error> opened = splatter.open(device, count, camera, {}); !opened)
        return opened;
    target = Core::Image(camera.width, camera.height);
    current = Core::Image(camera.width, camera.height);
    imageGradient.assign(target.getPixels().size(), 0.0f);
    for (std::size_t group = 0; group < optimizers.size(); ++group) {
        optimizers[group].reset();
        optimizers[group].setLearningRate(learningRates[group] * settings.learningRateScale);
    }
    std::expected<double, NoorRHI::Error> rendered = splatter.render(*truth, target.getPixels());
    if (!rendered)
        return std::unexpected(std::move(rendered.error()));
    return {};
}

std::expected<Step, NoorRHI::Error> SurfelSplatting::step() {
    const std::expected<double, NoorRHI::Error> regularization = splatter.render(*parameters, current.getPixels());
    if (!regularization)
        return std::unexpected(regularization.error());
    const double loss = Core::getL2Loss(current, target, imageGradient) + *regularization;
    if (std::expected<void, NoorRHI::Error> derived = splatter.backward(imageGradient, *gradients); !derived)
        return std::unexpected(std::move(derived.error()));
    for (std::size_t group = 0; group < optimizers.size(); ++group)
        optimizers[group].step(*parameters->getGroups()[group], *gradients->getGroups()[group]);
    clampSurfels(*parameters);
    return Step{.loss = loss, .parameterError = getMeanError(parameters->means, truth->means)};
}

}
