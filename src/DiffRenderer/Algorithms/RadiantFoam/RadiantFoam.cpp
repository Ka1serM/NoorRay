#include "DiffRenderer/Algorithms/RadiantFoam/RadiantFoam.h"

#include <cmath>

namespace DiffRenderer::Algorithms {

namespace {

constexpr std::array<float, 3> learningRates{0.002f, 0.05f, 0.01f};
constexpr float denseThreshold = 1.0f;

const Description description{
    .id = "radiant-foam",
    .name = "Radiant Foam",
    .representation = "216 Voronoi sites in a box with a constant density and colour in each cell, a dense ball inside, seen from 4 views",
    .parameters = "site positions, densities (softplus, beta 10), colours",
    .discontinuities = "none: the cell walls move continuously with the sites, so the exact piecewise-constant volume integral is continuous; a change of "
                       "the neighbour through which a ray leaves a cell happens where that wall has zero length along the ray",
    .reference = "Govindarajan et al. 2025, Radiant Foam (Algorithm 1)",
};

double getDenseError(const Foam& foam, const Foam& truth) {
    double sum = 0.0;
    std::size_t count = 0;
    for (std::size_t site = 0; site < truth.getCount(); ++site) {
        if (truth.densities[site] < denseThreshold)
            continue;
        for (std::size_t axis = 0; axis < 3; ++axis)
            sum += std::abs(double{foam.positions[site * 3 + axis]} - truth.positions[site * 3 + axis]);
        count += 3;
    }
    return count == 0 ? 0.0 : sum / static_cast<double>(count);
}

}

const Description& RadiantFoam::getDescription() const {
    return description;
}

std::expected<void, NoorRHI::Error> RadiantFoam::open(NoorRHI::Device& device, const Settings& settings) {
    Core::Random random(settings.seed);
    truth = makeBallFoam(sitesPerAxis, FoamTracer::boxSize, random);
    parameters = perturbFoam(*truth, random);
    gradients.emplace(truth->getCount());
    if (std::expected<void, NoorRHI::Error> opened = tracer.open(device, truth->getCount()); !opened)
        return opened;
    target = Core::Image(FoamTracer::mosaicSize, FoamTracer::mosaicSize);
    current = Core::Image(FoamTracer::mosaicSize, FoamTracer::mosaicSize);
    imageGradient.assign(target.getPixels().size(), 0.0f);
    for (std::size_t group = 0; group < optimizers.size(); ++group) {
        optimizers[group].reset();
        optimizers[group].setLearningRate(learningRates[group] * settings.learningRateScale);
    }
    return tracer.render(*truth, target.getPixels());
}

std::expected<Step, NoorRHI::Error> RadiantFoam::step() {
    if (std::expected<void, NoorRHI::Error> rendered = tracer.render(*parameters, current.getPixels()); !rendered)
        return std::unexpected(std::move(rendered.error()));
    const double loss = Core::getL2Loss(current, target, imageGradient);
    if (std::expected<void, NoorRHI::Error> derived = tracer.backward(imageGradient, *gradients); !derived)
        return std::unexpected(std::move(derived.error()));
    for (std::size_t group = 0; group < optimizers.size(); ++group)
        optimizers[group].step(*parameters->getGroups()[group], *gradients->getGroups()[group]);
    clampFoam(*parameters, FoamTracer::boxSize);
    return Step{.loss = loss, .parameterError = getDenseError(*parameters, *truth)};
}

}
