#include "DiffRenderer/Algorithms/RadiantFoam/Foam.h"

#include <algorithm>
#include <cmath>

namespace DiffRenderer::Algorithms {

namespace {

constexpr float ballRadius = 0.6f;
constexpr float denseDensity = 6.0f;
constexpr float emptyDensity = -0.3f;
constexpr float jitter = 0.35f;

}

Foam makeBallFoam(const std::size_t sitesPerAxis, const float boxSize, Core::Random& random) {
    Foam foam(sitesPerAxis * sitesPerAxis * sitesPerAxis);
    const float spacing = 2.0f * boxSize / static_cast<float>(sitesPerAxis);
    for (std::size_t site = 0; site < foam.getCount(); ++site) {
        const std::size_t cell[3] = {site % sitesPerAxis, site / sitesPerAxis % sitesPerAxis, site / (sitesPerAxis * sitesPerAxis)};
        float squaredRadius = 0.0f;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float position = -boxSize + spacing * (static_cast<float>(cell[axis]) + 0.5f + random.uniform(-jitter, jitter));
            foam.positions[site * 3 + axis] = position;
            foam.colors[site * 3 + axis] = random.uniform(0.1f, 0.95f);
            squaredRadius += position * position;
        }
        foam.densities[site] = squaredRadius < ballRadius * ballRadius ? denseDensity : emptyDensity;
    }
    return foam;
}

Foam perturbFoam(const Foam& truth, Core::Random& random) {
    Foam start = truth;
    for (float& value : start.positions)
        value += random.uniform(-0.05f, 0.05f);
    for (float& value : start.densities)
        value += random.uniform(-0.5f, 0.5f);
    for (float& value : start.colors)
        value += random.uniform(-0.2f, 0.2f);
    return start;
}

void clampFoam(Foam& foam, const float boxSize) {
    for (float& value : foam.positions)
        value = std::clamp(value, -boxSize, boxSize);
    for (float& value : foam.colors)
        value = std::clamp(value, 0.0f, 1.0f);
}

}
