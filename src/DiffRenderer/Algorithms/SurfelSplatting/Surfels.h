#pragma once

#include <array>
#include <vector>

#include "DiffRenderer/Core/Random.h"

namespace DiffRenderer::Algorithms {

//! The parameters of the 2D Gaussian surfels in five groups; a quaternion is (w, x, y, z) and its third axis is the normal.
struct Surfels {
    static constexpr std::array<std::size_t, 5> groupSizes{3, 4, 2, 1, 3};

    explicit Surfels(std::size_t count) : means(count * 3), quaternions(count * 4), scales(count * 2), opacities(count), colors(count * 3) {}

    std::size_t getCount() const { return opacities.size(); }
    std::array<std::vector<float>*, 5> getGroups() { return {&means, &quaternions, &scales, &opacities, &colors}; }
    std::array<const std::vector<float>*, 5> getGroups() const { return {&means, &quaternions, &scales, &opacities, &colors}; }

    std::vector<float> means;
    std::vector<float> quaternions;
    std::vector<float> scales;
    std::vector<float> opacities;
    std::vector<float> colors;
};

//! Surfels tangent to a sphere, so that the true surfels have almost no depth distortion and normal error.
Surfels makeSphereSurfels(std::size_t count, Core::Random& random);
Surfels perturbSurfels(const Surfels& truth, Core::Random& random);
void clampSurfels(Surfels& surfels);

}
