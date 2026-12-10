#pragma once

#include <array>
#include <vector>

#include "DiffRenderer/Core/Random.h"

namespace DiffRenderer::Algorithms {

//! The Voronoi sites of a radiant foam in three groups: positions, densities before the softplus, and colours.
struct Foam {
    static constexpr std::array<std::size_t, 3> groupSizes{3, 1, 3};

    explicit Foam(std::size_t count) : positions(count * 3), densities(count), colors(count * 3) {}

    std::size_t getCount() const { return densities.size(); }
    std::array<std::vector<float>*, 3> getGroups() { return {&positions, &densities, &colors}; }
    std::array<const std::vector<float>*, 3> getGroups() const { return {&positions, &densities, &colors}; }

    std::vector<float> positions;
    std::vector<float> densities;
    std::vector<float> colors;
};

//! A jittered grid of sites in the box of the given half size; the sites in a ball are dense, the others are almost empty.
Foam makeBallFoam(std::size_t sitesPerAxis, float boxSize, Core::Random& random);
Foam perturbFoam(const Foam& truth, Core::Random& random);
void clampFoam(Foam& foam, float boxSize);

}
