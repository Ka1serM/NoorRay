#pragma once

#include <array>
#include <expected>
#include <span>

#include "DiffRenderer/Algorithms/RadiantFoam/Foam.h"
#include "DiffRenderer/Algorithms/RadiantFoam/Shaders/FoamTracing.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Algorithms {

//! The forward and backward passes of Radiant Foam (Govindarajan et al. 2025): each ray walks from cell to cell of the Voronoi diagram and composites the exact
//! integral of the constant density of each cell.
class FoamTracer {
public:
    static constexpr std::uint32_t viewSize = 128;
    //! The four views are the tiles of one 2x2 mosaic.
    static constexpr std::uint32_t mosaicSize = 2 * viewSize;
    static constexpr float boxSize = 1.0f;

    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, std::size_t count);
    [[nodiscard]] std::expected<void, NoorRHI::Error> render(const Foam& foam, std::span<float> mosaic);
    //! Takes the gradient of the loss with respect to the RGB mosaic of the last rendered foam and returns it with respect to each site.
    [[nodiscard]] std::expected<void, NoorRHI::Error> backward(std::span<const float> mosaicGradient, Foam& gradients);

private:
    [[nodiscard]] std::expected<void, NoorRHI::Error> submit(NoorRHI::CommandList&& list);

    NoorRHI::Device* device = nullptr;
    NoorRHI::ComputePipeline renderPipeline;
    NoorRHI::ComputePipeline clearPipeline;
    NoorRHI::ComputePipeline backwardPipeline;
    std::array<NoorRHI::Buffer<float>, 3> sites;
    std::array<NoorRHI::Buffer<NoorRHI::Atomic<float>>, 3> gradients;
    std::array<NoorRHI::Readback<NoorRHI::Atomic<float>>, 3> gradientReadbacks;
    NoorRHI::Buffer<float> image;
    NoorRHI::Buffer<float> imageGradient;
    NoorRHI::Readback<float> imageReadback;
    FoamTracing::Arguments arguments{};
};

}
