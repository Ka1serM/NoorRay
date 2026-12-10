#pragma once

#include <expected>
#include <span>

#include "DiffRenderer/Algorithms/Rasterization/Shaders/SoftRasterizing.h"
#include "DiffRenderer/Algorithms/Rasterization/TexturedCube.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Algorithms {

//! The forward and backward passes of Soft Rasterizer (Liu et al. 2019): every triangle covers every pixel by a sigmoid of its signed squared distance, and a
//! softmax over the normalized inverse depth blends the triangles and the background.
class SoftRasterizer {
public:
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, const TexturedCube& cube);
    [[nodiscard]] std::expected<void, NoorRHI::Error> render(std::span<const NoorRHI::float4> clip, std::span<float> image);
    [[nodiscard]] std::expected<void, NoorRHI::Error> backward(std::span<const float> imageGradient, std::span<NoorRHI::float4> clipGradient);

private:
    [[nodiscard]] std::expected<void, NoorRHI::Error> submit(NoorRHI::CommandList&& list);

    NoorRHI::Device* device = nullptr;
    NoorRHI::ComputePipeline renderPipeline;
    NoorRHI::ComputePipeline clearPipeline;
    NoorRHI::ComputePipeline backwardPipeline;
    NoorRHI::Buffer<NoorRHI::float4> positions;
    NoorRHI::Buffer<NoorRHI::uint> triangles;
    NoorRHI::Buffer<NoorRHI::float2> uvs;
    NoorRHI::Buffer<NoorRHI::uint> uvTriangles;
    NoorRHI::Buffer<float> texture;
    NoorRHI::Buffer<float> image;
    NoorRHI::Buffer<float> imageGradient;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> positionGradient;
    NoorRHI::Readback<float> imageReadback;
    NoorRHI::Readback<NoorRHI::Atomic<float>> positionReadback;
    SoftRasterizing::Arguments arguments{};
};

}
