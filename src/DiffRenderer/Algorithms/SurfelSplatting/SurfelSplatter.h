#pragma once

#include <array>
#include <expected>
#include <span>

#include "DiffRenderer/Algorithms/SurfelSplatting/Shaders/SurfelRendering.h"
#include "DiffRenderer/Algorithms/SurfelSplatting/Surfels.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Algorithms {

struct SurfelCamera {
    std::array<NoorRHI::float4, 3> view{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 4.0f}}};
    NoorRHI::float4 intrinsics{300.0f, 300.0f, 128.0f, 128.0f};
    NoorRHI::float4 background{0.1f, 0.15f, 0.25f, 0.0f};
    std::uint32_t width = 256;
    std::uint32_t height = 256;
};

//! The weights of the regularizers of 2DGS for bounded scenes.
struct SurfelRegularizers {
    float distortion = 1000.0f;
    float normal = 0.05f;
};

//! The forward and backward passes of 2D Gaussian splatting (Huang et al. 2024): ray-splat intersection, depth-sorted compositing, depth distortion and normal
//! consistency.
class SurfelSplatter {
public:
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, std::size_t count, const SurfelCamera& camera, SurfelRegularizers weights);
    //! Renders the image and returns the regularization loss, the mean depth distortion and normal error over the pixels times their weights.
    [[nodiscard]] std::expected<double, NoorRHI::Error> render(const Surfels& surfels, std::span<float> image);
    //! The gradients of the image loss, given as the gradient of each pixel value, and of the regularization of the last render.
    [[nodiscard]] std::expected<void, NoorRHI::Error> backward(std::span<const float> imageGradient, Surfels& gradients);

private:
    struct Stage {
        const NoorRHI::ComputePipeline* pipeline;
        NoorRHI::DispatchSize size;
    };

    [[nodiscard]] std::expected<void, NoorRHI::Error> submit(NoorRHI::CommandList&& list);
    void record(NoorRHI::CommandList& list, std::span<const Stage> stages) const;

    NoorRHI::Device* device = nullptr;
    NoorRHI::ComputePipeline project;
    NoorRHI::ComputePipeline sort;
    NoorRHI::ComputePipeline composite;
    NoorRHI::ComputePipeline surfaceNormals;
    NoorRHI::ComputePipeline depthGradients;
    NoorRHI::ComputePipeline compositeBackward;
    NoorRHI::ComputePipeline projectBackward;
    std::array<NoorRHI::Buffer<float>, 5> parameters;
    std::array<NoorRHI::Buffer<float>, 5> gradients;
    NoorRHI::Buffer<NoorRHI::float4> projected;
    NoorRHI::Buffer<NoorRHI::uint> order;
    NoorRHI::Buffer<float> image;
    NoorRHI::Buffer<float> transmittance;
    NoorRHI::Buffer<NoorRHI::uint> contributors;
    NoorRHI::Buffer<NoorRHI::float4> moments;
    NoorRHI::Buffer<NoorRHI::float4> normalSums;
    NoorRHI::Buffer<NoorRHI::float4> surfaceNormalImage;
    NoorRHI::Buffer<float> normalLosses;
    NoorRHI::Buffer<float> depthGradientImage;
    NoorRHI::Buffer<float> imageGradient;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> splatGradients;
    NoorRHI::Readback<float> imageReadback;
    NoorRHI::Readback<NoorRHI::float4> momentReadback;
    NoorRHI::Readback<float> normalLossReadback;
    std::array<NoorRHI::Readback<float>, 5> gradientReadbacks;
    SurfelRendering::Arguments arguments{};
};

}
