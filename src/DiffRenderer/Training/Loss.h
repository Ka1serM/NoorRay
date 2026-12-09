#pragma once

#include <array>
#include <cstdint>
#include <expected>

#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Training {

enum class LossKind : std::uint8_t {
    //! 0.8 L1 + 0.2 (1 - SSIM), with an 11x11 Gaussian window of sigma 1.5, as in 3DGS.
    L1Ssim,
    L2,
    //! L1Ssim plus the Charbonnier loss of the Sobel gradients of the luminance residual, with the weight of the LichtFeld Studio preset of the pipeline.
    L1SsimEdges,
};

//! The image loss that every method shares, on the GPU, so that all methods optimize the same objective.
class Loss {
public:
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, std::uint32_t maxWidth, std::uint32_t maxHeight, LossKind kind);
    //! Records the loss against the RGBA8 target, whose background is shifted by backgroundShift, writes dLoss/dImage and adds the loss to the value.
    void record(NoorRHI::CommandList& list, NoorRHI::Ptr<float> image, NoorRHI::Ptr<NoorRHI::uint> target, NoorRHI::Ptr<float> gradient, std::uint32_t width,
                std::uint32_t height, NoorRHI::float3 backgroundShift = {});
    //! Records the download of the loss value; read() returns it after the list completes.
    void recordReadback(NoorRHI::CommandList& list);
    [[nodiscard]] std::expected<double, NoorRHI::Error> read();
    //! The value of the readback before the latest, which a method that keeps one step in flight reads while the GPU runs the latest.
    [[nodiscard]] std::expected<double, NoorRHI::Error> readEarlier();
    LossKind getKind() const { return kind; }

private:
    [[nodiscard]] std::expected<double, NoorRHI::Error> readSlot(std::uint32_t slot);

    NoorRHI::Device* device = nullptr;
    LossKind kind = LossKind::L1Ssim;
    NoorRHI::ComputePipeline filterMomentRows;
    NoorRHI::ComputePipeline filterMomentColumns;
    NoorRHI::ComputePipeline filterPartialRows;
    NoorRHI::ComputePipeline filterPartialColumns;
    NoorRHI::ComputePipeline squaredError;
    NoorRHI::ComputePipeline sumLosses;
    NoorRHI::ComputePipeline edgeCoefficients;
    NoorRHI::ComputePipeline edgeGradient;
    NoorRHI::Buffer<float> rows;
    NoorRHI::Buffer<float> partials;
    NoorRHI::Buffer<float> groupLosses;
    NoorRHI::Buffer<float> value;
    //! Two readbacks, so the GPU can write one while the CPU reads the other.
    std::array<NoorRHI::Readback<float>, 2> readbacks;
    std::uint32_t readbackCount = 0;
    std::uint32_t maxWidth = 0;
    std::uint32_t maxHeight = 0;
    //! True while the value holds the sum of the records since the last readback.
    bool accumulating = false;
    bool oversized = false;
};

}
