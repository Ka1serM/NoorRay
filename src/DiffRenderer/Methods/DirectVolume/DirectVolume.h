#pragma once

#include <array>
#include <expected>
#include <vector>

#include "DiffRenderer/Core/Adam.h"
#include "DiffRenderer/Methods/Method.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Methods {

//! DiffDVR (Weiss and Westermann 2021): the known scalar volume stays fixed and only its piecewise-linear RGBA transfer function trains.
class DirectVolume final : public Method {
public:
    const Description& getDescription() const override;
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, const Scenes::Dataset& dataset, const Settings& settings) override;
    [[nodiscard]] std::expected<double, NoorRHI::Error> step(const Target& target, Training::Loss& loss) override;
    [[nodiscard]] std::expected<void, NoorRHI::Error> render(const Scenes::Camera& camera, Core::Image& image) override;
    Statistics getStatistics() const override;
    void close() override;
    //! The mean absolute difference from the transfer function that rendered the targets, of the colours and of the extinctions.
    std::array<double, 2> getTransferFunctionError() const;

private:
    void recordTransferFunction(NoorRHI::CommandList& list);
    void recordMarch(NoorRHI::CommandList& list, const NoorRHI::ComputePipeline& pipeline, const Scenes::Camera& camera, bool training) const;
    [[nodiscard]] std::expected<void, NoorRHI::Error> submit(NoorRHI::CommandList&& list);

    NoorRHI::Device* device = nullptr;
    const Scenes::Dataset* dataset = nullptr;
    NoorRHI::ComputePipeline renderPipeline;
    NoorRHI::ComputePipeline backwardPipeline;
    NoorRHI::Buffer<float> volume;
    NoorRHI::Buffer<NoorRHI::float4> transferFunction;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> gradients;
    NoorRHI::Readback<NoorRHI::Atomic<float>> gradientReadback;
    NoorRHI::Buffer<float> image;
    NoorRHI::Buffer<float> imageGradients;
    NoorRHI::Readback<float> imageReadback;
    std::vector<NoorRHI::float4> entries;
    std::vector<NoorRHI::Atomic<float>> zeros;
    std::vector<float> colorGradients;
    std::vector<float> extinctionGradients;
    std::vector<float> colors;
    std::vector<float> extinctions;
    Core::Adam colorOptimizer;
    Core::Adam extinctionOptimizer;
    float stepSize = 0.0f;
};

}
