#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <random>
#include <vector>

#include "DiffRenderer/Methods/GaussianSplatting/GaussianModel.h"
#include "DiffRenderer/Methods/GaussianSplatting/Shaders/TileSplatting.h"
#include "DiffRenderer/Methods/GaussianSplatting/ViewParameters.h"
#include "DiffRenderer/Methods/Method.h"
#include "DiffRenderer/Training/PrefixScan.h"
#include "DiffRenderer/Training/RadixSort.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Methods {

//! 3D Gaussian Splatting as in Kerbl et al. 2023 and diff-gaussian-rasterization, or its refined variant with MCMC, Mip-Splatting and view refinement.
class GaussianSplatting final : public Method {
public:
    explicit GaussianSplatting(SplattingVariant variant = SplattingVariant::Original) : variant(variant) {}

    const Description& getDescription() const override;
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, const Scenes::Dataset& dataset, const Settings& settings) override;
    [[nodiscard]] std::expected<double, NoorRHI::Error> step(const Target& target, Training::Loss& loss) override;
    [[nodiscard]] std::expected<void, NoorRHI::Error> render(const Scenes::Camera& camera, Core::Image& image) override;
    Statistics getStatistics() const override { return model.getStatistics(); }
    //! The SH of 3DGS were trained by alpha blending in the sRGB encoding, so a renderer that blends in linear radiance sees them a little differently.
    [[nodiscard]] std::expected<std::optional<TrainedGaussians>, NoorRHI::Error> readGaussians() override;
    void close() override {
        static_cast<void>(settle());
        *this = GaussianSplatting(variant);
    }

private:
    [[nodiscard]] std::expected<void, NoorRHI::Error> openPipelines();
    [[nodiscard]] std::expected<void, NoorRHI::Error> openWorkBuffers(std::uint32_t capacity);
    [[nodiscard]] std::expected<void, NoorRHI::Error> openInstanceBuffers(std::uint32_t capacity);
    [[nodiscard]] std::expected<void, NoorRHI::Error> submit(NoorRHI::CommandList&& list) const;
    [[nodiscard]] std::expected<void, NoorRHI::Error> openRefinement(const Scenes::Dataset& dataset);
    //! The trained target refines its view; without one the refined variant renders the view as the dataset has it.
    [[nodiscard]] std::expected<void, NoorRHI::Error> recordForward(NoorRHI::CommandList& list, const Scenes::Camera& camera, bool accumulate,
                                                                    NoorRHI::float4 viewBackground, const Target* trained);
    void recordBackward(NoorRHI::CommandList& list) const;
    void recordViewUpdate(NoorRHI::CommandList& list, std::uint32_t view);
    TileSplatting::Refinement getRefinement(const Target* trained) const;
    [[nodiscard]] std::expected<void, NoorRHI::Error> readInstanceTotal(std::uint32_t slot);
    //! Waits for the step in flight, so the CPU may read or change what it uses.
    [[nodiscard]] std::expected<void, NoorRHI::Error> settle();
    TileSplatting::Parameters getPointers(NoorRHI::Buffer<float> GaussianModel::GroupBuffers::* member) const;

    NoorRHI::Device* device = nullptr;
    SplattingVariant variant = SplattingVariant::Original;
    GaussianModel model;
    NoorRHI::float4 background{};
    int iteration = 0;
    int iterations = 0;
    std::mt19937 random;
    std::uint32_t workCapacity = 0;
    std::uint32_t instanceCapacity = 0;
    std::uint32_t instanceTotal = 0;
    std::uint32_t maxPixels = 0;
    std::uint32_t maxTiles = 0;

    NoorRHI::ComputePipeline preprocess;
    NoorRHI::ComputePipeline gatherTiles;
    NoorRHI::ComputePipeline countInstances;
    NoorRHI::ComputePipeline duplicateKeys;
    NoorRHI::ComputePipeline clearRanges;
    NoorRHI::ComputePipeline identifyRanges;
    NoorRHI::ComputePipeline blend;
    NoorRHI::ComputePipeline blendBackward;
    NoorRHI::ComputePipeline preprocessBackward;
    NoorRHI::ComputePipeline begin;
    NoorRHI::ComputePipeline expose;
    NoorRHI::ComputePipeline normalLoss;
    NoorRHI::ComputePipeline exposeBackward;
    NoorRHI::ComputePipeline finish;
    Training::GpuAdam adam;
    Training::PrefixScan scan;
    Training::RadixSort sort;
    Training::RadixSort depthSort;

    NoorRHI::Buffer<NoorRHI::float4> projected;
    NoorRHI::Buffer<NoorRHI::float4> conics;
    NoorRHI::Buffer<float> colors;
    NoorRHI::Buffer<NoorRHI::uint> tilesTouched;
    NoorRHI::Buffer<NoorRHI::uint> offsets;
    NoorRHI::Buffer<NoorRHI::uint> depthKeys;
    NoorRHI::Buffer<NoorRHI::uint> depthOrder;
    NoorRHI::Buffer<NoorRHI::uint2> checkpoints;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> splatGradients;

    NoorRHI::Buffer<NoorRHI::uint> keys;
    NoorRHI::Buffer<NoorRHI::uint> values;
    NoorRHI::Buffer<NoorRHI::uint> instanceCounts;
    //! Two readbacks of the instance total, so the GPU runs one step while the CPU reads the one before.
    std::array<NoorRHI::Readback<NoorRHI::uint>, 2> instanceTotalReadbacks;
    std::uint32_t readbackSlot = 0;
    //! The step that the GPU may still run; zero when none.
    NoorRHI::Token pending{};
    double lastLoss = 0.0;
    NoorRHI::Buffer<NoorRHI::uint> ranges;
    NoorRHI::Buffer<float> image;
    NoorRHI::Buffer<float> finalTransmittance;
    NoorRHI::Buffer<NoorRHI::uint> lastContributors;
    NoorRHI::Buffer<float> imageGradient;
    NoorRHI::Readback<float> imageReadback;

    NoorRHI::Buffer<float> normals;
    NoorRHI::Buffer<float> normalImage;
    NoorRHI::Buffer<float> normalGradient;
    NoorRHI::Buffer<TileSplatting::Frame> frame;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> sums;
    ViewParameters poses;
    ViewParameters exposures;
    //! The normal prior of each train view as RGBA8 with alpha zero where the prior has no normal, or closed.
    std::vector<NoorRHI::Buffer<NoorRHI::uint>> normalTargets;
    std::vector<float> normalScales;
    TileSplatting::Arguments arguments{};
};

}
