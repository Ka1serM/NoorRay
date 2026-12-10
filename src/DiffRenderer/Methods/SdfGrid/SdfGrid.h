#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "DiffRenderer/Methods/Method.h"
#include "DiffRenderer/Methods/SdfGrid/Shaders/SurfaceRendering.h"
#include "DiffRenderer/Methods/SdfGrid/SurfaceKernels.h"
#include "DiffRenderer/Training/GpuAdam.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Methods {

//! A parameter array with its gradient and the two Adam moments.
struct GridParameters {
    NoorRHI::Buffer<float> values;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> gradients;
    NoorRHI::Buffer<float> first;
    NoorRHI::Buffer<float> second;

    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, std::size_t count);
    Training::AdamGroup getGroup(float learningRate) const;
    NoorRHI::Ptr<float> getGradientPtr() const { return NoorRHI::Ptr<float>(gradients.getPtr().getAddress()); }
};

//! Wang et al. 2024: an SDF grid with principled BSDF nodes under an environment map, sphere traced with the relaxed boundary term.
class SdfGrid final : public Method {
public:
    const Description& getDescription() const override;
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, const Scenes::Dataset& dataset, const Settings& settings) override;
    //! Adds the gradient of one view; every batchSize views run one Adam step, the projections, the redistancing and the schedule.
    [[nodiscard]] std::expected<double, NoorRHI::Error> step(const Target& target, Training::Loss& loss) override;
    [[nodiscard]] std::expected<void, NoorRHI::Error> render(const Scenes::Camera& camera, Core::Image& image) override;
    Statistics getStatistics() const override;
    //! The zero level set with the materials of the nodes at its vertices.
    [[nodiscard]] std::expected<std::optional<TrainedMesh>, NoorRHI::Error> readMesh() override;
    //! Keeps a copy of the SDF on the CPU for writeMesh.
    void close() override;
    //! Writes the zero level set of the last trained SDF as a binary PLY.
    [[nodiscard]] std::expected<void, std::string> writeMesh(const std::filesystem::path& path) const;

private:
    [[nodiscard]] std::expected<void, NoorRHI::Error> openGrid(const SurfaceRendering::Grid& chosen, const GridParameters* sourceSdf,
                                                               const GridParameters* sourceMaterial);
    [[nodiscard]] std::expected<void, NoorRHI::Error> openImage(std::uint32_t width, std::uint32_t height);
    [[nodiscard]] std::expected<std::vector<float>, NoorRHI::Error> downloadSdf() const;
    [[nodiscard]] std::expected<void, NoorRHI::Error> submit(NoorRHI::CommandList&& list) const;
    SurfaceRendering::Arguments getArguments(const Scenes::Camera& camera) const;
    SurfaceRendering::Arguments getGridArguments() const;
    void recordUpdate(NoorRHI::CommandList& list);
    float getLearningRate() const;

    NoorRHI::Device* device = nullptr;
    Settings settings;
    Training::GpuAdam adam;
    SurfaceKernels kernels;
    SurfaceRendering::Grid grid{};
    GridParameters sdf;
    GridParameters material;
    GridParameters environment;
    NoorRHI::Buffer<float> environmentRows;
    NoorRHI::Buffer<float> environmentMarginal;
    NoorRHI::Buffer<float> distances;
    NoorRHI::Buffer<NoorRHI::uint> frozen;
    NoorRHI::Buffer<float> image;
    NoorRHI::Buffer<float> imageGradient;
    NoorRHI::Readback<float> imageReadback;
    std::uint32_t imageWidth = 0;
    std::uint32_t imageHeight = 0;
    NoorRHI::float3 boundsLower{};
    NoorRHI::float3 boundsUpper{};
    //! The side of the unit cube of the paper in the units of the dataset.
    float cubeSide = 1.0f;
    NoorRHI::float4 background{};
    std::uint32_t stage = 0;
    std::uint32_t iteration = 0;
    std::uint32_t update = 0;
    std::uint32_t gridAdamStep = 0;
    std::uint32_t environmentAdamStep = 0;
    std::vector<float> closedSdf;
    SurfaceRendering::Grid closedGrid{};
};

}
