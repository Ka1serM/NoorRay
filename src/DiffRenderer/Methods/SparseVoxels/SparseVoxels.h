#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <expected>
#include <random>
#include <vector>

#include "DiffRenderer/Methods/Method.h"
#include "DiffRenderer/Training/GpuAdam.h"
#include "DiffRenderer/Training/PrefixScan.h"
#include "DiffRenderer/Training/RadixSort.h"
#include "NoorRHI/NoorRHI.h"
#include "Shaders/SparseVoxelLayout.h"

namespace DiffRenderer::Methods {

//! SVRaster (Sun et al. 2025): adaptive sparse voxels of an octree with trilinear density and SH colours, rasterized in a view-dependent order.
class SparseVoxels final : public Method {
public:
    const Description& getDescription() const override;
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, const Scenes::Dataset& dataset, const Settings& settings) override;
    //! Trains with the loss of SVRaster; the shared loss of the comparison is not used.
    [[nodiscard]] std::expected<double, NoorRHI::Error> step(const Target& target, Training::Loss& loss) override;
    [[nodiscard]] std::expected<void, NoorRHI::Error> render(const Scenes::Camera& camera, Core::Image& image) override;
    Statistics getStatistics() const override;
    //! Samples the density and the view-independent colour of the voxels inside the bounds on a dense grid around the voxels that stop light.
    [[nodiscard]] std::expected<std::optional<TrainedVolume>, NoorRHI::Error> readVolume() override;
    void close() override;

    struct Regularizers {
        bool distortion = false;
        //! As in SVRaster, this loss has no gradient to the voxel weights, so a check of the densities leaves it out.
        bool colorConcentration = false;
    };

    //! The densities of the grid points and the SH coefficients of the voxels, or their gradients.
    struct Fields {
        std::vector<float> densities;
        std::vector<float> sh0;
        std::vector<float> shRest;
    };

    //! The loss of one view and its gradients, without an update; for the gradient checks.
    [[nodiscard]] std::expected<double, NoorRHI::Error> computeLoss(const Target& target, double supersampling, Regularizers regularizers);
    [[nodiscard]] std::expected<Fields, NoorRHI::Error> readParameters() const;
    [[nodiscard]] std::expected<Fields, NoorRHI::Error> readGradients() const;
    [[nodiscard]] std::expected<void, NoorRHI::Error> writeParameters(const Fields& fields);

    //! The leaf voxels as the CPU holds them: the 48-bit octree path and the level of each voxel.
    struct Layout {
        std::vector<std::uint64_t> paths;
        std::vector<std::uint32_t> levels;
    };

    //! The schedule of SVRaster for 20000 iterations, scaled to the planned iterations.
    struct Schedule {
        int iterations = 0;
        int adaptFrom = 0;
        int adaptEvery = 1;
        int pruneUntil = 0;
        int subdivideUntil = 0;
        //! Scaled from the subdivision of every voxel that the configuration sets.
        int subdivideAllUntil = 0;
        int distortionFrom = 0;
        int variationFrom = 0;
        int variationUntil = 0;
        int learningRateDecay = 0;
        double multiplier = 1.0;
    };

    //! The settings of SVRaster that depend on the kind of the dataset.
    struct Configuration {
        std::uint32_t outsideLevel = 0;
        std::uint32_t shDegreeStart = 0;
        float sampleThreshold = 1.0f;
        int subdivideAllUntil = 0;
        float transmittanceConcentration = 0.0f;
        float transmittanceInside = 0.0f;
        //! An unbounded scene renders on a black background and adds the mean colour of the render times the transmittance.
        bool meanBackground = false;
        NoorRHI::float3 background{};
        NoorRHI::float3 boundCenter{};
        float boundRadius = 1.0f;
    };

    //! Prune and subdivide masks of SVRaster from the statistics of the train views; empty masks keep the layout.
    struct Adaptation {
        std::vector<std::uint32_t> sources;
        //! The child of the source, or eight for a voxel that keeps its source.
        std::vector<std::uint32_t> children;
        Layout layout;
    };

    static Schedule getSchedule(int iterations);
    static Configuration getConfiguration(const Scenes::Dataset& dataset);
    static Layout getDenseLayout(std::uint32_t outsideLevel, std::uint32_t insideLevels);
    static Layout getShellLayout(std::uint32_t shellLevel);
    static void subdivide(Layout& layout, const std::vector<bool>& mask);
    //! torch.quantile with linear interpolation.
    static float getQuantile(std::vector<float> values, double quantile);

private:
    enum class Pass : std::uint8_t { Train, Evaluate, Weigh };

    struct VoxelBox {
        std::array<float, 3> lower{};
        float size = 0.0f;
    };

    VoxelBox getVoxelBox(std::size_t voxel) const;

    struct Frame {
        SparseVoxelLayout::Camera camera{};
        std::uint32_t width = 0;
        std::uint32_t height = 0;
    };

    [[nodiscard]] std::expected<void, NoorRHI::Error> submit(NoorRHI::CommandList&& list);
    [[nodiscard]] std::expected<void, NoorRHI::Error> openVoxels(const Layout& layout);
    [[nodiscard]] std::expected<void, NoorRHI::Error> openParameters();
    [[nodiscard]] std::expected<std::vector<float>, NoorRHI::Error> measureSampleRates(const Layout& layout);
    [[nodiscard]] std::expected<Layout, NoorRHI::Error> initializeLayout();
    [[nodiscard]] std::expected<void, NoorRHI::Error> linkGrid(const NoorRHI::Buffer<float>& cornerValues);
    [[nodiscard]] std::expected<void, NoorRHI::Error> reserveSorting(std::size_t count);
    [[nodiscard]] std::expected<std::uint32_t, NoorRHI::Error> prepare(const Frame& frame, Pass pass);
    [[nodiscard]] std::expected<double, NoorRHI::Error> computeGradients(const Target& target, double supersampling, Regularizers regularizers, bool update);
    [[nodiscard]] std::expected<void, NoorRHI::Error> recordRaster(NoorRHI::CommandList& list, const Frame& frame, Pass pass, std::uint32_t instances,
                                                                   Regularizers regularizers);
    SparseVoxelLayout::ImageArguments getImageArguments(const Frame& frame, const Scenes::Camera& camera, NoorRHI::Ptr<NoorRHI::uint> target) const;
    void recordImage(NoorRHI::CommandList& list, const Frame& frame, const Scenes::Camera& camera, NoorRHI::Ptr<NoorRHI::uint> target, bool training);
    void recordFill(NoorRHI::CommandList& list, std::uint64_t address, std::size_t count, NoorRHI::uint value) const;
    void recordOptimizer(NoorRHI::CommandList& list);
    [[nodiscard]] std::expected<void, NoorRHI::Error> adapt(bool pruning, bool subdividing);
    [[nodiscard]] std::expected<void, NoorRHI::Error> weighViews();
    [[nodiscard]] std::expected<void, NoorRHI::Error> rebuild(const Adaptation& adaptation, bool resetPriorities);
    Frame getFrame(const Scenes::Camera& camera, double supersampling) const;
    SparseVoxelLayout::Voxels getVoxels() const;
    SparseVoxelLayout::RasterArguments getRasterArguments(const Frame& frame, Pass pass, std::uint32_t instances, Regularizers regularizers) const;

    NoorRHI::Device* device = nullptr;
    const Scenes::Dataset* dataset = nullptr;
    Settings settings;
    Schedule schedule;
    Configuration configuration;
    NoorRHI::float4 scene{};
    std::mt19937_64 random;

    NoorRHI::ComputePipeline preparePipeline;
    NoorRHI::ComputePipeline countPipeline;
    NoorRHI::ComputePipeline duplicatePipeline;
    NoorRHI::ComputePipeline clearRangesPipeline;
    NoorRHI::ComputePipeline identifyRangesPipeline;
    NoorRHI::ComputePipeline rasterizePipeline;
    NoorRHI::ComputePipeline rasterizeBackwardPipeline;
    NoorRHI::ComputePipeline scatterPipeline;
    NoorRHI::ComputePipeline variationPipeline;
    NoorRHI::ComputePipeline mergePipeline;
    NoorRHI::ComputePipeline sampleRatePipeline;
    NoorRHI::ComputePipeline resampleTargetPipeline;
    NoorRHI::ComputePipeline sumRawPipeline;
    NoorRHI::ComputePipeline resamplePipeline;
    NoorRHI::ComputePipeline ssimRowsPipeline;
    NoorRHI::ComputePipeline ssimColumnsPipeline;
    NoorRHI::ComputePipeline ssimGradientRowsPipeline;
    NoorRHI::ComputePipeline ssimGradientColumnsPipeline;
    NoorRHI::ComputePipeline resampleBackwardPipeline;
    NoorRHI::ComputePipeline sumGradientsPipeline;
    NoorRHI::ComputePipeline finishGradientsPipeline;
    NoorRHI::ComputePipeline fillPipeline;
    NoorRHI::ComputePipeline cornerKeysPipeline;
    NoorRHI::ComputePipeline markUniquePipeline;
    NoorRHI::ComputePipeline countUniquePipeline;
    NoorRHI::ComputePipeline linkCornersPipeline;
    NoorRHI::ComputePipeline gatherCornersPipeline;
    Training::GpuAdam adam;
    Training::PrefixScan scan;
    Training::RadixSort sort;
    std::size_t sortCapacity = 0;
    std::size_t scanCapacity = 0;

    Layout layout;
    std::uint32_t voxelCount = 0;
    std::uint32_t gridCount = 0;
    std::uint32_t shDegree = 0;
    NoorRHI::Buffer<std::uint64_t> paths;
    NoorRHI::Buffer<NoorRHI::uint> levels;
    NoorRHI::Buffer<NoorRHI::uint> corners;
    NoorRHI::Buffer<float> densities;
    NoorRHI::Buffer<float> sh0;
    NoorRHI::Buffer<float> shRest;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> densityGradients;
    NoorRHI::Buffer<float> sh0Gradients;
    NoorRHI::Buffer<float> shRestGradients;
    std::array<NoorRHI::Buffer<float>, 2> densityMoments;
    std::array<NoorRHI::Buffer<float>, 2> sh0Moments;
    std::array<NoorRHI::Buffer<float>, 2> shRestMoments;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> priorities;

    NoorRHI::Buffer<NoorRHI::float4> centers;
    NoorRHI::Buffer<float> geometry;
    NoorRHI::Buffer<float> colors;
    NoorRHI::Buffer<std::uint64_t> boxes;
    NoorRHI::Buffer<NoorRHI::uint> quadrants;
    NoorRHI::Buffer<NoorRHI::uint> duplicates;
    NoorRHI::Buffer<NoorRHI::uint> offsets;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> geometryGradients;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> colorGradients;
    NoorRHI::Buffer<NoorRHI::Atomic<NoorRHI::uint>> cameraWeights;
    NoorRHI::Buffer<NoorRHI::uint> maxWeights;
    NoorRHI::Buffer<float> intervals;

    NoorRHI::Buffer<NoorRHI::uint> instanceCounts;
    NoorRHI::Readback<NoorRHI::uint> instanceReadback;
    NoorRHI::Buffer<std::uint64_t> keys;
    NoorRHI::Buffer<NoorRHI::uint> values;
    NoorRHI::Buffer<std::uint64_t> ranges;
    NoorRHI::Buffer<NoorRHI::Atomic<NoorRHI::uint>> tileLast;

    NoorRHI::Buffer<float> raw;
    NoorRHI::Buffer<float> transmittance;
    NoorRHI::Buffer<float> distortion;
    NoorRHI::Buffer<NoorRHI::uint> contributors;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> rawGradients;
    NoorRHI::Buffer<float> transmittanceGradients;
    NoorRHI::Buffer<float> targetResampled;
    NoorRHI::Buffer<float> output;
    NoorRHI::Buffer<float> outputGradients;
    NoorRHI::Buffer<float> rows;
    NoorRHI::Buffer<float> partials;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> sums;
    NoorRHI::Readback<NoorRHI::Atomic<float>> sumsReadback;
    NoorRHI::Readback<float> imageReadback;
    NoorRHI::Buffer<SparseVoxelLayout::Camera> trainCameras;

    int iteration = 0;
    std::uint32_t optimizerStep = 0;
};

}
