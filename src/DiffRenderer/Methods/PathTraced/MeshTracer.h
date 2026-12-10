#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "DiffRenderer/Core/Image.h"
#include "DiffRenderer/Methods/Mesh/SurfaceMesh.h"
#include "DiffRenderer/Methods/Mesh/TextureAtlas.h"
#include "DiffRenderer/Methods/PathTraced/Shaders/ProjectiveTracing.h"
#include "DiffRenderer/Scenes/Dataset.h"
#include "DiffRenderer/Training/PrefixScan.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Methods {

//! The samples per pixel of the three estimators of prb_projective: continuous (sppc), primary (sppp) and indirect (sppi) discontinuities.
struct TraceBudget {
    std::uint32_t continuous = 32;
    std::uint32_t primary = 32;
    std::uint32_t indirect = 128;
    bool boundary = true;
};

//! Path replay backpropagation with projective sampling of the visibility discontinuities (Mitsuba 3 prb_projective) on one triangle mesh in an environment.
class MeshTracer {
public:
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, std::size_t maxPixels, std::uint32_t maxSamples,
                                                           NoorRHI::float3 background);
    void close();
    [[nodiscard]] std::expected<void, NoorRHI::Error> upload(const SurfaceMesh& mesh);
    [[nodiscard]] std::expected<void, NoorRHI::Error> download(SurfaceMesh& mesh) const;
    //! Shades with the bilinear texture of six values per texel from now on, until the next upload of a mesh.
    [[nodiscard]] std::expected<void, NoorRHI::Error> setTexture(const TextureAtlas& atlas, std::span<const float> values);
    [[nodiscard]] std::expected<void, NoorRHI::Error> downloadTexture(std::span<float> values) const;
    //! The latitude-longitude environment of Mitsuba, three values per texel, rows from the north pole.
    [[nodiscard]] std::expected<void, NoorRHI::Error> setEnvironment(std::uint32_t width, std::uint32_t height, std::span<const float> values);
    [[nodiscard]] std::expected<void, NoorRHI::Error> downloadEnvironment(std::span<float> values) const;
    //! Builds the guiding octree of the indirect discontinuities for the view; it submits and reads back between the levels.
    [[nodiscard]] std::expected<void, NoorRHI::Error> prepareGuiding(const Scenes::Camera& camera, std::uint32_t seed);
    [[nodiscard]] std::expected<void, NoorRHI::Error> recordForward(NoorRHI::CommandList& list, const Scenes::Camera& camera, std::uint32_t seed,
                                                                    std::uint32_t samples);
    void recordBackward(NoorRHI::CommandList& list, const TraceBudget& budget);
    void recordClamp(NoorRHI::CommandList& list) const;
    //! Refits the acceleration structure after the positions change; a rebuild keeps its quality after large moves.
    [[nodiscard]] std::expected<void, NoorRHI::Error> updateScene(bool rebuild);
    [[nodiscard]] std::expected<void, NoorRHI::Error> render(const Scenes::Camera& camera, std::uint32_t samples, Core::Image& image);
    [[nodiscard]] std::expected<void, NoorRHI::Error> downloadGradients(std::span<float> positions, std::span<float> materials,
                                                                        std::span<float> environment) const;

    NoorRHI::Ptr<float> getImage() const { return image.getPtr(); }
    NoorRHI::Ptr<float> getImageGradient() const { return imageGradient.getPtr(); }
    NoorRHI::Ptr<float> getPositions() const { return positions.getPtr(); }
    NoorRHI::Ptr<float> getPositionGradient() const { return positionGradient.getPtr(); }
    NoorRHI::Ptr<float> getMaterials() const { return materials.getPtr(); }
    NoorRHI::Ptr<float> getMaterialGradient() const { return materialGradient.getPtr(); }
    NoorRHI::Ptr<float> getEnvironment() const { return environment.getPtr(); }
    NoorRHI::Ptr<float> getEnvironmentGradient() const { return environmentGradient.getPtr(); }
    std::uint32_t getMaterialValueCount() const { return static_cast<std::uint32_t>(materials.getSize()); }
    std::uint32_t getEnvironmentValueCount() const { return arguments.environmentWidth * arguments.environmentHeight * 3; }
    std::uint32_t getVertexCount() const { return arguments.vertexCount; }
    std::uint32_t getTriangleCount() const { return arguments.triangleCount; }

private:
    [[nodiscard]] std::expected<void, NoorRHI::Error> buildScene();
    [[nodiscard]] std::expected<void, NoorRHI::Error> openGuiding();
    [[nodiscard]] std::expected<void, NoorRHI::Error> openTargets(std::size_t pixels);
    void setCamera(const Scenes::Camera& camera, std::uint32_t seed);
    void recordPrepare(NoorRHI::CommandList& list) const;
    void recordScan(NoorRHI::CommandList& list, NoorRHI::Ptr<float> input, NoorRHI::Ptr<float> output, std::uint32_t count, std::size_t level) const;
    void recordGather(NoorRHI::CommandList& list, NoorRHI::AtomicPtr<float> source, NoorRHI::Ptr<float> destination, std::size_t count) const;
    [[nodiscard]] std::expected<bool, NoorRHI::Error> findThreshold();
    [[nodiscard]] std::expected<std::uint32_t, NoorRHI::Error> collectPoints();
    [[nodiscard]] std::expected<void, NoorRHI::Error> buildOctree(std::uint32_t pointCount);
    [[nodiscard]] std::expected<void, NoorRHI::Error> weighLeaves();

    NoorRHI::Device* device = nullptr;
    std::size_t maxPixels = 0;
    std::uint32_t maxSamples = 0;
    NoorRHI::ComputePipeline addCornerNormals;
    NoorRHI::ComputePipeline finishNormals;
    NoorRHI::ComputePipeline backpropagateNormals;
    NoorRHI::ComputePipeline backpropagateCorners;
    NoorRHI::ComputePipeline buildEnvironmentRows;
    NoorRHI::ComputePipeline buildEnvironmentMarginal;
    NoorRHI::ComputePipeline renderSamples;
    NoorRHI::ComputePipeline resolveImage;
    NoorRHI::ComputePipeline computeAdjoints;
    NoorRHI::ComputePipeline replaySamples;
    NoorRHI::ComputePipeline writePrimaryWeights;
    NoorRHI::ComputePipeline writeIndirectWeights;
    NoorRHI::ComputePipeline samplePrimaryBoundary;
    NoorRHI::ComputePipeline scanBlocks;
    NoorRHI::ComputePipeline addScanOffsets;
    NoorRHI::ComputePipeline traceSeeds;
    NoorRHI::ComputePipeline initializeOctree;
    NoorRHI::ComputePipeline locatePoints;
    NoorRHI::ComputePipeline splitNodes;
    NoorRHI::ComputePipeline assignPoints;
    NoorRHI::ComputePipeline classifyChildren;
    NoorRHI::ComputePipeline compactChildren;
    NoorRHI::ComputePipeline remapPoints;
    NoorRHI::ComputePipeline flushNodes;
    NoorRHI::ComputePipeline estimateLeafMasses;
    NoorRHI::ComputePipeline writeLeafWeights;
    NoorRHI::ComputePipeline sampleIndirectBoundary;
    NoorRHI::ComputePipeline gatherGradients;
    NoorRHI::ComputePipeline clampParameters;
    Training::PrefixScan prefixScan;
    NoorRHI::AccelerationStructure blas;
    NoorRHI::AccelerationStructure tlas;
    NoorRHI::Buffer<float> positions;
    NoorRHI::Buffer<NoorRHI::uint> triangles;
    NoorRHI::Buffer<NoorRHI::uint> oppositeEdges;
    NoorRHI::Buffer<float> normals;
    NoorRHI::Buffer<float> normalSums;
    NoorRHI::Buffer<float> normalSumGradients;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> normalAccumulator;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> normalGradients;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> positionAccumulator;
    NoorRHI::Buffer<float> positionGradient;
    NoorRHI::Buffer<float> materials;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> materialAccumulator;
    NoorRHI::Buffer<float> materialGradient;
    NoorRHI::Buffer<float> cornerUvs;
    NoorRHI::Buffer<float> primaryCdf;
    NoorRHI::Buffer<float> edgeCdf;
    NoorRHI::Buffer<float> environment;
    NoorRHI::Buffer<float> environmentRows;
    NoorRHI::Buffer<float> environmentRowIntegrals;
    NoorRHI::Buffer<float> environmentMarginal;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> environmentAccumulator;
    NoorRHI::Buffer<float> environmentGradient;
    NoorRHI::Buffer<float> sampleRadiance;
    NoorRHI::Buffer<float> radiance;
    NoorRHI::Buffer<float> image;
    NoorRHI::Buffer<float> imageGradient;
    NoorRHI::Buffer<float> adjoint;
    NoorRHI::Buffer<float> points;
    NoorRHI::Buffer<NoorRHI::uint> pointNodes;
    NoorRHI::Buffer<float> nodes;
    NoorRHI::Buffer<float> nextNodes;
    NoorRHI::Buffer<float> leaves;
    NoorRHI::Buffer<NoorRHI::Atomic<NoorRHI::uint>> childCounts;
    NoorRHI::Buffer<NoorRHI::uint> leafFlags;
    NoorRHI::Buffer<NoorRHI::uint> leafRanks;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> leafMass;
    NoorRHI::Buffer<float> leafCdf;
    NoorRHI::Buffer<float> scanInput;
    std::vector<NoorRHI::Buffer<float>> scanTotals;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> statistics;
    NoorRHI::Buffer<NoorRHI::Atomic<NoorRHI::uint>> counters;
    NoorRHI::Readback<float> imageReadback;
    //! The construction threshold of the octree, estimated once as Mitsuba does; negative until then.
    float massThreshold = -1.0f;
    bool guided = false;
    ProjectiveTracing::Arguments arguments{};
};

}
