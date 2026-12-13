#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <unordered_map>

#include "NoorRHI/Resources/Buffer.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Gpu/BrickVolumes.h"
#include "NoorRay/Gpu/GraphBakes.h"
#include "NoorRay/Materials/GraphShader.h"
#include "NoorRay/Scene/Scene.h"
#include "NoorRay/Shaders/Common/GpuRecords.h"

namespace NoorRay::Gpu {

class VolumeBuffers {
public:
    //! A density graph volume gets a sparse grid baked once per graph, values and bounds; with exact density, the first graph runs at each point.
    [[nodiscard]] std::expected<void, Core::Error> update(NoorRHI::Device& device, const Scene::Scene& scene, GraphBakes& bakes, const TextureTable& textures);

    //! The medium kernels run the density graph at each point, which is exact but several times slower; takes effect at the next update.
    void setExactDensity(bool exact);
    bool hasExactDensity() const { return exactDensity; }
    //! True while a density grid waits for its brick count; until then its volume is empty.
    bool isBaking() const { return baking; }
    NoorRHI::Ptr<Shaders::VolumeRecord> getRecords() const { return records.getPtr(); }
    std::uint32_t getCount() const { return count; }
    //! The density program that the medium kernels run, or null when no volume has a density graph.
    const std::shared_ptr<const Materials::GraphCode>& getGraphCode() const { return graphCode; }
    //! The density program that the next update gives for the volumes, written once; update takes it.
    [[nodiscard]] std::expected<std::shared_ptr<const Materials::GraphCode>, Core::Error> predictGraphCode(std::span<const Scene::Volume> volumes);
    //! True when an update with the volumes gives the frame a volume, as getCount() > 0 unless the bricks of every volume fail.
    static bool showsAny(std::span<const Scene::Volume> volumes);

private:
    struct Grid {
        VolumeGrid device;
        bool used = false;
    };
    //! The last grid of a volume that finished baking, with the shape that it was baked for.
    struct Shown {
        std::uint64_t hash = 0;
        Core::Bounds bounds;
        Core::uint3 resolution;
        Core::uint3 maskResolution;
        bool emission = false;
        bool mask = false;
    };

    [[nodiscard]] std::expected<void, Core::Error> updateGraphCode(std::span<const Scene::Volume> volumes);
    //! Null while the grid still bakes; hash gets the key of the grid in grids.
    [[nodiscard]] std::expected<const VolumeGrid*, Core::Error> getGrid(NoorRHI::Device& device, const Scene::Volume& volume, GraphBakes& bakes,
                                                                        const TextureTable& textures, std::uint64_t& hash);

    //! The device grids by the hash of their graph and grid or of their file densities; a grid no volume uses at an update goes.
    std::unordered_map<std::uint64_t, Grid> grids;
    //! By volume handle: while a changed density graph bakes, as in each frame of an animation, the volume keeps its last grid.
    std::unordered_map<std::uint64_t, Shown> shown;
    NoorRHI::Buffer<Shaders::VolumeRecord> records;
    //! The bricks of the Sparse volumes, built once per change of their grids or fields.
    BrickVolumes bricks;
    bool exactDensity = false;
    bool baking = false;
    std::shared_ptr<const Materials::Graph> codeGraph;
    std::shared_ptr<const Materials::GraphCode> graphCode;
    std::shared_ptr<const Materials::Graph> predictedGraph;
    std::shared_ptr<const Materials::GraphCode> predictedCode;
    std::uint32_t count = 0;
};

}
