#pragma once

#include <cstdint>
#include <expected>
#include <unordered_map>

#include "NoorRHI/Pipelines/Pipeline.h"
#include "NoorRHI/Resources/Buffer.h"
#include "NoorRHI/Resources/Image.h"
#include "NoorRHI/Resources/Sampler.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Scene/Volume.h"
#include "NoorRay/Shaders/Common/GpuRecords.h"

namespace NoorRay::Gpu {

//! As near a cube as the largest side allows; without 3D images it holds the words the shaders filter themselves, in the same rows.
struct BrickAtlas {
    Core::uint3 bricks;
    Core::uint3 size;
    std::uint32_t rowBytes = 0;
    bool images = false;

    std::size_t getWords() const { return std::size_t{rowBytes / 4} * size.y * size.z; }
};

[[nodiscard]] std::expected<BrickAtlas, Core::Error> layoutAtlas(const NoorRHI::Device& device, std::size_t bricks, NoorRHI::ImageFormat format,
                                                                 std::uint32_t texelBytes);
//! A sampled 3D image of the atlas; nothing on a device without 3D images.
[[nodiscard]] std::expected<void, Core::Error> openAtlas(NoorRHI::Device& device, NoorRHI::Image& image, const BrickAtlas& atlas, NoorRHI::ImageFormat format,
                                                         const char* name);

//! The bricks of a Sparse volume on the device: a node table, the records of the cells of its nodes, and the density and emission atlases.
struct BrickVolume {
    NoorRHI::Buffer<std::uint32_t> nodes;
    NoorRHI::Buffer<NoorRHI::uint2> records;
    //! The atlas words, which a device without 3D images filters itself; empty with images.
    NoorRHI::Buffer<std::uint32_t> densityWords;
    NoorRHI::Buffer<std::uint32_t> emissionWords;
    NoorRHI::Buffer<std::uint32_t> albedoWords;
    NoorRHI::Image density;
    NoorRHI::Image emission;
    NoorRHI::Image albedo;
    NoorRHI::Buffer<NoorRHI::Atomic<std::uint32_t>> maximum;
    //! The cell of the corner of node 0, the nodes per axis and the bricks per atlas side.
    Scene::GridCoord originCell;
    Core::uint3 nodeCount;
    Core::uint3 atlas;
    std::uint32_t texelBytes = 1;
    std::uint32_t densityRowWords = 0;
    std::uint32_t emissionRowWords = 0;
    //! The index space box of the cells.
    Core::Bounds bounds;
    bool emissionAtlas = false;
    //! A colour atlas, for a colour that varies; the largest extinction per unit density over its colours.
    bool albedoAtlas = false;
    float extinctionBound = 0.0f;
    //! The emission of each emitting cell when it is the same everywhere; any() when the volume emits.
    Core::float3 constantEmission;
    bool emits = false;
};

//! The host only lists the leaves and cells and the GPU evaluates the fields; a volume rebuilds only when its grids or fields change.
class BrickVolumes {
public:
    //! Marks every volume unused; get marks those it returns, and sweep drops the rest.
    void begin();
    [[nodiscard]] std::expected<const BrickVolume*, Core::Error> get(NoorRHI::Device& device, const Scene::Volume& volume);
    void sweep();

    //! Fills the brick fields of a volume record.
    void fill(const BrickVolume& bricks, Shaders::VolumeRecord& record) const;
    //! The trilinear sampler of the atlases, which clamps to their edges.
    [[nodiscard]] std::expected<NoorRHI::SamplerHandle, Core::Error> getSampler(NoorRHI::Device& device);

private:
    struct Entry {
        BrickVolume bricks;
        bool used = false;
    };

    [[nodiscard]] std::expected<void, Core::Error> build(NoorRHI::Device& device, const Scene::Volume& volume, BrickVolume& bricks);

    std::unordered_map<std::uint64_t, Entry> volumes;
    NoorRHI::ComputePipeline builder;
    NoorRHI::Sampler sampler;
};

}
