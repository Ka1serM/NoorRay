#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <unordered_map>
#include <vector>

#include "NoorRHI/Pipelines/RayTracing.h"
#include "NoorRHI/Resources/Buffer.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Scene/Scene.h"
#include "NoorRay/Shaders/Common/GpuRecords.h"

namespace NoorRay::Gpu {

//! The GPU streams of one mesh and its BLAS, which is built on first use. blasStale asks for a build, blasRefit for a refit after a position upload.
struct MeshGpu {
    NoorRHI::Buffer<NoorRHI::float3> positions;
    //! The positions before the last upload, which trade places with positions at each upload, so that the motion of a deforming mesh needs no copy.
    NoorRHI::Buffer<NoorRHI::float3> previousPositions;
    NoorRHI::Buffer<std::uint32_t> indices;
    NoorRHI::Buffer<std::uint32_t> normals;
    NoorRHI::Buffer<std::uint32_t> tangents;
    std::array<NoorRHI::Buffer<Core::float2>, Scene::maxUvSets> uvs;
    NoorRHI::Buffer<std::uint32_t> colors;
    NoorRHI::Buffer<std::uint32_t> triangleMaterials;
    NoorRHI::AccelerationStructure blas;
    NoorRHI::Ptr<float> restPositions;
    NoorRHI::Ptr<float> restNormals;
    //! The keyed positions and normals of a deforming mesh, which its BLAS and the shaders interpolate at the time of each ray.
    NoorRHI::Buffer<NoorRHI::float3> motionPositions;
    NoorRHI::Buffer<std::uint32_t> motionNormals;
    std::uint32_t motionKeys = 0;
    std::uint64_t motionVersion = 0;
    bool blasStale = true;
    bool blasRefit = false;
    //! The mesh records show previousPositions until the update after the upload.
    bool moved = false;
    //! A mesh whose positions changed after its build refits from then on; the others take the BLAS that traces fastest.
    bool deforms = false;
    bool opaque = true;
};

//! Meshes stay by handle, so that adding a mesh uploads only that mesh. Records follow the dense scene order.
class MeshBuffers {
public:
    [[nodiscard]] std::expected<void, Core::Error> update(NoorRHI::Device& device, const Scene::Scene& scene, const Scene::SceneChange& change,
                                                          std::span<const std::uint32_t> materialFlags);

    //! Runs after MeshDisplacement::update, which sets the rest streams; it uploads the motion keys of the meshes too.
    [[nodiscard]] std::expected<void, Core::Error> uploadRecords(NoorRHI::Device& device, const Scene::Scene& scene);

    NoorRHI::Ptr<Shaders::MeshRecord> getRecords() const { return records.getPtr(); }
    std::uint32_t getCount() const { return static_cast<std::uint32_t>(dense.size()); }
    MeshGpu& getMesh(const std::uint32_t denseIndex) { return *dense[denseIndex]; }
    const MeshGpu& getMesh(const std::uint32_t denseIndex) const { return *dense[denseIndex]; }
    std::size_t getByteSize() const { return byteSize; }
    //! Whether the last records showed the positions of the frame before, which the next update takes away.
    bool isSettling() const { return settling; }

private:
    [[nodiscard]] static std::expected<void, Core::Error> upload(NoorRHI::Device& device, const Scene::Mesh& mesh, MeshGpu& gpu);
    [[nodiscard]] static std::expected<void, Core::Error> uploadMotion(NoorRHI::Device& device, const Scene::Mesh& mesh, MeshGpu& gpu);
    [[nodiscard]] static std::expected<void, Core::Error> uploadVertices(NoorRHI::Device& device, const Scene::Mesh& mesh, MeshGpu& gpu);
    //! Keeps the positions on the GPU as those of the frame before, for a mesh whose next upload moves the same vertices.
    static void keepPrevious(MeshGpu& gpu);
    [[nodiscard]] static std::expected<void, Core::Error> uploadMaterials(NoorRHI::Device& device, const Scene::Scene& scene, const Scene::Mesh& mesh,
                                                                          std::span<const std::uint32_t> materialFlags, bool alphaTestedOverride, MeshGpu& gpu);

    std::unordered_map<std::uint64_t, std::unique_ptr<MeshGpu>> meshes;
    std::vector<MeshGpu*> dense;
    NoorRHI::Buffer<Shaders::MeshRecord> records;
    //! meshMoreUvSets streams for each mesh that has a UV set after the shaded ones.
    NoorRHI::Buffer<NoorRHI::Ptr<Core::float2>> moreUvs;
    std::size_t byteSize = 0;
    bool settling = false;
};

}
