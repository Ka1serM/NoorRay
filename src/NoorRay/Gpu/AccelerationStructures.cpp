#include "NoorRay/Gpu/AccelerationStructures.h"

#include <algorithm>
#include <cstdio> // TEMPAS
#include <cstring>
#include <span>
#include <utility>

#include "NoorRHI/Device/Device.h"
#include "NoorRay/Gpu/MeshBuffers.h"
#include "NoorRay/Shaders/Common/GpuRecords.h"

namespace NoorRay::Gpu {

std::uint8_t AccelerationStructures::getMask(const Scene::InstanceFlags flags) {
    if (Scene::hasFlag(flags, Scene::InstanceFlags::Hidden))
        return 0;
    std::uint32_t mask = 0;
    const auto show = [&](const Scene::InstanceFlags hidden, const std::uint32_t bit) { mask |= Scene::hasFlag(flags, hidden) ? 0u : bit; };
    show(Scene::InstanceFlags::NoShadow, Shaders::instanceMaskShadow);
    show(Scene::InstanceFlags::NoCameraRays, Shaders::instanceMaskCamera);
    show(Scene::InstanceFlags::NoDiffuseRays, Shaders::instanceMaskDiffuse);
    show(Scene::InstanceFlags::NoGlossyRays, Shaders::instanceMaskGlossy);
    show(Scene::InstanceFlags::NoTransmissionRays, Shaders::instanceMaskTransmission);
    show(Scene::InstanceFlags::NoVolumeScatterRays, Shaders::instanceMaskVolumeScatter);
    return static_cast<std::uint8_t>(mask);
}

void AccelerationStructures::setInstanceFlags(std::vector<std::uint8_t> flags) {
    if (flags == instanceFlags)
        return;
    instanceFlags = std::move(flags);
    instanceSetChanged = true;
}

void AccelerationStructures::setMotion(std::vector<NoorRHI::MotionKey> keys, std::vector<NoorRHI::uint2> ranges) {
    const bool sameKeys = keys.size() == motionKeys.size() && std::memcmp(keys.data(), motionKeys.data(), keys.size() * sizeof(NoorRHI::MotionKey)) == 0;
    const bool sameRanges =
        ranges.size() == motionRanges.size() && std::memcmp(ranges.data(), motionRanges.data(), ranges.size() * sizeof(NoorRHI::uint2)) == 0;
    if (sameKeys && (sameRanges || keys.empty()))
        return;
    motionKeys = std::move(keys);
    motionRanges = std::move(ranges);
    instanceSetChanged = true;
}

std::expected<void, Core::Error> AccelerationStructures::build(NoorRHI::Device& device, const Scene::Scene& scene, MeshBuffers& meshes) {
    bool blasRebuilt = false;
    bool blasRefit = false;
    for (std::uint32_t index = 0; index < meshes.getCount(); ++index) {
        MeshGpu& mesh = meshes.getMesh(index);
        const Scene::Mesh& source = scene.getMeshes().getValues()[index];
        if (source.getTriangleCount() == 0) {
            blasRebuilt = blasRebuilt || mesh.blas;
            mesh.blas = {};
            continue;
        }
        if (mesh.blasRefit && !mesh.blasStale && mesh.blas && !mesh.deforms) {
            mesh.deforms = true;
            mesh.blasStale = true;
        }
        if (mesh.blasStale || !mesh.blas) {
            NoorRHI::TriangleGeometry geometry{mesh.positions.getPtr(), mesh.indices.getPtr(), source.getTriangleCount(), 3 * sizeof(float), mesh.opaque};
            //! A deforming mesh traces its keys, which a timed query interpolates at the time of the ray.
            if (mesh.motionKeys >= 2) {
                geometry.positions = mesh.motionPositions.getPtr();
                geometry.keyCount = mesh.motionKeys;
                geometry.keyStride = source.getVertexCount() * 3 * sizeof(float);
            }
            const NoorRHI::BuildMode mode = mesh.deforms ? NoorRHI::BuildMode::Dynamic : NoorRHI::BuildMode::Static;
            if (auto result = mesh.blas.build(device, std::span(&geometry, 1), mode); !result)
                return Core::fail(Core::ErrorCode::Gpu, "BLAS of mesh '" + source.name + "': " + result.error().message);
            blasRebuilt = true;
        } else if (mesh.blasRefit) {
            if (auto result = mesh.blas.update(); !result)
                return Core::fail(std::move(result.error()));
            blasRefit = true;
        }
        mesh.blasStale = false;
        mesh.blasRefit = false;
    }
    if (built && !instancesMoved && !instanceSetChanged && !blasRebuilt && !blasRefit)
        return {};
    //! A refit keeps the address of the BLAS, so the TLAS over it updates; a new BLAS needs a TLAS build, and so do instances with motion keys.
    const bool sameSet = built && !instanceSetChanged && !blasRebuilt && motionKeys.empty();
    instances.clear();
    const std::span<const Scene::Instance> sceneInstances = scene.getInstances().getValues();
    for (std::uint32_t index = 0; index < sceneInstances.size(); ++index) {
        const Scene::Instance& instance = sceneInstances[index];
        const std::uint32_t mesh = scene.getMeshes().denseIndex(instance.mesh);
        if (mesh >= meshes.getCount() || !meshes.getMesh(mesh).blas)
            continue;
        const NoorRHI::uint2 range = index < motionRanges.size() ? motionRanges[index] : NoorRHI::uint2{};
        const std::span<const NoorRHI::MotionKey> keys =
            range.y >= 2 && range.x + range.y <= motionKeys.size() ? std::span(motionKeys).subspan(range.x, range.y) : std::span<const NoorRHI::MotionKey>{};
        instances.push_back({&meshes.getMesh(mesh).blas, instance.transform.toMatrix(), index, 0, getMask(instance.flags),
                             index < instanceFlags.size() ? instanceFlags[index] : static_cast<std::uint8_t>(NoorRHI::instanceNoCull), keys});
    }
    {
        std::size_t km = 0, kt = 0, dm = 0, mi = 0, mt = 0;
        for (std::uint32_t i = 0; i < meshes.getCount(); ++i) {
            const auto& g = meshes.getMesh(i);
            const auto& src = scene.getMeshes().getValues()[i];
            if (g.motionKeys >= 2) {
                ++km;
                kt += src.getTriangleCount();
            }
            if (g.deforms)
                ++dm;
        }
        for (const auto& in : instances)
            if (!in.motion.empty()) {
                ++mi;
                mt += scene.getMeshes().getValues()[scene.getMeshes().denseIndex(sceneInstances[in.customIndex].mesh)].getTriangleCount();
            }
        for (std::uint32_t i = 0; i < meshes.getCount(); ++i)
            if (meshes.getMesh(i).motionKeys >= 2)
                std::fprintf(stderr, "TEMPAS keyed %s %u\n", scene.getMeshes().getValues()[i].name.c_str(),
                             scene.getMeshes().getValues()[i].getTriangleCount());
        std::fprintf(stderr, "TEMPAS keyedMeshes %zu tris %zu dynamic %zu movingInstances %zu tris %zu of %zu\n", km, kt, dm, mi, mt, instances.size());
    } // TEMPAS
    if (instances.empty()) {
        tlas = {};
        built = true;
        instancesMoved = false;
        instanceSetChanged = false;
        return {};
    }
    std::expected<void, NoorRHI::Error> result = sameSet && tlas ? tlas.update(instances) : tlas.build(device, instances);
    if (!result)
        return Core::fail(Core::ErrorCode::Gpu, "TLAS: " + result.error().message);
    built = true;
    instancesMoved = false;
    instanceSetChanged = false;
    return {};
}

}
