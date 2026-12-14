#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "NoorRHI/Resources/Buffer.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Gpu/AccelerationStructures.h"
#include "NoorRay/Gpu/EnergyTables.h"
#include "NoorRay/Gpu/EnvironmentBuffers.h"
#include "NoorRay/Gpu/GaussianAccelerationStructure.h"
#include "NoorRay/Gpu/GaussianBuffers.h"
#include "NoorRay/Gpu/GraphBakes.h"
#include "NoorRay/Gpu/LightBuffers.h"
#include "NoorRay/Gpu/MaterialTable.h"
#include "NoorRay/Gpu/MeshBuffers.h"
#include "NoorRay/Gpu/MeshDisplacement.h"
#include "NoorRay/Gpu/TextureTable.h"
#include "NoorRay/Gpu/VolumeBuffers.h"
#include "NoorRay/Scene/Scene.h"
#include "NoorRay/Spectral/SpectralTables.h"

namespace NoorRay::Gpu {

//! Scene content that selects shader variants.
struct SceneContent {
    //! Gaussians that the path tracer can trace: never in a build without Gaussian ray tracing.
    bool hasGaussians = false;
    bool hasVolumes = false;
    bool hasDispersion = false;
    bool hasAlphaTest = false;
    bool hasSubsurface = false;
    bool hasEmissiveMeshes = false;
    //! An instance with motion keys or a mesh with deformation keys, which only the timed traversal finds.
    bool hasGeometryMotion = false;
    bool operator==(const SceneContent&) const = default;
};

//! The kernels that an update needs: the graph codes, the volume graph and the content that selects the variants.
struct NextKernels {
    std::vector<std::shared_ptr<const Materials::GraphCode>> graphCodes;
    std::vector<std::shared_ptr<const Materials::GraphCode>> alphaGraphCodes;
    std::shared_ptr<const Materials::GraphCode> volumeCode;
    SceneContent content;
};

struct RasterDraw {
    std::uint32_t instance = 0;
    std::uint32_t firstTriangle = 0;
    std::uint32_t vertexCount = 0;
};

struct GpuSceneStats {
    std::uint32_t meshes = 0;
    std::uint32_t instances = 0;
    std::uint32_t materials = 0;
    std::uint32_t lights = 0;
    std::uint64_t gaussians = 0;
    std::size_t meshBytes = 0;
    std::size_t textureBytes = 0;
};

//! All GPU data of one scene. update applies the scene's changes with the cheapest upload; the acceleration structures wait for buildAccelerationStructures.
class GpuScene {
public:
    //! The kept images give the textures the images that a closed session left for the same bytes.
    [[nodiscard]] std::expected<void, Core::Error> open(NoorRHI::Device& device, const std::shared_ptr<KeptImages>& keptImages = nullptr);
    [[nodiscard]] std::expected<void, Core::Error> update(Scene::Scene& scene);
    //! The kernels that the next update needs for the changes of the scene, without an upload; none when it keeps the kernels of the last update.
    [[nodiscard]] std::expected<std::optional<NextKernels>, Core::Error> predictKernels(const Scene::Scene& scene);
    //! Keeps the state of the last update for one more frame instead of an update; the scene keeps its changes for a later one.
    void hold(bool cameraMoved) { lastChange = cameraMoved ? Scene::Change::Camera : Scene::Change::None; }
    //! tracesGaussians false builds no Gaussian TLAS and releases the one there is.
    [[nodiscard]] std::expected<void, Core::Error> buildAccelerationStructures(const Scene::Scene& scene, bool tracesGaussians);
    //! The medium kernels run the density graphs at each point instead of their sparse grids; takes effect at the next update.
    void setExactVolumeDensity(bool exact);
    //! The shutter times in [0, 1] at evenly spaced quantiles of the shutter curve for motion blur; empty opens the shutter evenly. The next update uploads it.
    void setShutter(std::vector<float> quantiles);
    //! Whether an instance, a light, a mesh or the active camera has motion keys, so that each ray takes a time of the shutter.
    bool moves() const { return hostRecord.motion.z != 0; }
    //! False picks the lights by their power alone instead of by the light tree; a change uploads the record at once.
    [[nodiscard]] std::expected<void, Core::Error> setLightTree(bool enabled);

    NoorRHI::Ptr<Shaders::SceneData> getRecord() const { return record.getPtr(); }
    const Shaders::SceneData& getHostRecord() const { return hostRecord; }
    //! The changes that the last update applied, so that the renderer can restart accumulation or validate reservoirs.
    Scene::Change getLastChange() const { return lastChange; }
    //! True while the environment maps or a volume grid still bake on the device.
    bool isBaking() const { return volumes.isBaking() || lights.awaitsEmission(); }
    //! No update is due without a scene change: no bake waits and no move asks for the update after it.
    bool isSettled() const { return !settling && !isBaking(); }
    std::uint64_t getLightLayout() const { return lights.getLayout(); }
    std::uint64_t getLightTrees() const { return lights.getTrees(); }
    //! Each graph with varying emission and the number of its triangle lights, which its material kernel bakes each frame.
    std::span<const std::pair<std::uint32_t, std::uint32_t>> getEmitterPrograms() const { return lights.getEmitterPrograms(); }
    const SceneContent& getContent() const { return content; }
    GpuSceneStats getStats() const;
    Core::Bounds getBounds() const { return bounds; }

    const MaterialTable& getMaterials() const { return materials; }
    const VolumeBuffers& getVolumes() const { return volumes; }
    const MeshBuffers& getMeshes() const { return meshes; }
    std::span<const RasterDraw> getRasterDraws() const { return rasterDraws; }
    NoorRHI::Ptr<NoorRHI::uint2> getRasterDrawRecords() const { return rasterDrawRecords.getPtr(); }
    const TextureTable& getTextures() const { return textures; }
    std::uint32_t getGaussianCount() const { return static_cast<std::uint32_t>(gaussians.getGaussianCount()); }
    NoorRHI::Device& getDevice() const { return *device; }

private:
    [[nodiscard]] std::expected<void, Core::Error> uploadInstances(const Scene::Scene& scene);
    //! Culls the back faces of the instances whose materials show only the front, and lets them skip the alpha test.
    void updateInstanceFlags(const Scene::Scene& scene);
    [[nodiscard]] std::expected<void, Core::Error> uploadRasterDraws(const Scene::Scene& scene);
    [[nodiscard]] std::expected<void, Core::Error> uploadRecord();
    //! The motion keys of the instances, the lights and the active camera, and the light motion records.
    [[nodiscard]] std::expected<void, Core::Error> uploadMotion(const Scene::Scene& scene);
    void fillFlags();

    NoorRHI::Device* device = nullptr;
    TextureTable textures;
    MaterialTable materials;
    MeshBuffers meshes;
    MeshDisplacement displacement;
    GraphBakes bakes;
    LightBuffers lights;
    EnvironmentBuffers environment;
    GaussianBuffers gaussians;
    VolumeBuffers volumes;
    bool volumeModeChanged = false;
    bool lightTree = true;
    AccelerationStructures accelerationStructures;
    GaussianAccelerationStructure gaussianAccelerationStructure;
    Spectral::SpectralTables spectral;
    EnergyTables energy;
    NoorRHI::Buffer<Shaders::InstanceData> instances;
    std::vector<Shaders::InstanceData> instanceValues;
    NoorRHI::Buffer<NoorRHI::MotionKey> motionKeys;
    NoorRHI::Buffer<Shaders::LightMotion> lightMotion;
    NoorRHI::Buffer<float> shutter;
    std::vector<float> shutterValues;
    bool shutterChanged = false;
    //! The first key and the key count of each instance in dense order.
    std::vector<NoorRHI::uint2> instanceMotion;
    NoorRHI::Buffer<Core::float4> instanceAttributes;
    std::vector<RasterDraw> rasterDraws;
    NoorRHI::Buffer<NoorRHI::uint2> rasterDrawRecords;
    NoorRHI::Buffer<Shaders::SceneData> record;
    Shaders::SceneData hostRecord{};
    SceneContent content;
    Core::Bounds bounds;
    Scene::Change lastChange = Scene::Change::None;
    bool settling = false;
    bool first = true;
};

}
