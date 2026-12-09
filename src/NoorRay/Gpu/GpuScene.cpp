#include "NoorRay/Gpu/GpuScene.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <utility>
#include <vector>

#include "NoorRay/Gpu/BufferUpload.h"

namespace NoorRay::Gpu {

namespace {

using Scene::Change;

constexpr Change allChanges = Scene::lightingChanges | Change::Camera;

void writeRows(NoorRHI::float4 (&rows)[3], const Core::Transform& transform) {
    for (int row = 0; row < 3; ++row)
        rows[row] = {transform.rows[row][0], transform.rows[row][1], transform.rows[row][2], transform.rows[row][3]};
}

}

std::expected<void, Core::Error> GpuScene::open(NoorRHI::Device& openedDevice, std::shared_ptr<KeptImages> keptImages) {
    device = &openedDevice;
    if (auto result = textures.open(openedDevice, std::move(keptImages)); !result)
        return result;
    if (auto result = spectral.open(openedDevice); !result)
        return result;
    if (auto result = energy.open(openedDevice); !result)
        return result;
    if (auto result = Core::check(record.open(openedDevice, 1)); !result)
        return result;
    first = true;
    return {};
}

std::expected<void, Core::Error> GpuScene::uploadInstances(const Scene::Scene& scene) {
    const std::span<const Scene::Instance> sceneInstances = scene.getInstances().getValues();
    const std::span<const std::uint32_t> instanceLights = lights.getInstanceLights();
    std::vector<Shaders::InstanceData> values(sceneInstances.size());
    std::size_t attributeCount = 0;
    for (const Scene::Instance& instance : sceneInstances)
        attributeCount = std::max(attributeCount, instance.attributes.size());
    std::vector<Core::float4> attributes(sceneInstances.size() * attributeCount);
    for (std::size_t i = 0; i < sceneInstances.size(); ++i) {
        const Scene::Instance& instance = sceneInstances[i];
        Shaders::InstanceData& data = values[i];
        writeRows(data.objectToWorld, instance.transform);
        writeRows(data.worldToObject, instance.transform.inverse());
        writeRows(data.previousObjectToWorld, instance.previousTransform);
        std::uint32_t flags = Scene::hasFlag(instance.flags, Scene::InstanceFlags::DoubleSided) ? Shaders::instanceFlagDoubleSided : 0u;
        const std::uint32_t light = i < instanceLights.size() ? instanceLights[i] : Shaders::invalidIndex;
        if (light != Shaders::invalidIndex)
            flags |= Shaders::instanceFlagEmissive;
        if (Scene::hasFlag(instance.flags, Scene::InstanceFlags::Holdout))
            flags |= Shaders::instanceFlagHoldout;
        flags |= std::min(instance.lightSet, Shaders::lightSetCount - 1) << Shaders::lightSetShift;
        data.meta = {scene.getMeshes().denseIndex(instance.mesh), flags, scene.getMaterials().denseIndex(instance.material), light};
        data.info = {Core::packHalf2(instance.color.x, instance.color.y), Core::packHalf2(instance.color.z, instance.color.w),
                     std::min(instance.passIndex, 0xffffu) | static_cast<std::uint32_t>(std::lround(instance.random * 65535.0f)) << 16,
                     static_cast<std::uint32_t>(i * attributeCount)};
        std::ranges::copy(instance.attributes, attributes.begin() + std::ptrdiff_t(i * attributeCount));
    }
    if (auto uploaded = uploadValues<Shaders::InstanceData>(*device, instances, values); !uploaded)
        return uploaded;
    instanceValues = std::move(values);
    //! The device now has the synced transforms, so the next motion time moves every instance with keys again.
    motionTransforms.clear();
    if (attributes.empty())
        instanceAttributes = {};
    else if (auto uploaded = uploadValues<Core::float4>(*device, instanceAttributes, attributes); !uploaded)
        return uploaded;
    return uploadRasterDraws(scene);
}

std::expected<void, Core::Error> GpuScene::setMotionTime(const Scene::Scene& scene, const float time) {
    const std::span<const Scene::Instance> sceneInstances = scene.getInstances().getValues();
    const bool moves = std::ranges::any_of(sceneInstances, [](const Scene::Instance& instance) { return !instance.motion.empty(); });
    if ((moves || !motionTransforms.empty()) && instanceValues.size() == sceneInstances.size()) {
        std::vector<Core::Transform> transforms(sceneInstances.size());
        std::vector<std::uint8_t> moved(sceneInstances.size(), 0);
        std::size_t first = sceneInstances.size();
        std::size_t last = 0;
        for (std::size_t index = 0; index < sceneInstances.size(); ++index) {
            const Scene::Instance& instance = sceneInstances[index];
            transforms[index] = instance.motion.empty() ? instance.transform : Core::interpolateMotion(instance.motion, time);
            const Core::Transform& previous = index < motionTransforms.size() ? motionTransforms[index] : instance.transform;
            if (transforms[index] == previous)
                continue;
            Shaders::InstanceData& data = instanceValues[index];
            writeRows(data.objectToWorld, transforms[index]);
            writeRows(data.worldToObject, transforms[index].inverse());
            writeRows(data.previousObjectToWorld, previous);
            moved[index] = 1;
            first = std::min(first, index);
            last = index;
        }
        if (first <= last) {
            const std::span<const Shaders::InstanceData> range(instanceValues.data() + first, last + 1 - first);
            if (auto uploaded = Core::check(instances.upload(range, first)); !uploaded)
                return uploaded;
            if (auto result = lights.moveEmitters(scene, transforms, moved); !result)
                return result;
        }
        accelerationStructures.setMotionTransforms(moves ? transforms : std::vector<Core::Transform>{});
        motionTransforms = moves ? std::move(transforms) : std::vector<Core::Transform>{};
    }
    const bool lightsMove = std::ranges::any_of(scene.getLights().getValues(), [](const Scene::Light& light) { return !light.motion.empty(); });
    if (lightsMove || lightsMoved)
        if (auto result = lights.moveLights(*device, scene, bakes.getLights(), lightsMove ? time : -1.0f); !result)
            return result;
    lightsMoved = lightsMove;
    return {};
}

std::expected<void, Core::Error> GpuScene::uploadRasterDraws(const Scene::Scene& scene) {
    const std::span<const Scene::Instance> sceneInstances = scene.getInstances().getValues();
    const std::span<const Scene::Mesh> sceneMeshes = scene.getMeshes().getValues();
    rasterDraws.clear();
    std::vector<NoorRHI::uint2> records;
    std::uint32_t firstTriangle = 0;
    for (std::uint32_t index = 0; index < sceneInstances.size(); ++index) {
        const Scene::Instance& instance = sceneInstances[index];
        if (Scene::hasFlag(instance.flags, Scene::InstanceFlags::Hidden) || Scene::hasFlag(instance.flags, Scene::InstanceFlags::NoCameraRays))
            continue;
        const std::uint32_t mesh = scene.getMeshes().denseIndex(instance.mesh);
        const std::uint32_t triangles = mesh < sceneMeshes.size() ? sceneMeshes[mesh].getTriangleCount() : 0;
        if (triangles == 0)
            continue;
        rasterDraws.push_back({index, firstTriangle, triangles * 3});
        records.push_back({firstTriangle, index});
        firstTriangle += triangles;
    }
    return uploadValues<NoorRHI::uint2>(*device, rasterDrawRecords, records);
}

std::expected<void, Core::Error> GpuScene::uploadRecord() {
    return Core::check(record.upload(std::span(&hostRecord, 1)));
}

void GpuScene::setExactVolumeDensity(const bool exact) {
    if (exact == volumes.hasExactDensity())
        return;
    volumes.setExactDensity(exact);
    volumeModeChanged = true;
}

std::expected<void, Core::Error> GpuScene::setLightTree(const bool enabled) {
    if (lightTree == enabled)
        return {};
    lightTree = enabled;
    fillFlags();
    return uploadRecord();
}

void GpuScene::fillFlags() {
    const std::uint32_t flags = (lightTree ? 0u : Shaders::sceneFlagByPower) | (lights.areVisibleToCamera() ? Shaders::sceneFlagCameraLights : 0u)
                                | environment.getHidden() << Shaders::sceneHiddenShift;
    hostRecord.environmentParams.z = std::bit_cast<float>(flags);
}

std::expected<void, Core::Error> GpuScene::update(Scene::Scene& scene) {
    if (!device)
        return Core::fail(Core::ErrorCode::InvalidState, "the GPU scene is not open");
    const Scene::SceneChange change = scene.takeChange();
    Change changes = first ? allChanges : change.getChanges();
    std::expected<bool, Core::Error> averaged = bakes.collectAverages();
    if (!averaged)
        return std::unexpected(std::move(averaged.error()));
    //! A light mean that the device sent back late changes only the light sampling weights.
    if (*averaged)
        changes |= Change::Lights;
    if (std::exchange(volumeModeChanged, false))
        changes |= Change::Volumes;
    //! A bake that the device has not sent back yet is polled again each frame.
    if (environment.isBaking())
        changes |= Change::Environment;
    if (volumes.isBaking())
        changes |= Change::Volumes;
    lastChange = changes;
    //! A scene that waits for its baked emission updates once more without changes, so that the emission weighs the light trees.
    if (changes == Change::None && !lights.awaitsEmission())
        return {};
    const auto has = [&](const Change mask) { return (changes & mask) != Change::None; };
    if (has(Change::Textures))
        if (auto result = textures.update(*device, scene); !result)
            return result;
    if (has(Change::MaterialSet | Change::MaterialValues | Change::Textures))
        if (auto result = materials.update(*device, scene, textures); !result)
            return result;
    std::vector<std::uint32_t> materialFlags;
    for (const MaterialInfo& info : materials.getInfos())
        materialFlags.push_back(info.flags);
    Scene::SceneChange meshChange = change;
    if (first)
        meshChange.mark(Change::MeshTopology);
    if (auto result = meshes.update(*device, scene, meshChange, materialFlags); !result)
        return result;
    std::expected<bool, Core::Error> displaced = displacement.update(*device, scene, change, first, textures, meshes);
    if (!displaced)
        return std::unexpected(std::move(displaced.error()));
    if (first || has(Change::MeshTopology | Change::MeshPositions | Change::MeshReplaced | Change::MaterialSet | Change::InstanceSet) || *displaced)
        if (auto result = meshes.uploadRecords(*device, scene); !result)
            return result;
    if (has(Change::InstanceSet | Change::InstanceTransforms | Change::MaterialSet | Change::MaterialValues | Change::Textures | Change::MeshTopology
            | Change::MeshReplaced))
        updateInstanceFlags(scene);
    //! A displaced mesh moves on the device alone, for the renderer and the acceleration structures as for a position upload.
    if (*displaced)
        changes |= Change::MeshPositions;
    lastChange = changes;
    if (has(Scene::geometryChanges))
        bounds = scene.computeBounds();
    const float sceneRadius = bounds.isEmpty() ? 1.0f : std::max(0.5f * Core::length(bounds.extent()), 1e-3f);
    //! A moved instance changes the lights only when it has emissive triangles.
    const Scene::SceneChange::Range& moved = change.getInstanceRange();
    const std::span<const std::uint32_t> instanceLights = lights.getInstanceLights();
    const bool emittersMoved = has(Change::InstanceTransforms) && moved.begin < moved.end
                               && std::any_of(
                                   instanceLights.begin() + std::min<std::size_t>(moved.begin, instanceLights.size()),
                                   instanceLights.begin() + std::min<std::size_t>(moved.end, instanceLights.size()),
                                   [](const std::uint32_t light) { return light != Shaders::invalidIndex; });
    const bool lightsChanged = emittersMoved
                               || has(Change::Lights | Change::InstanceSet | Change::MeshPositions | Change::MeshTopology | Change::MeshReplaced
                                      | Change::MaterialSet | Change::MaterialValues | Change::Textures | Change::Volumes);
    if (has(Change::Lights | Change::Textures))
        if (auto result = bakes.updateLights(*device, scene, textures); !result)
            return result;
    //! The light tree of a large scene takes seconds to build, so it waits for the new means and does not build again a frame later.
    if (!NOORRAY_WEBGPU && lightsChanged && has(Change::Lights | Change::Textures)) {
        if (auto waited = bakes.waitAverages(*device); !waited)
            return waited;
        if (auto averaged = bakes.collectAverages(); !averaged)
            return std::unexpected(std::move(averaged.error()));
    }
    //! The frame after the trees were built baked the emitters, so their emission now weighs the trees.
    if (!lightsChanged && lights.awaitsEmission())
        if (auto result = lights.weighBakedEmission(*device); !result)
            return result;
    if (lightsChanged)
        if (auto result = lights.update(*device, scene, materials.getInfos(), bakes.getLights()); !result)
            return result;
    if (lightsChanged || has(Change::InstanceTransforms | Change::InstanceSet | Change::MeshTopology | Change::MeshReplaced))
        if (auto result = uploadInstances(scene); !result)
            return result;
    if (has(Change::GaussianSet | Change::GaussianValues))
        if (auto result = gaussians.update(*device, scene); !result)
            return result;
    if (has(Change::Volumes))
        if (auto result = volumes.update(*device, scene, bakes, textures); !result)
            return result;
    if (has(Change::Environment | Change::Textures))
        if (auto result = environment.update(*device, scene, textures, bakes); !result)
            return result;
    if (has(Change::InstanceTransforms))
        accelerationStructures.markInstancesMoved();
    if (has(Change::InstanceSet | Change::MeshTopology | Change::MeshPositions | Change::MeshReplaced | Change::MaterialSet))
        accelerationStructures.markInstanceSetChanged();
    if (has(Change::GaussianSet | Change::GaussianValues))
        gaussianAccelerationStructure.markChanged();

    content.hasGaussians = GaussianAccelerationStructure::isAvailable() && gaussians.getGaussianCount() > 0;
    content.hasVolumes = volumes.getCount() > 0;
    //! A build without spectral shading renders dispersion with the RGB primaries.
    content.hasDispersion = NOORRAY_SPECTRAL && (materials.getFlags() & Shaders::materialFlagDispersive) != 0;
    content.hasAlphaTest = (materials.getFlags() & Shaders::materialFlagAlphaTest) != 0;
    content.hasSubsurface = (materials.getFlags() & Shaders::materialFlagSubsurface) != 0;
    content.hasEmissiveMeshes = std::ranges::any_of(lights.getInstanceLights(), [](const std::uint32_t light) { return light != Shaders::invalidIndex; });

    hostRecord.meshes = meshes.getRecords();
    hostRecord.instances = instances.getPtr();
    hostRecord.instanceAttributes = instanceAttributes.getPtr();
    hostRecord.materials = materials.getRecords();
    hostRecord.graphParameters = materials.getGraphParameters();
    hostRecord.lights = lights.getRecords();
    hostRecord.lightSpheres = lights.getSpheres();
    hostRecord.lightSphereCount = {lights.getSphereCount(), 0};
    hostRecord.lightNodes = lights.getNodes();
    hostRecord.lightSets = lights.getTreeSets();
    hostRecord.lightTrails = lights.getTrails();
    hostRecord.emitterLights = lights.getEmitterLights();
    hostRecord.emitterRanges = lights.getEmitterRanges();
    hostRecord.gaussianClouds = gaussians.getRecords();
    hostRecord.volumes = volumes.getRecords();
    hostRecord.spectral = spectral.getEntries();
    hostRecord.conductors = spectral.getConductors();
    hostRecord.energyTables = energy.getValues();
    hostRecord.tlas = accelerationStructures.isStale() ? NoorRHI::AccelerationStructureHandle{} : accelerationStructures.getTlas();
    hostRecord.gaussianTlas = gaussianAccelerationStructure.isStale() ? NoorRHI::AccelerationStructureHandle{} : gaussianAccelerationStructure.getTlas();
    hostRecord.counts = {static_cast<std::uint32_t>(scene.getInstances().size()), lights.getCount(), gaussians.getCount(), volumes.getCount()};
    environment.fill(hostRecord);
    //! The light tree weighs the environment by the irradiance of its average radiance on a surface.
    hostRecord.environmentParams.y = scene.getEnvironment().sampled ? environment.getAverageLuminance() : 0.0f;
    hostRecord.environmentParams.w = sceneRadius;
    fillFlags();
    const Core::float3 center = bounds.isEmpty() ? Core::float3{} : bounds.center();
    hostRecord.sceneCenter = {center.x, center.y, center.z, hostRecord.sceneCenter.w};
    first = false;
    return uploadRecord();
}

void GpuScene::updateInstanceFlags(const Scene::Scene& scene) {
    //! The importers of game levels hide the backs of faces with a transparency that reads the side, which back face culling does without an alpha test.
    const auto culled = static_cast<std::uint8_t>(NoorRHI::instanceForceOpaque);
    std::map<std::pair<std::uint32_t, std::vector<float>>, bool> known;
    const auto frontOnly = [&](const Scene::MaterialHandle handle, const Scene::Instance& instance) {
        const Scene::Material* material = scene.find(handle);
        if (!material || !material->graph)
            return false;
        std::pair<std::uint32_t, std::vector<float>> key{scene.getMaterials().denseIndex(handle), {}};
        for (const Core::float4& attribute : instance.attributes)
            key.second.insert(key.second.end(), {attribute.x, attribute.y, attribute.z, attribute.w});
        if (const auto found = known.find(key); found != known.end())
            return found->second;
        const bool result = showsFrontOnly(scene, textures, *material, instance.attributes);
        known.emplace(std::move(key), result);
        return result;
    };
    const std::span<const Scene::Instance> instances = scene.getInstances().getValues();
    std::vector<std::uint8_t> flags(instances.size(), static_cast<std::uint8_t>(NoorRHI::instanceNoCull));
    for (std::size_t index = 0; index < instances.size(); ++index) {
        const Scene::Instance& instance = instances[index];
        const Scene::Mesh* mesh = scene.find(instance.mesh);
        //! A mirroring transform turns the winding, and the device decides the side from the winding.
        if (!mesh || instance.transform.determinant() <= 0.0f)
            continue;
        bool cull = false;
        if (scene.find(instance.material)) {
            cull = frontOnly(instance.material, instance);
        } else {
            std::size_t covered = 0;
            cull = !mesh->subsets.empty();
            for (const Scene::MeshSubset& subset : mesh->subsets) {
                covered += subset.indexCount / 3;
                cull = cull && frontOnly(subset.material, instance);
            }
            cull = cull && covered >= mesh->getTriangleCount();
        }
        if (cull)
            flags[index] = culled;
    }
    accelerationStructures.setInstanceFlags(std::move(flags));
}

std::expected<void, Core::Error> GpuScene::buildAccelerationStructures(const Scene::Scene& scene, const bool tracesGaussians) {
    const bool tracedGaussians = tracesGaussians && content.hasGaussians;
    if (!accelerationStructures.isStale() && !gaussianAccelerationStructure.needsBuild(tracedGaussians))
        return {};
    if (auto result = accelerationStructures.build(*device, scene, meshes); !result)
        return result;
    if (auto result = gaussianAccelerationStructure.build(*device, scene, tracedGaussians); !result)
        return result;
    hostRecord.tlas = accelerationStructures.getTlas();
    hostRecord.gaussianTlas = gaussianAccelerationStructure.getTlas();
    return uploadRecord();
}

GpuSceneStats GpuScene::getStats() const {
    GpuSceneStats stats;
    stats.meshes = meshes.getCount();
    stats.instances = hostRecord.counts.x;
    stats.materials = materials.getCount();
    stats.lights = lights.getCount();
    stats.gaussians = gaussians.getGaussianCount();
    stats.meshBytes = meshes.getByteSize();
    stats.textureBytes = textures.getByteSize();
    return stats;
}

}
