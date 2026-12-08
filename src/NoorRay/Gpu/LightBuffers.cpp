#include "NoorRay/Gpu/LightBuffers.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <span>
#include <utility>

#include "NoorRay/Gpu/BufferUpload.h"

namespace NoorRay::Gpu {

namespace {

//! The sphere that holds the shape intersectLights tests for a light, so a ray that misses it skips the light record.
Core::float4 getSphere(const Shaders::LightRecord& record) {
    const Core::float3 centre{record.position.x, record.position.y, record.position.z};
    const Core::float3 tangent{record.tangent.x, record.tangent.y, record.tangent.z};
    const Core::float3 bitangent{record.bitangent.x, record.bitangent.y, record.bitangent.z};
    const auto sphere = [&](const float radius) { return Core::float4{centre.x, centre.y, centre.z, radius}; };
    switch (record.meta.x) {
    case Shaders::lightTypePoint:
    case Shaders::lightTypeSpot:
    case Shaders::lightTypeSphere:
        return sphere(record.position.w > 0.0f ? record.position.w : -1.0f);
    case Shaders::lightTypeRect:
        return sphere(std::sqrt(Core::dot(tangent, tangent) + Core::dot(bitangent, bitangent)));
    case Shaders::lightTypeDisk:
        return sphere(std::max(Core::length(tangent), Core::length(bitangent)));
    default:
        return sphere(-1.0f);
    }
}

struct SphereItem {
    Core::float4 sphere;
    std::uint32_t light = 0;
};

//! Appends the subtree of items in depth-first order, split at the median centre along the longest axis of their bounds.
void buildSpheres(const std::span<SphereItem> items, std::vector<Shaders::LightSphereNode>& nodes) {
    if (items.empty())
        return;
    const auto at = [](const Core::float4 value, const int axis) { return axis == 0 ? value.x : axis == 1 ? value.y : value.z; };
    Core::float3 low{items[0].sphere.x, items[0].sphere.y, items[0].sphere.z};
    Core::float3 high = low;
    for (const SphereItem& item : items) {
        low = {std::min(low.x, item.sphere.x - item.sphere.w), std::min(low.y, item.sphere.y - item.sphere.w), std::min(low.z, item.sphere.z - item.sphere.w)};
        high = {std::max(high.x, item.sphere.x + item.sphere.w), std::max(high.y, item.sphere.y + item.sphere.w),
                std::max(high.z, item.sphere.z + item.sphere.w)};
    }
    const Core::float3 centre = (low + high) * 0.5f;
    float radius = 0.0f;
    for (const SphereItem& item : items)
        radius = std::max(radius, Core::length(Core::float3{item.sphere.x, item.sphere.y, item.sphere.z} - centre) + item.sphere.w);
    const std::size_t node = nodes.size();
    const bool leaf = items.size() == 1;
    nodes.push_back({leaf ? items[0].sphere : Core::float4{centre.x, centre.y, centre.z, radius}, 0, leaf ? items[0].light : Shaders::invalidIndex, {}});
    if (!leaf) {
        const Core::float3 extent = high - low;
        const int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : extent.y >= extent.z ? 1 : 2;
        const std::size_t middle = items.size() / 2;
        std::ranges::nth_element(items, items.begin() + static_cast<std::ptrdiff_t>(middle),
                                 [&](const SphereItem& a, const SphereItem& b) { return at(a.sphere, axis) < at(b.sphere, axis); });
        buildSpheres(items.first(middle), nodes);
        buildSpheres(items.subspan(middle), nodes);
    }
    nodes[node].skip = static_cast<std::uint32_t>(nodes.size());
}

Core::float4 toFloat4(const Core::float3 value, const float w) {
    return {value.x, value.y, value.z, w};
}

std::uint32_t swapFaces(const std::uint32_t faces) {
    return (faces & Shaders::lightFlagNoFront ? Shaders::lightFlagNoBack : 0u) | (faces & Shaders::lightFlagNoBack ? Shaders::lightFlagNoFront : 0u);
}

}

Shaders::LightRecord LightBuffers::makeRecord(const Scene::Light& light, const LightBake& bake, LightBounds& bounds) {
    const Core::float3 xAxis = light.transform.getColumn(0);
    const Core::float3 yAxis = light.transform.getColumn(1);
    const Core::float3 zAxis = light.transform.getColumn(2);
    const Core::float3 direction = Core::normalize(-zAxis);
    const float scaleX = Core::length(xAxis);
    const float scaleY = Core::length(yAxis);
    //! A light texture multiplies the radiance on the device; a constant light shader folds into the colour here.
    const Core::float3 color = bake.texels ? light.color : light.color * bake.average;
    const float luminance = std::max(Core::luminance(light.color * bake.average), 0.0f);
    Shaders::LightRecord record{};
    record.position = toFloat4(light.transform.getTranslation(), light.radius);
    record.direction = toFloat4(direction, -1.0f);
    record.tangent = toFloat4(Core::normalize(xAxis), 0.0f);
    record.bitangent = toFloat4(Core::normalize(yAxis), 0.0f);
    record.meta = {Shaders::lightTypePoint, bake.texels.low, bake.texels.high, bake.texels ? bake.resolution : 0};
    const std::uint32_t flags = (bake.directional ? Shaders::lightFlagLeavingTexture : 0u) | light.falloffPower << Shaders::lightFalloffShift
                                | (light.castsShadow ? 0u : Shaders::lightFlagNoShadow)
                                | std::min(light.maxBounces, Shaders::lightBouncesUnlimited) << Shaders::lightBouncesShift
                                | light.hidden << Shaders::lightHiddenShift | (light.visibleToCamera ? Shaders::lightFlagCamera : 0u);
    record.linking = {static_cast<std::uint32_t>(light.lightMask), static_cast<std::uint32_t>(light.lightMask >> 32), flags,
                      std::bit_cast<std::uint32_t>(light.falloffSmooth)};
    const float pointIntensity = light.power / (4.0f * Core::pi);
    const Core::float3 position = light.transform.getTranslation();
    bounds = {};
    bounds.sets = light.lightMask;
    bounds.bounds.grow(position);
    //! A light that emits all around has a full cone of normals and no emission beyond it.
    bounds.cosThetaO = -1.0f;
    bounds.cosThetaE = 1.0f;
    bounds.power = pointIntensity * luminance;
    bounds.mean = position;
    bounds.flux = 4.0f * Core::pi * bounds.power;
    switch (light.type) {
    case Scene::LightType::Point:
    case Scene::LightType::Sphere: {
        const float radius = light.radius * std::max({scaleX, scaleY, Core::length(zAxis)});
        record.position.w = radius;
        if (radius > 0.0f && light.type == Scene::LightType::Point) {
            //! Cycles' point light: P / (4 pi) over a disk of area pi r^2 gives the radiance of the sphere, P / (4 pi^2 r^2).
            record.radiance = toFloat4(color * pointIntensity, 0.0f);
            record.linking.z |= (light.softFalloff ? 0u : Shaders::lightFlagSphere) | (light.usesMis ? 0u : Shaders::lightFlagNoMis);
        } else if (radius > 0.0f) {
            record.meta.x = Shaders::lightTypeSphere;
            record.radiance = toFloat4(color * (light.power / (4.0f * Core::pi * Core::pi * radius * radius)), 0.0f);
        } else
            record.radiance = toFloat4(color * pointIntensity, 0.0f);
        bounds.bounds.grow(position - Core::float3{radius, radius, radius});
        bounds.bounds.grow(position + Core::float3{radius, radius, radius});
        bounds.variance = radius * radius;
        break;
    }
    case Scene::LightType::Spot: {
        const float cosOuter = std::cos(0.5f * light.spotAngle);
        record.meta.x = Shaders::lightTypeSpot;
        record.direction.w = cosOuter;
        record.tangent.w = std::max((1.0f - cosOuter) * light.spotBlend, 1e-6f);
        record.bitangent.w = 0.5f / std::tan(0.5f * std::clamp(light.spotAngle, 1e-3f, 3.14f));
        record.position.w = light.radius;
        record.radiance = toFloat4(color * pointIntensity, 0.0f);
        if (light.radius > 0.0f)
            record.linking.z |= (light.softFalloff ? 0u : Shaders::lightFlagSphere) | (light.usesMis ? 0u : Shaders::lightFlagNoMis);
        //! The disk of a spot with a radius turns to the receiver, so its cone is seen from anywhere in its bounds.
        bounds.bounds.grow(position - Core::float3{light.radius, light.radius, light.radius});
        bounds.bounds.grow(position + Core::float3{light.radius, light.radius, light.radius});
        bounds.axis = direction;
        bounds.cosThetaO = cosOuter;
        //! The mean direction of a uniform cone of emission.
        bounds.emission = direction * (0.5f * (1.0f + cosOuter));
        bounds.flux = 2.0f * Core::pi * (1.0f - cosOuter) * bounds.power;
        bounds.variance = light.radius * light.radius;
        break;
    }
    case Scene::LightType::Rect:
    case Scene::LightType::Disk: {
        const float halfWidth = 0.5f * light.width * scaleX;
        const float halfHeight = 0.5f * light.height * scaleY;
        const bool disk = light.type == Scene::LightType::Disk;
        //! Cycles' area_light_spread_attenuation, whose normalization keeps the power of the light.
        const float halfSpread = 0.5f * std::clamp(light.spread, 1e-2f, Core::pi);
        const bool spreads = halfSpread < 0.5f * Core::pi - 1e-4f;
        const float tangentSpread = spreads ? std::tan(halfSpread) : 0.0f;
        const float spreadScale = spreads ? tangentSpread / (tangentSpread - halfSpread) : 1.0f;
        record.direction.w = tangentSpread;
        const float area = disk ? Core::pi * halfWidth * halfHeight : 4.0f * halfWidth * halfHeight;
        const float power = light.normalized ? light.power : light.power * area;
        record.meta.x = disk ? Shaders::lightTypeDisk : Shaders::lightTypeRect;
        record.tangent = toFloat4(Core::normalize(xAxis) * halfWidth, 0.0f);
        record.bitangent = toFloat4(Core::normalize(yAxis) * halfHeight, 0.0f);
        record.radiance = toFloat4(area > 0.0f ? color * (power * spreadScale / (area * Core::pi)) : Core::float3{}, area);
        if (!light.usesMis && area > 0.0f && light.spread > 0.0f)
            record.linking.z |= Shaders::lightFlagNoMis;
        for (const float x : {-1.0f, 1.0f})
            for (const float y : {-1.0f, 1.0f})
                bounds.bounds.grow(position + Core::normalize(xAxis) * (x * halfWidth) + Core::normalize(yAxis) * (y * halfHeight));
        bounds.axis = direction;
        bounds.cosThetaO = 1.0f;
        bounds.cosThetaE = 0.0f;
        bounds.planar = true;
        bounds.planeOffset = Core::dot(direction, position);
        bounds.power = area > 0.0f ? power / Core::pi * luminance : 0.0f;
        //! Tokuyoshi et al. fit the vMF of a one-sided area light to Lambert's cosine with a mean direction of half the normal.
        bounds.emission = direction * (0.5f + 0.5f * std::max(1.0f - 2.0f * halfSpread / Core::pi, 0.0f));
        bounds.flux = Core::pi * bounds.power;
        bounds.variance = disk ? (halfWidth * halfWidth + halfHeight * halfHeight) / 4.0f : (halfWidth * halfWidth + halfHeight * halfHeight) / 3.0f;
        break;
    }
    case Scene::LightType::Directional: {
        record.meta.x = Shaders::lightTypeDirectional;
        record.direction.w = std::cos(0.5f * std::max(light.angle, 0.0f));
        record.radiance = toFloat4(color * light.power, 0.0f);
        bounds.distant = true;
        bounds.axis = -direction;
        bounds.cosThetaO = record.direction.w;
        bounds.power = light.power * luminance;
        break;
    }
    }
    //! A light that no scattered ray sees, as a sky dome only for the camera, lights nothing, so next event estimation does not pick it.
    if ((light.hidden & Shaders::lightHiddenMask) == Shaders::lightHiddenMask) {
        bounds.power = 0.0f;
        bounds.flux = 0.0f;
    }
    return record;
}

std::expected<void, Core::Error> LightBuffers::update(NoorRHI::Device& device, const Scene::Scene& scene, const std::span<const MaterialInfo> materials,
                                                      const std::span<const LightBake> bakes) {
    std::vector<Shaders::LightRecord> values;
    std::vector<LightBounds> lightBounds;
    const std::span<const Scene::Light> sceneLights = scene.getLights().getValues();
    for (std::size_t index = 0; index < sceneLights.size(); ++index) {
        LightBounds bounds;
        values.push_back(makeRecord(sceneLights[index], index < bakes.size() ? bakes[index] : LightBake{}, bounds));
        lightBounds.push_back(bounds);
    }
    const std::span<const Scene::Instance> instances = scene.getInstances().getValues();
    std::vector<std::pair<std::uint32_t, std::uint32_t>> emitters;
    const std::uint32_t previousCount = count;
    const std::vector<std::uint32_t> previousInstanceLights = std::move(instanceLights);
    instanceLights.assign(instances.size(), Shaders::invalidIndex);
    for (std::uint32_t instanceIndex = 0; instanceIndex < instances.size(); ++instanceIndex) {
        const Scene::Instance& instance = instances[instanceIndex];
        const Scene::Mesh* mesh = scene.find(instance.mesh);
        if (!mesh || Scene::hasFlag(instance.flags, Scene::InstanceFlags::Hidden))
            continue;
        std::vector<Core::float3> emission;
        std::vector<std::uint32_t> programs;
        std::vector<std::uint32_t> faces;
        const std::uint32_t override = scene.getMaterials().denseIndex(instance.material);
        for (const Scene::MeshSubset& subset : mesh->subsets) {
            const std::uint32_t material = override != Shaders::invalidIndex ? override : scene.getMaterials().denseIndex(subset.material);
            if (material >= materials.size() || (materials[material].flags & Shaders::materialFlagEmissive) == 0 || !materials[material].sampled
                || Core::maxComponent(materials[material].emission) <= 0.0f)
                continue;
            if (emission.empty()) {
                emission.resize(mesh->getTriangleCount());
                programs.assign(mesh->getTriangleCount(), Shaders::invalidIndex);
                faces.assign(mesh->getTriangleCount(), 0);
            }
            const std::uint32_t first = subset.firstIndex / 3;
            const std::uint32_t last = std::min<std::uint32_t>(first + subset.indexCount / 3, mesh->getTriangleCount());
            for (std::uint32_t triangle = first; triangle < last; ++triangle) {
                emission[triangle] = materials[material].emission;
                programs[triangle] = materials[material].emitterProgram;
                faces[triangle] = materials[material].skippedFaces;
            }
        }
        if (emission.empty())
            continue;
        const auto hide = [&](const Scene::InstanceFlags flag, const std::uint32_t bit) { return Scene::hasFlag(instance.flags, flag) ? bit : 0u; };
        const std::uint32_t hidden =
            (hide(Scene::InstanceFlags::NoDiffuseRays, Shaders::lightHiddenDiffuse) | hide(Scene::InstanceFlags::NoGlossyRays, Shaders::lightHiddenGlossy)
             | hide(Scene::InstanceFlags::NoTransmissionRays, Shaders::lightHiddenTransmission)
             | hide(Scene::InstanceFlags::NoVolumeScatterRays, Shaders::lightHiddenVolumeScatter))
            << Shaders::lightHiddenShift;
        instanceLights[instanceIndex] = static_cast<std::uint32_t>(values.size());
        //! A mirroring transform turns the winding, so the face that cross(tangent, bitangent) points to is the back of the mesh.
        const bool mirrored = instance.transform.determinant() < 0.0f;
        for (std::uint32_t triangle = 0; triangle < mesh->getTriangleCount(); ++triangle) {
            const Core::float3 p0 = instance.transform.transformPoint(mesh->positions[mesh->indices[triangle * 3]]);
            const Core::float3 p1 = instance.transform.transformPoint(mesh->positions[mesh->indices[triangle * 3 + 1]]);
            const Core::float3 p2 = instance.transform.transformPoint(mesh->positions[mesh->indices[triangle * 3 + 2]]);
            const float area = 0.5f * Core::length(Core::cross(p1 - p0, p2 - p0));
            Shaders::LightRecord record{};
            record.position = toFloat4(p0, emission[triangle].x);
            record.tangent = toFloat4(p1 - p0, emission[triangle].y);
            record.bitangent = toFloat4(p2 - p0, emission[triangle].z);
            record.radiance = toFloat4(emission[triangle], area);
            record.meta = {Shaders::lightTypeTriangle, instanceIndex, triangle, 0};
            if (programs[triangle] != Shaders::invalidIndex)
                emitters.emplace_back(programs[triangle], static_cast<std::uint32_t>(values.size()));
            const std::uint32_t skipped = mirrored ? swapFaces(faces[triangle]) : faces[triangle];
            record.linking = {static_cast<std::uint32_t>(instance.lightMask), static_cast<std::uint32_t>(instance.lightMask >> 32),
                              skipped | Shaders::lightBouncesUnlimited << Shaders::lightBouncesShift | hidden,
                              programs[triangle] != Shaders::invalidIndex ? Shaders::lightEmissionEvaluated : 0u};
            values.push_back(record);
            LightBounds bounds;
            bounds.bounds.grow(p0);
            bounds.bounds.grow(p1);
            bounds.bounds.grow(p2);
            //! The front face is the side that cross(tangent, bitangent) points to; a triangle that emits on one side has that side's normal.
            const Core::float3 normal = Core::normalize(Core::cross(p1 - p0, p2 - p0));
            bounds.axis = (skipped & Shaders::lightFlagNoFront) != 0 ? -normal : normal;
            bounds.cosThetaO = 1.0f;
            bounds.cosThetaE = 0.0f;
            bounds.twoSided = (skipped & (Shaders::lightFlagNoFront | Shaders::lightFlagNoBack)) == 0;
            bounds.planar = !bounds.twoSided;
            bounds.planeOffset = Core::dot(bounds.axis, p0);
            const bool emits = (skipped & (Shaders::lightFlagNoFront | Shaders::lightFlagNoBack)) != (Shaders::lightFlagNoFront | Shaders::lightFlagNoBack);
            const bool unseen = (hidden >> Shaders::lightHiddenShift & Shaders::lightHiddenMask) == Shaders::lightHiddenMask;
            bounds.power = emits && !unseen && Core::dot(normal, normal) > 0.0f ? area * std::max(Core::luminance(emission[triangle]), 0.0f) : 0.0f;
            bounds.mean = (p0 + p1 + p2) / 3.0f;
            const Core::float3 e1 = p1 - p0;
            const Core::float3 e2 = p2 - p0;
            bounds.variance = (Core::dot(e1, e1) + Core::dot(e2, e2) - Core::dot(e1, e2)) / 18.0f;
            bounds.emission = bounds.twoSided ? Core::float3{} : bounds.axis * 0.5f;
            bounds.flux = (bounds.twoSided ? 2.0f : 1.0f) * Core::pi * bounds.power;
            bounds.sets = instance.lightMask;
            lightBounds.push_back(bounds);
        }
    }
    count = static_cast<std::uint32_t>(values.size());
    visibleToCamera = std::ranges::any_of(sceneLights, &Scene::Light::visibleToCamera);
    if (count != previousCount || instanceLights != previousInstanceLights)
        ++layout;
    if (auto uploaded = uploadValues<Shaders::LightRecord>(device, records, values); !uploaded)
        return uploaded;
    hostRecords = std::move(values);
    if (auto uploaded = uploadSpheres(device); !uploaded)
        return uploaded;
    std::ranges::sort(emitters);
    std::vector<std::uint32_t> emitterValues;
    std::vector<NoorRHI::uint2> rangeValues(emitters.empty() ? 0 : emitters.back().first + 1);
    emitterPrograms.clear();
    for (const auto& [program, light] : emitters) {
        if (emitterPrograms.empty() || emitterPrograms.back().first != program) {
            emitterPrograms.emplace_back(program, 0);
            rangeValues[program].x = static_cast<std::uint32_t>(emitterValues.size());
        }
        ++emitterPrograms.back().second;
        ++rangeValues[program].y;
        emitterValues.push_back(light);
    }
    if (auto uploaded = uploadValues<std::uint32_t>(device, emitterLights, emitterValues); !uploaded)
        return uploaded;
    if (auto uploaded = uploadValues<NoorRHI::uint2>(device, emitterRanges, rangeValues); !uploaded)
        return uploaded;
    std::uint32_t sets = 1;
    for (const Scene::Instance& instance : instances)
        sets = std::max(sets, std::min(instance.lightSet, Shaders::lightSetCount - 1) + 1);
    for (const Scene::Volume& volume : scene.getVolumes().getValues())
        sets = std::max(sets, std::min(volume.lightSet, Shaders::lightSetCount - 1) + 1);
    treeSetCount = sets;
    pendingBounds.clear();
    //! The trees wait for the baked emission of textured emitters, most of which is dark; until then a hit takes their emission at full weight.
    if (!NOORRAY_WEBGPU && !emitters.empty()) {
        pendingBounds = lightBounds;
        for (const auto& [program, light] : emitters) {
            lightBounds[light].power = 0.0f;
            lightBounds[light].flux = 0.0f;
        }
    }
    return buildTrees(device, lightBounds);
}

std::expected<void, Core::Error> LightBuffers::uploadSpheres(NoorRHI::Device& device) {
    std::vector<SphereItem> sphereItems;
    for (std::uint32_t index = 0; index < hostRecords.size() && hostRecords[index].meta.x != Shaders::lightTypeTriangle; ++index)
        if (const Core::float4 sphere = getSphere(hostRecords[index]); sphere.w >= 0.0f)
            sphereItems.push_back({sphere, index});
    std::vector<Shaders::LightSphereNode> sphereNodes;
    buildSpheres(sphereItems, sphereNodes);
    sphereCount = static_cast<std::uint32_t>(sphereNodes.size());
    return uploadValues<Shaders::LightSphereNode>(device, spheres, sphereNodes);
}

std::expected<void, Core::Error> LightBuffers::moveEmitters(const Scene::Scene& scene, const std::span<const Core::Transform> transforms,
                                                            const std::span<const std::uint8_t> moved) {
    const std::span<const Scene::Instance> instances = scene.getInstances().getValues();
    std::size_t first = hostRecords.size();
    std::size_t last = 0;
    for (std::size_t index = 0; index < instances.size() && index < instanceLights.size() && index < moved.size(); ++index) {
        const Scene::Mesh* mesh = scene.find(instances[index].mesh);
        if (!moved[index] || instanceLights[index] == Shaders::invalidIndex || !mesh)
            continue;
        const Core::Transform& transform = transforms[index];
        const std::size_t base = instanceLights[index];
        const std::size_t triangles = std::min<std::size_t>(mesh->getTriangleCount(), hostRecords.size() - base);
        for (std::size_t triangle = 0; triangle < triangles; ++triangle) {
            const Core::float3 p0 = transform.transformPoint(mesh->positions[mesh->indices[triangle * 3]]);
            const Core::float3 p1 = transform.transformPoint(mesh->positions[mesh->indices[triangle * 3 + 1]]);
            const Core::float3 p2 = transform.transformPoint(mesh->positions[mesh->indices[triangle * 3 + 2]]);
            Shaders::LightRecord& record = hostRecords[base + triangle];
            record.position = toFloat4(p0, record.position.w);
            record.tangent = toFloat4(p1 - p0, record.tangent.w);
            record.bitangent = toFloat4(p2 - p0, record.bitangent.w);
            record.radiance.w = 0.5f * Core::length(Core::cross(p1 - p0, p2 - p0));
        }
        if (triangles != 0) {
            first = std::min(first, base);
            last = std::max(last, base + triangles - 1);
        }
    }
    if (first > last)
        return {};
    return Core::check(records.upload(std::span<const Shaders::LightRecord>(hostRecords.data() + first, last + 1 - first), first));
}

std::expected<void, Core::Error> LightBuffers::moveLights(NoorRHI::Device& device, const Scene::Scene& scene, const std::span<const LightBake> bakes,
                                                          const float time) {
    const std::span<const Scene::Light> sceneLights = scene.getLights().getValues();
    std::size_t first = sceneLights.size();
    std::size_t last = 0;
    for (std::size_t index = 0; index < sceneLights.size() && index < hostRecords.size(); ++index) {
        const Scene::Light& light = sceneLights[index];
        if (light.motion.empty() && time >= 0.0f)
            continue;
        Scene::Light moved = light;
        if (time >= 0.0f)
            moved.transform = Core::interpolateMotion(light.motion, time);
        LightBounds bounds;
        Shaders::LightRecord record = makeRecord(moved, index < bakes.size() ? bakes[index] : LightBake{}, bounds);
        //! update keeps what the device baked into the record, as a light texture; motion changes only where the light is.
        record.meta = hostRecords[index].meta;
        record.linking = hostRecords[index].linking;
        hostRecords[index] = record;
        first = std::min(first, index);
        last = index;
    }
    if (first > last)
        return {};
    if (auto uploaded = Core::check(records.upload(std::span<const Shaders::LightRecord>(hostRecords.data() + first, last + 1 - first), first)); !uploaded)
        return uploaded;
    return uploadSpheres(device);
}

std::expected<void, Core::Error> LightBuffers::buildTrees(NoorRHI::Device& device, const std::span<const LightBounds> lightBounds) {
    std::expected<LightTrees, Core::Error> built = buildLightTrees(lightBounds, treeSetCount);
    if (!built)
        return std::unexpected(std::move(built.error()));
    ++trees;
    if (auto uploaded = uploadValues<Shaders::LightTreeNode>(device, nodes, built->nodes); !uploaded)
        return uploaded;
    if (auto uploaded = uploadValues<Shaders::LightTreeSet>(device, treeSets, built->sets); !uploaded)
        return uploaded;
    return uploadValues<NoorRHI::uint2>(device, trails, built->trails);
}

std::expected<void, Core::Error> LightBuffers::weighBakedEmission(NoorRHI::Device& device) {
    std::vector<LightBounds> lightBounds = std::exchange(pendingBounds, {});
    if (lightBounds.empty())
        return {};
    std::vector<Shaders::LightRecord> baked(count);
    if (auto downloaded = Core::check(records.download(std::span(baked))); !downloaded)
        return downloaded;
    for (std::size_t index = 0; index < lightBounds.size() && index < baked.size(); ++index) {
        const Shaders::LightRecord& record = baked[index];
        LightBounds& bounds = lightBounds[index];
        if (record.meta.x != Shaders::lightTypeTriangle || record.linking.w != Shaders::lightEmissionEvaluated || bounds.power <= 0.0f)
            continue;
        //! bakeEmitter keeps the front emission in radiance and the back emission in the w of position, tangent and bitangent; radiance.w is the area.
        const float front = Core::luminance(Core::float3{record.radiance.x, record.radiance.y, record.radiance.z});
        const float back = Core::luminance(Core::float3{record.position.w, record.tangent.w, record.bitangent.w});
        bounds.power = record.radiance.w * std::max({front, back, 0.0f});
        //! A shader that hides the back by Backfacing makes a two-sided material emit on one side, which the trees use to skip the lights behind it.
        if (bounds.twoSided && (front <= 0.0f) != (back <= 0.0f)) {
            const Core::float3 normal = Core::normalize(Core::cross(Core::float3{record.tangent.x, record.tangent.y, record.tangent.z},
                                                                    Core::float3{record.bitangent.x, record.bitangent.y, record.bitangent.z}));
            bounds.axis = front > 0.0f ? normal : -normal;
            bounds.twoSided = false;
            bounds.planar = true;
            bounds.planeOffset = Core::dot(bounds.axis, Core::float3{record.position.x, record.position.y, record.position.z});
            bounds.emission = bounds.axis * 0.5f;
        }
        bounds.flux = (bounds.twoSided ? 2.0f : 1.0f) * Core::pi * bounds.power;
    }
    return buildTrees(device, lightBounds);
}
}
