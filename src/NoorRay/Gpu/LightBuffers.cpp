#include "NoorRay/Gpu/LightBuffers.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <span>
#include <thread>
#include <tuple>
#include <utility>

#include "NoorRay/Gpu/BufferUpload.h"

namespace NoorRay::Gpu {

namespace {

constexpr std::size_t triangleChunk = 1 << 16;

//! Whether a ray takes light from a light it hits: not without radiance, and past the camera not when hidden from all rays or without MIS.
bool isHitLight(const Shaders::LightRecord& record) {
    if (Core::maxComponent(Core::float3{record.radiance.x, record.radiance.y, record.radiance.z}) <= 0.0f)
        return false;
    const std::uint32_t flags = record.linking.z;
    const bool hidden = (flags >> Shaders::lightHiddenShift & Shaders::lightHiddenMask) == Shaders::lightHiddenMask;
    return (flags & Shaders::lightFlagCamera) != 0 || ((flags & Shaders::lightFlagNoMis) == 0 && !hidden);
}

//! The sphere around the shape that intersectLights tests; radius -1 keeps a light that no ray takes light from out of the tree.
Core::float4 getSphere(const Shaders::LightRecord& record) {
    const Core::float3 centre{record.position.x, record.position.y, record.position.z};
    if (!isHitLight(record))
        return Core::float4{centre.x, centre.y, centre.z, -1.0f};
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

//! The shutter times at which the bounds of a light with motion keys are taken: every key of both key counts and the middles between them.
std::vector<float> sweepTimes(const std::size_t first, const std::size_t second) {
    const std::size_t steps = 2 * std::max<std::size_t>(first, 2) * std::max<std::size_t>(second, 2);
    std::vector<float> times(steps + 1);
    for (std::size_t step = 0; step <= steps; ++step)
        times[step] = static_cast<float>(step) / static_cast<float>(steps);
    return times;
}

//! Bounds that hold the light at every time of the shutter: the light can face any way, so the trees never rule it out.
void sweep(LightBounds& bounds, const std::span<const LightBounds> moved) {
    Core::float3 mean{};
    for (const LightBounds& place : moved) {
        bounds.bounds.grow(place.bounds);
        mean = mean + place.mean;
    }
    mean = mean / static_cast<float>(std::max<std::size_t>(moved.size(), 1));
    float spread = 0.0f;
    for (const LightBounds& place : moved)
        spread += Core::dot(place.mean - mean, place.mean - mean) / static_cast<float>(moved.size());
    bounds.mean = mean;
    bounds.variance += spread;
    bounds.swept = true;
    if (bounds.distant) {
        float turn = 0.0f;
        for (const LightBounds& place : moved)
            turn = std::max(turn, std::acos(std::clamp(Core::dot(place.axis, bounds.axis), -1.0f, 1.0f)));
        bounds.cosThetaO = std::cos(std::min(std::acos(std::clamp(bounds.cosThetaO, -1.0f, 1.0f)) + turn, Core::pi));
        return;
    }
    bounds.flux = (bounds.twoSided ? 1.0f : 2.0f) * bounds.flux;
    bounds.cosThetaO = -1.0f;
    bounds.cosThetaE = 1.0f;
    bounds.twoSided = true;
    bounds.planar = false;
    bounds.emission = {};
}

//! The sphere that holds the spheres of a light at every time.
Core::float4 sweepSphere(const std::span<const Core::float4> spheres) {
    if (spheres.empty() || spheres[0].w < 0.0f)
        return {0.0f, 0.0f, 0.0f, -1.0f};
    const Core::float3 centre{spheres[0].x, spheres[0].y, spheres[0].z};
    float radius = 0.0f;
    for (const Core::float4& sphere : spheres)
        radius = std::max(radius, Core::length(Core::float3{sphere.x, sphere.y, sphere.z} - centre) + sphere.w);
    return {centre.x, centre.y, centre.z, radius};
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
    if (bake.distanceTable && light.type != Scene::LightType::Directional)
        record.meta = {Shaders::lightTypePoint, bake.distanceTable.low, bake.distanceTable.high, 0};
    const std::uint32_t flags = (bake.directional ? Shaders::lightFlagLeavingTexture : 0u) | light.falloffPower << Shaders::lightFalloffShift
                                | (bake.distanceTable && light.type != Scene::LightType::Directional ? Shaders::lightFlagDistanceTable : 0u)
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
    lightSpheres.clear();
    for (std::size_t index = 0; index < sceneLights.size(); ++index) {
        const Scene::Light& light = sceneLights[index];
        const LightBake bake = index < bakes.size() ? bakes[index] : LightBake{};
        LightBounds bounds;
        values.push_back(makeRecord(light, bake, bounds));
        if (light.motion.size() < 2) {
            lightSpheres.push_back(getSphere(values.back()));
            lightBounds.push_back(bounds);
            continue;
        }
        std::vector<LightBounds> places;
        std::vector<Core::float4> spheres{getSphere(values.back())};
        for (const float time : sweepTimes(light.motion.size(), 1)) {
            Scene::Light moved = light;
            moved.transform = Core::interpolateMotion(light.motion, time);
            LightBounds place;
            spheres.push_back(getSphere(makeRecord(moved, bake, place)));
            places.push_back(place);
        }
        sweep(bounds, places);
        lightSpheres.push_back(sweepSphere(spheres));
        lightBounds.push_back(bounds);
    }
    const std::span<const Scene::Instance> instances = scene.getInstances().getValues();
    const std::uint32_t previousCount = count;
    const std::vector<std::uint32_t> previousInstanceLights = std::move(instanceLights);
    instanceLights.assign(instances.size(), Shaders::invalidIndex);
    const auto emissiveMaterial = [&](const Scene::Instance& instance, const Scene::MeshSubset& subset) {
        const std::uint32_t override = scene.getMaterials().denseIndex(instance.material);
        const std::uint32_t material = override != Shaders::invalidIndex ? override : scene.getMaterials().denseIndex(subset.material);
        if (material >= materials.size() || (materials[material].flags & Shaders::materialFlagEmissive) == 0 || !materials[material].sampled
            || Core::maxComponent(materials[material].emission) <= 0.0f)
            return Shaders::invalidIndex;
        return material;
    };
    //! Each emissive instance and its first light; every triangle of its mesh is a light, so its lights follow without gaps.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> emissive;
    std::size_t lightCount = values.size();
    for (std::uint32_t instanceIndex = 0; instanceIndex < instances.size(); ++instanceIndex) {
        const Scene::Instance& instance = instances[instanceIndex];
        const Scene::Mesh* mesh = scene.find(instance.mesh);
        if (!mesh || Scene::hasFlag(instance.flags, Scene::InstanceFlags::Hidden) || mesh->getTriangleCount() == 0)
            continue;
        if (std::ranges::none_of(mesh->subsets, [&](const Scene::MeshSubset& subset) { return emissiveMaterial(instance, subset) != Shaders::invalidIndex; }))
            continue;
        instanceLights[instanceIndex] = static_cast<std::uint32_t>(lightCount);
        emissive.emplace_back(instanceIndex, static_cast<std::uint32_t>(lightCount));
        lightCount += mesh->getTriangleCount();
    }
    const std::size_t firstTriangleLight = values.size();
    values.resize(lightCount);
    lightBounds.resize(lightCount);
    const std::size_t chunks = lightCount - firstTriangleLight < triangleChunk
                                   ? 1
                                   : std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, (lightCount - firstTriangleLight) / triangleChunk);
    std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> chunkEmitters(chunks);
    const auto fillTriangles = [&](const std::pair<std::uint32_t, std::uint32_t> entry, const std::size_t begin, const std::size_t end,
                                   std::vector<std::pair<std::uint32_t, std::uint32_t>>& emitters) {
        const auto [instanceIndex, firstLight] = entry;
        const Scene::Instance& instance = instances[instanceIndex];
        const Scene::Mesh* mesh = scene.find(instance.mesh);
        const std::uint32_t firstTriangle = static_cast<std::uint32_t>(std::max<std::size_t>(begin, firstLight) - firstLight);
        const std::uint32_t lastTriangle = static_cast<std::uint32_t>(std::min<std::size_t>(end, firstLight + mesh->getTriangleCount()) - firstLight);
        const std::uint32_t triangles = lastTriangle - firstTriangle;
        std::vector<Core::float3> emission(triangles);
        std::vector<std::uint32_t> programs(triangles, Shaders::invalidIndex);
        std::vector<std::uint32_t> faces(triangles, 0);
        for (const Scene::MeshSubset& subset : mesh->subsets) {
            const std::uint32_t material = emissiveMaterial(instance, subset);
            if (material == Shaders::invalidIndex)
                continue;
            const std::uint32_t first = std::max(subset.firstIndex / 3, firstTriangle);
            const std::uint32_t last = std::min<std::uint32_t>(subset.firstIndex / 3 + subset.indexCount / 3, lastTriangle);
            for (std::uint32_t triangle = first; triangle < last; ++triangle) {
                emission[triangle - firstTriangle] = materials[material].emission;
                programs[triangle - firstTriangle] = materials[material].emitterProgram;
                faces[triangle - firstTriangle] = materials[material].skippedFaces;
            }
        }
        const auto hide = [&](const Scene::InstanceFlags flag, const std::uint32_t bit) { return Scene::hasFlag(instance.flags, flag) ? bit : 0u; };
        const std::uint32_t hidden =
            (hide(Scene::InstanceFlags::NoDiffuseRays, Shaders::lightHiddenDiffuse) | hide(Scene::InstanceFlags::NoGlossyRays, Shaders::lightHiddenGlossy)
             | hide(Scene::InstanceFlags::NoTransmissionRays, Shaders::lightHiddenTransmission)
             | hide(Scene::InstanceFlags::NoVolumeScatterRays, Shaders::lightHiddenVolumeScatter))
            << Shaders::lightHiddenShift;
        //! A mirroring transform turns the winding, so the face that cross(tangent, bitangent) points to is the back of the mesh.
        const bool mirrored = instance.transform.determinant() < 0.0f;
        //! The places of the vertices over the shutter of an instance or a mesh with motion keys, time after time, for the bounds of its lights.
        const std::size_t meshKeys =
            mesh->motion.keys >= 2 && mesh->motion.positions.size() == std::size_t{mesh->motion.keys} * mesh->getVertexCount() ? mesh->motion.keys : 0;
        std::vector<std::vector<Core::float3>> sweptVertices;
        if (instance.motion.size() >= 2 || meshKeys != 0)
            for (const float time : sweepTimes(instance.motion.size(), meshKeys)) {
                const Core::Transform transform = instance.motion.size() >= 2 ? Core::interpolateMotion(instance.motion, time) : instance.transform;
                std::vector<Core::float3>& vertices = sweptVertices.emplace_back(mesh->getVertexCount());
                const float position = time * static_cast<float>(std::max<std::size_t>(meshKeys, 1) - 1);
                const std::size_t key = meshKeys != 0 ? std::min(static_cast<std::size_t>(position), meshKeys - 2) : 0;
                const float weight = position - static_cast<float>(key);
                for (std::uint32_t vertex = 0; vertex < mesh->getVertexCount(); ++vertex) {
                    Core::float3 local = mesh->positions[vertex];
                    if (meshKeys != 0) {
                        const Core::float3 a = mesh->motion.positions[key * mesh->getVertexCount() + vertex];
                        const Core::float3 b = mesh->motion.positions[(key + 1) * mesh->getVertexCount() + vertex];
                        local = a + (b - a) * weight;
                    }
                    vertices[vertex] = transform.transformPoint(local);
                }
            }
        for (std::uint32_t triangle = firstTriangle; triangle < lastTriangle; ++triangle) {
            const std::uint32_t local = triangle - firstTriangle;
            const std::size_t light = firstLight + triangle;
            const Core::float3 p0 = instance.transform.transformPoint(mesh->positions[mesh->indices[triangle * 3]]);
            const Core::float3 p1 = instance.transform.transformPoint(mesh->positions[mesh->indices[triangle * 3 + 1]]);
            const Core::float3 p2 = instance.transform.transformPoint(mesh->positions[mesh->indices[triangle * 3 + 2]]);
            const float area = 0.5f * Core::length(Core::cross(p1 - p0, p2 - p0));
            Shaders::LightRecord record{};
            record.position = toFloat4(p0, emission[local].x);
            record.tangent = toFloat4(p1 - p0, emission[local].y);
            record.bitangent = toFloat4(p2 - p0, emission[local].z);
            record.radiance = toFloat4(emission[local], area);
            record.meta = {Shaders::lightTypeTriangle, instanceIndex, triangle, 0};
            if (programs[local] != Shaders::invalidIndex)
                emitters.emplace_back(programs[local], static_cast<std::uint32_t>(light));
            const std::uint32_t skipped = mirrored ? swapFaces(faces[local]) : faces[local];
            record.linking = {static_cast<std::uint32_t>(instance.lightMask), static_cast<std::uint32_t>(instance.lightMask >> 32),
                              skipped | Shaders::lightBouncesUnlimited << Shaders::lightBouncesShift | hidden,
                              programs[local] != Shaders::invalidIndex ? Shaders::lightEmissionEvaluated : 0u};
            values[light] = record;
            LightBounds& bounds = lightBounds[light];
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
            bounds.power = emits && !unseen && Core::dot(normal, normal) > 0.0f ? area * std::max(Core::luminance(emission[local]), 0.0f) : 0.0f;
            bounds.mean = (p0 + p1 + p2) / 3.0f;
            const Core::float3 e1 = p1 - p0;
            const Core::float3 e2 = p2 - p0;
            bounds.variance = (Core::dot(e1, e1) + Core::dot(e2, e2) - Core::dot(e1, e2)) / 18.0f;
            bounds.emission = bounds.twoSided ? Core::float3{} : bounds.axis * 0.5f;
            bounds.flux = (bounds.twoSided ? 2.0f : 1.0f) * Core::pi * bounds.power;
            bounds.sets = instance.lightMask;
            if (!sweptVertices.empty()) {
                std::vector<LightBounds> places(sweptVertices.size());
                for (std::size_t time = 0; time < sweptVertices.size(); ++time)
                    for (std::uint32_t corner = 0; corner < 3; ++corner)
                        places[time].bounds.grow(sweptVertices[time][mesh->indices[triangle * 3 + corner]]);
                for (LightBounds& place : places)
                    place.mean = place.bounds.center();
                sweep(bounds, places);
            }
        }
    };
    const auto fillChunk = [&](const std::size_t chunk) {
        const std::size_t begin = firstTriangleLight + (lightCount - firstTriangleLight) * chunk / chunks;
        const std::size_t end = firstTriangleLight + (lightCount - firstTriangleLight) * (chunk + 1) / chunks;
        auto at = std::ranges::upper_bound(emissive, static_cast<std::uint32_t>(begin), {}, &std::pair<std::uint32_t, std::uint32_t>::second);
        for (at = at == emissive.begin() ? at : at - 1; at != emissive.end() && at->second < end; ++at)
            fillTriangles(*at, begin, end, chunkEmitters[chunk]);
    };
    if (chunks == 1)
        fillChunk(0);
    else {
        std::vector<std::jthread> workers;
        workers.reserve(chunks);
        for (std::size_t chunk = 0; chunk < chunks; ++chunk)
            workers.emplace_back(fillChunk, chunk);
    }
    count = static_cast<std::uint32_t>(values.size());
    visibleToCamera = std::ranges::any_of(sceneLights, &Scene::Light::visibleToCamera);
    if (count != previousCount || instanceLights != previousInstanceLights)
        ++layout;
    if (auto uploaded = uploadValues<Shaders::LightRecord>(device, records, values); !uploaded)
        return uploaded;
    if (auto uploaded = uploadSpheres(device); !uploaded)
        return uploaded;
    //! The chunks hold their lights in order, so grouping by program keeps the lights of each program in order.
    std::size_t emitterCount = 0;
    std::uint32_t programCount = 0;
    for (const auto& emitters : chunkEmitters) {
        emitterCount += emitters.size();
        for (const auto& [program, light] : emitters)
            programCount = std::max(programCount, program + 1);
    }
    std::vector<NoorRHI::uint2> rangeValues(programCount);
    for (const auto& emitters : chunkEmitters)
        for (const auto& [program, light] : emitters)
            ++rangeValues[program].y;
    emitterPrograms.clear();
    std::uint32_t emitterOffset = 0;
    for (std::uint32_t program = 0; program < programCount; ++program) {
        if (rangeValues[program].y == 0)
            continue;
        rangeValues[program].x = emitterOffset;
        emitterOffset += rangeValues[program].y;
        emitterPrograms.emplace_back(program, rangeValues[program].y);
    }
    std::vector<std::uint32_t> emitterValues(emitterCount);
    std::vector<std::uint32_t> cursors(programCount);
    for (const auto& emitters : chunkEmitters)
        for (const auto& [program, light] : emitters)
            emitterValues[rangeValues[program].x + cursors[program]++] = light;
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
    if (NOORRAY_WEBGPU || emitterValues.empty())
        return buildTrees(device, lightBounds);
    std::vector<std::pair<float, float>> weights(emitterValues.size());
    for (std::size_t index = 0; index < emitterValues.size(); ++index) {
        LightBounds& bounds = lightBounds[emitterValues[index]];
        weights[index] = {std::exchange(bounds.power, 0.0f), std::exchange(bounds.flux, 0.0f)};
    }
    if (auto built = buildTrees(device, lightBounds); !built)
        return built;
    for (std::size_t index = 0; index < emitterValues.size(); ++index)
        std::tie(lightBounds[emitterValues[index]].power, lightBounds[emitterValues[index]].flux) = weights[index];
    pendingBounds = std::move(lightBounds);
    return {};
}

std::expected<void, Core::Error> LightBuffers::uploadSpheres(NoorRHI::Device& device) {
    std::vector<SphereItem> sphereItems;
    for (std::uint32_t index = 0; index < lightSpheres.size(); ++index)
        if (lightSpheres[index].w >= 0.0f)
            sphereItems.push_back({lightSpheres[index], index});
    std::vector<Shaders::LightSphereNode> sphereNodes;
    buildSpheres(sphereItems, sphereNodes);
    sphereCount = static_cast<std::uint32_t>(sphereNodes.size());
    return uploadValues<Shaders::LightSphereNode>(device, spheres, sphereNodes);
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
        if (bounds.twoSided && !bounds.swept && (front <= 0.0f) != (back <= 0.0f)) {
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
