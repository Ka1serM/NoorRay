#include "SpectralRaytracer.h"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "Materials/Shading/ShadingTables.h"
#include "Realtime/ShaderLoading.h"

namespace
{
constexpr const char* raygenSpv = "Raytracer/Raytracer.spv";
constexpr const char* missSpv = "Raytracer/RaytracingMiss.spv";
constexpr const char* hitSpv = "Raytracer/RaytracingHit.spv";
constexpr const char* emissionHitSpv = "Raytracer/EmissionHit.spv";
constexpr const char* opacityAnyHitSpv = "Raytracer/OpacityAnyHit.spv";
constexpr std::uint32_t SurfaceGroupCount = 2u;

noorrhi::Shader createShader(noorrhi::Device& device, const std::vector<std::uint32_t>& words)
{
    return device.create_shader(std::as_bytes(std::span(words)), "main");
}
}

SpectralRaytracer::SpectralRaytracer(noorrhi::Device& device,
    const uint32_t width, const uint32_t height, const bool exportColorMemory,
    RendererExtensions extensions)
    : common(device, width, height, exportColorMemory,
        RaytracerResources::FullOutputAovs::Written, true, std::move(extensions))
{
    raygen = loadShader(device, raygenSpv);
    const noorrhi::Shader miss = loadShader(device, missSpv);
    const noorrhi::Shader hit = loadShader(device, hitSpv);
    const noorrhi::Shader emissionHit = loadShader(device, emissionHitSpv);
    const noorrhi::Shader opacityAnyHit = loadShader(device, opacityAnyHitSpv);

    // Two ray types per geometry: primary/shadow and emission lookup. Each
    // renderable type adds its own pair of groups after the surface's, in the
    // order the extensions list them.
    std::vector<noorrhi::Shader> closestHits{hit, emissionHit};
    std::vector<noorrhi::Shader> anyHits{opacityAnyHit, opacityAnyHit};
    for (const RenderableType* type : common.extensions().renderables) {
        renderableGroups.emplace(type, static_cast<std::uint32_t>(closestHits.size()));
        const noorrhi::Shader typeClosestHit = createShader(device, type->closestHit);
        const noorrhi::Shader typeAnyHit = createShader(device, type->anyHit);
        for (std::uint32_t rayType = 0; rayType < SurfaceGroupCount; ++rayType) {
            closestHits.push_back(typeClosestHit);
            anyHits.push_back(typeAnyHit);
        }
    }
    library = device.ray_tracing_library({{raygen}, {miss}, closestHits, anyHits, {}},
        {sizeof(nr::graphics::RayPayload)});
    pipeline = device.ray_tracing(std::span(&library, 1), {});

    const std::vector<std::uint16_t> lut = nr::shading::packEnergyLutTables();
    energyLuts = device.buffer<std::uint16_t>(lut.size());
    energyLuts.upload(std::span<const std::uint16_t>(lut));
    common.data.energyLuts = energyLuts.ptr().address;
    const std::vector<float> tables = nr::shading::packSpectralTables();
    spectralTables = device.buffer<float>(tables.size());
    spectralTables.upload(std::span<const float>(tables));
    common.data.spectralTables = spectralTables.ptr().address;
    RaytracerResources::Callbacks callbacks;
    callbacks.hitRecordsChanged = [this](const std::span<const HitRecord> records) {
        onHitRecordsChanged(records);
    };
    common.setCallbacks(std::move(callbacks));
}

void SpectralRaytracer::render(const uint32_t frameIndex, const uint32_t sampleIndex)
{
    common.dispatch(frameIndex, sampleIndex, [this] { renderImpl(); });
}

// A section's records use the two surface groups, or the pair of its
// renderable type, whatever the material.
void SpectralRaytracer::onHitRecordsChanged(const std::span<const HitRecord> records)
{
    std::vector<std::uint32_t> groups;
    groups.reserve(records.size());
    for (const HitRecord& record : records) {
        if (!record.renderable) {
            groups.push_back(record.rayType);
            continue;
        }
        const auto found = renderableGroups.find(record.renderable);
        if (found == renderableGroups.end())
            throw std::runtime_error("The scene uses renderable type " + record.renderable->name
                + ", which this renderer was not given");
        groups.push_back(found->second + record.rayType);
    }
    pipeline = common.device().ray_tracing(std::span(&library, 1), groups);
}

void SpectralRaytracer::renderImpl()
{
    pipeline.trace(raygen, {common.width(), common.height(), 1}, common.data);
}
