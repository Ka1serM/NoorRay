#include "NoorRay/Gpu/EnvironmentBuffers.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <vector>

#include "NoorRHI/Device/Device.h"
#include "NoorRay/Core/Hash.h"
#include "NoorRay/Gpu/BufferUpload.h"
#include "NoorRay/Gpu/GraphBakes.h"
#include "NoorRay/Gpu/TextureTable.h"
#include "NoorRay/Materials/Graph.h"
#include "NoorRay/Shaders/Materials/GraphBakeRecords.h"
#include "NoorRayShadersVariants.h"

namespace NoorRay::Gpu {

namespace {

constexpr std::uint32_t minBakeWidth = 2048;
constexpr std::uint32_t maxBakeWidth = 8192;

constexpr std::array rayInputs{Materials::GraphInput::IsCameraRay,  Materials::GraphInput::IsDiffuseRay, Materials::GraphInput::RayDepth,
                               Materials::GraphInput::DiffuseDepth, Materials::GraphInput::IsGlossyRay,  Materials::GraphInput::IsTransmissionRay};

//! An RGB9E5 image that the device fills from the texels of a bake.
std::expected<void, Core::Error> openMap(NoorRHI::Device& device, NoorRHI::CommandList& list, const WorldBake& world, NoorRHI::Image& target,
                                         const char* name) {
    target = {};
    if (auto opened = Core::check(target.open(device, {.width = world.width,
                                                       .height = world.width / 2,
                                                       .format = NoorRHI::ImageFormat::E5b9g9r9Ufloat,
                                                       .usage = NoorRHI::ImageUsage::Sampled | NoorRHI::ImageUsage::Bindless,
                                                       .name = name}));
        !opened)
        return opened;
    list.copy(world.output, 0, target, 0);
    return {};
}

}

std::expected<void, Core::Error> EnvironmentBuffers::measure(NoorRHI::Device& device, NoorRHI::CommandList& list, const NoorRHI::TextureHandle map,
                                                             const std::uint32_t mapWidth, const std::uint32_t mapHeight) {
    if (!cellPipeline)
        if (auto opened = Core::check(cellPipeline.open(device, *Shaders::environmentCells[0])); !opened)
            return opened;
    if (!pyramidPipeline)
        if (auto opened = Core::check(pyramidPipeline.open(device, *Shaders::environmentPyramid[0])); !opened)
            return opened;
    const std::uint32_t columns = std::max(std::bit_floor(std::min(mapWidth, maxWidth)), 2u);
    const std::uint32_t rows = columns / 2;
    //! The levels down to two by one, then the total.
    std::vector<std::size_t> offsets{0};
    for (std::uint32_t level = 0; (rows >> level) > 0; ++level)
        offsets.push_back(offsets.back() + std::size_t{columns >> level} * (rows >> level));
    if (pyramid.getSize() != offsets.back() + 1)
        if (auto opened = Core::check(pyramid.open(device, offsets.back() + 1)); !opened)
            return opened;
    const auto dispatchSize = [](const std::uint32_t count) { return NoorRHI::DispatchSize{count, 1, 1}; };
    list.pushLabel("EnvironmentPyramid");
    list.dispatch(cellPipeline, dispatchSize(columns * rows),
                  Shaders::EnvironmentCellArguments{pyramid.getPtr(), map.value, nearest.value, mapWidth, mapHeight, columns, rows, {}});
    for (std::size_t level = 1; level < offsets.size(); ++level) {
        const auto side = [&](const std::uint32_t base, const std::size_t at) { return std::max(base >> at, 1u); };
        const std::uint32_t targetColumns = side(columns, level);
        const std::uint32_t targetRows = side(rows, level);
        list.dispatch(pyramidPipeline, dispatchSize(targetColumns * targetRows),
                      Shaders::EnvironmentPyramidArguments{pyramid.getPtr() + offsets[level - 1], pyramid.getPtr() + offsets[level], side(columns, level - 1),
                                                           side(rows, level - 1), targetColumns, targetRows});
    }
    list.popLabel();
    width = columns;
    height = rows;
    return {};
}

std::expected<void, Core::Error> EnvironmentBuffers::bake(NoorRHI::Device& device, const Scene::Scene& scene, const TextureTable& textures, GraphBakes& bakes) {
    const Scene::Environment& environment = scene.getEnvironment();
    if (!environment.graph) {
        image = {};
        cameraImage = {};
        bakedKey = 0;
        return {};
    }
    const std::uint64_t key = hashGraphValues(*environment.graph, environment.graphParameters, environment.graphTextures) | 1u;
    if (key == bakedKey)
        return {};
    std::uint32_t side = minBakeWidth;
    for (const Scene::MaterialTexture& item : environment.graphTextures)
        if (const Scene::Texture* source = scene.find(item.texture))
            side = std::clamp(source->width, side, maxBakeWidth);
    side &= ~1u;
    const auto readsRay = [&](const Materials::GraphInput input) { return environment.graph->reads(Materials::GraphOutput::Emission, input); };
    //! The queue runs bake, copies and pyramid before any later frame; the bake buffers retire after.
    WorldBake worldBake;
    WorldBake cameraBake;
    if (std::ranges::any_of(rayInputs, readsRay))
        if (auto started = bakes.bakeWorld(device, environment, textures, Shaders::graphBakeWorldCamera, side, cameraBake); !started)
            return started;
    if (auto started = bakes.bakeWorld(device, environment, textures, Shaders::graphBakeWorld, side, worldBake); !started)
        return started;
    NoorRHI::CommandList list(device);
    cameraImage = {};
    if (cameraBake.output)
        if (auto opened = openMap(device, list, cameraBake, cameraImage, "World camera"); !opened)
            return opened;
    if (auto opened = openMap(device, list, worldBake, image, "World"); !opened)
        return opened;
    if (auto measured = measure(device, list, image.getSampledHandle(), side, side / 2); !measured)
        return measured;
    if (auto submitted = Core::check(device.submit(std::move(list))); !submitted)
        return std::unexpected(std::move(submitted.error()));
    bakedKey = key;
    measuredKey = key;
    return {};
}

std::expected<void, Core::Error> EnvironmentBuffers::update(NoorRHI::Device& device, const Scene::Scene& scene, const TextureTable& textures,
                                                            GraphBakes& bakes) {
    const Scene::Environment& environment = scene.getEnvironment();
    color = environment.color;
    strength = environment.strength;
    rotation = environment.rotation;
    hidden = environment.hidden;
    cameraView = environment.visibleToCamera ? Shaders::environmentVisible : environment.opaque ? Shaders::environmentBlack : Shaders::environmentTransparent;
    sampler = textures.getSampler(Scene::TextureWrap::Repeat, environment.filter);
    nearest = textures.getSampler(Scene::TextureWrap::Repeat, Scene::TextureFilter::Closest);
    if (auto result = bake(device, scene, textures, bakes); !result)
        return result;
    std::uint64_t key = 0;
    if (environment.graph) {
        texture = image ? image.getSampledHandle() : NoorRHI::TextureHandle{};
        key = image ? bakedKey : 0;
    } else {
        const Scene::Texture* map = scene.find(environment.texture);
        texture = map ? textures.getTexture(environment.texture) : NoorRHI::TextureHandle{};
        if (map && texture) {
            key = Core::combineHash(Core::hashValue(environment.texture), Core::hashValue(texture.value));
            key = Core::combineHash(key, Core::hashValue(std::array{map->width, map->height}));
            key = Core::combineHash(key, Core::hashValue(reinterpret_cast<std::uintptr_t>(map->data.data()))) | 1u;
            if (key != measuredKey) {
                NoorRHI::CommandList list(device);
                if (auto measured = measure(device, list, texture, map->width, map->height); !measured)
                    return measured;
                if (auto submitted = Core::check(device.submit(std::move(list))); !submitted)
                    return std::unexpected(std::move(submitted.error()));
                measuredKey = key;
            }
        }
    }
    if (key == 0) {
        width = 0;
        height = 0;
        measuredKey = 0;
    }
    selectionScale = texture ? strength : std::max(Core::luminance(color), 0.0f) * strength;
    return {};
}

void EnvironmentBuffers::fill(Shaders::SceneData& record) const {
    record.environmentPyramid = pyramid.getPtr();
    record.environment = {texture.value, sampler.value, width, height};
    record.environmentCamera = {cameraImage ? cameraImage.getSampledHandle().value : 0, sampler.value};
    record.environmentColor = {color.x, color.y, color.z, strength};
    record.environmentParams.x = rotation;
    record.sceneCenter.w = cameraView;
}

}
