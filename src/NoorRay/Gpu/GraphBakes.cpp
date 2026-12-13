#include "NoorRay/Gpu/GraphBakes.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <utility>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Device/Device.h"
#include "NoorRay/Core/Hash.h"
#include "NoorRay/Core/Log.h"
#include "NoorRay/Gpu/BrickVolumes.h"
#include "NoorRay/Gpu/BufferUpload.h"
#include "NoorRay/Gpu/MaterialTable.h"
#include "NoorRay/Gpu/TextureTable.h"
#include "NoorRay/Materials/Graph.h"
#include "NoorRay/Materials/GraphShader.h"
#include "NoorRay/Shaders/Common/GpuRecords.h"
#include "NoorRayShadersVariants.h"

namespace NoorRay::Gpu {

namespace {

//! The texels per side of a light texture: at least enough for a gobo of fine noise, and as many as its largest image, so no image detail is lost.
constexpr std::uint32_t minLightResolution = 512;
constexpr std::uint32_t maxLightResolution = 4096;

std::uint32_t lightResolution(const Scene::Scene& scene, const std::span<const Scene::MaterialTexture> graphTextures) {
    std::uint32_t resolution = minLightResolution;
    for (const Scene::MaterialTexture& item : graphTextures)
        if (const Scene::Texture* texture = scene.find(item.texture))
            resolution = std::max({resolution, texture->width, texture->height});
    return std::min(resolution, maxLightResolution);
}

std::uint64_t getKey(const Scene::LightHandle handle) {
    return std::uint64_t{handle.generation} << 32 | handle.index;
}

std::uint32_t bakeKind(const Scene::LightType type, const bool directional) {
    switch (type) {
    case Scene::LightType::Spot:
        return Shaders::graphBakeSpot;
    case Scene::LightType::Point:
    case Scene::LightType::Sphere:
        return Shaders::graphBakeSphere;
    default:
        return directional ? Shaders::graphBakeAreaDirection : Shaders::graphBakeArea;
    }
}

Shaders::GraphBakeRecord makeRecord(const Core::Transform& transform, const std::uint32_t kind) {
    Shaders::GraphBakeRecord record{};
    record.kind = kind;
    for (std::size_t row = 0; row < 3; ++row)
        record.objectToWorld[row] = {transform.rows[row][0], transform.rows[row][1], transform.rows[row][2], transform.rows[row][3]};
    return record;
}

NoorRHI::DispatchSize getDispatch(const std::uint32_t threads) {
    const std::uint32_t groups = std::max<std::uint32_t>((threads + Shaders::graphBakeGroupSize - 1) / Shaders::graphBakeGroupSize, 1);
    const std::uint32_t rows = (groups + Shaders::graphBakeRowGroups - 1) / Shaders::graphBakeRowGroups;
    return {std::min(groups, Shaders::graphBakeRowGroups) * Shaders::graphBakeGroupSize, rows, 1};
}

}

namespace {

//! The emission of a light shader that reads nothing but the Ray Length at the distances of the table, or none for any other shader.
std::optional<std::vector<NoorRHI::float4>> distanceValues(const Materials::Graph& graph, const std::span<const Core::float4> parameters) {
    const std::uint32_t emission = graph.getOutput(Materials::GraphOutput::Emission);
    if (!graph.reads(Materials::GraphOutput::Emission, Materials::GraphInput::Distance))
        return std::nullopt;
    std::vector<NoorRHI::float4> values(Shaders::lightDistanceTableSize);
    for (std::uint32_t index = 0; index < Shaders::lightDistanceTableSize; ++index) {
        const float octaves = Shaders::lightDistanceTableOctaves * static_cast<float>(index) / static_cast<float>(Shaders::lightDistanceTableSize - 1);
        const float distance = Shaders::lightDistanceTableNear * std::exp2(octaves);
        const Materials::GraphInputValue known{Materials::GraphInput::Distance, {distance, distance, distance, distance}};
        const std::optional<Core::float4> value = graph.evaluateUniform(emission, parameters, std::span(&known, 1));
        if (!value)
            return std::nullopt;
        const float strength = std::max(value->w, 0.0f);
        values[index] = {std::max(value->x, 0.0f) * strength, std::max(value->y, 0.0f) * strength, std::max(value->z, 0.0f) * strength, 0.0f};
    }
    return values;
}

}

bool readsPlacement(const Materials::Graph& graph) {
    return std::ranges::any_of(graph.getInstructions(), [](const Materials::GraphInstruction& instruction) {
        if (instruction.op != Materials::GraphOp::Input)
            return false;
        const auto input = static_cast<Materials::GraphInput>(instruction.index);
        return input == Materials::GraphInput::Position || input == Materials::GraphInput::Normal || input == Materials::GraphInput::GeometricNormal
               || input == Materials::GraphInput::Tangent || input == Materials::GraphInput::Incoming || input == Materials::GraphInput::ObjectLocation;
    });
}

bool readsOnlyDirection(const Materials::Graph& graph) {
    const std::span<const Materials::GraphInstruction> instructions = graph.getInstructions();
    std::vector<bool> used(instructions.size());
    used[graph.getOutput(Materials::GraphOutput::Emission)] = true;
    bool incoming = false;
    for (std::size_t index = instructions.size(); index-- > 0;) {
        const Materials::GraphInstruction& instruction = instructions[index];
        if (!used[index])
            continue;
        for (const std::uint32_t operand : graph.operands(instruction))
            used[operand] = true;
        if (instruction.op != Materials::GraphOp::Input)
            continue;
        switch (static_cast<Materials::GraphInput>(instruction.index)) {
        case Materials::GraphInput::Incoming:
            incoming = true;
            break;
        case Materials::GraphInput::Position:
        case Materials::GraphInput::Normal:
        case Materials::GraphInput::GeometricNormal:
        case Materials::GraphInput::Uv0:
        case Materials::GraphInput::Uv1:
        case Materials::GraphInput::Uv2:
        case Materials::GraphInput::Uv3:
        case Materials::GraphInput::Uv4:
        case Materials::GraphInput::Uv5:
        case Materials::GraphInput::Uv6:
        case Materials::GraphInput::Uv7:
        case Materials::GraphInput::ObjectPosition:
        case Materials::GraphInput::Generated:
            return false;
        default:
            break;
        }
    }
    return incoming;
}

std::uint64_t hashGraphValues(const Materials::Graph& graph, const std::span<const Core::float4> parameters,
                              const std::span<const Scene::MaterialTexture> textures) {
    std::uint64_t hash = Core::combineHash(Core::hashSeed, graph.getHash());
    hash = Core::hashBytes(std::as_bytes(parameters), hash);
    for (const Scene::MaterialTexture& texture : textures) {
        hash = Core::combineHash(hash, std::uint64_t{texture.texture.generation} << 32 | texture.texture.index);
        hash = Core::combineHash(hash, std::uint64_t{std::to_underlying(texture.wrap)} << 8 | std::to_underlying(texture.filter));
        hash = Core::hashValue(texture.transform, hash);
    }
    return hash;
}

std::expected<const NoorRHI::ComputePipeline*, Core::Error> GraphBakes::getKernel(NoorRHI::Device& device, const Materials::Graph& graph) {
    std::expected<Materials::GraphCode, Core::Error> code = Materials::writeGraphCode(graph);
    if (!code)
        return std::unexpected(std::move(code.error()));
    std::unique_ptr<Kernel>& kernel = kernels[code->key];
    if (kernel)
        return &kernel->pipeline;
    auto created = std::make_unique<Kernel>();
    if (auto spliced = Materials::spliceGraphShader(*Shaders::bakeGraph[0], *code, created->code, created->shader); !spliced) {
        kernels.erase(code->key);
        return std::unexpected(std::move(spliced.error()));
    }
    created->shader.keepsPipeline = false;
    if (auto opened = Core::check(created->pipeline.open(device, created->shader)); !opened) {
        kernels.erase(code->key);
        return std::unexpected(std::move(opened.error()));
    }
    kernel = std::move(created);
    return &kernel->pipeline;
}

std::expected<void, Core::Error> GraphBakes::bake(NoorRHI::Device& device, const Materials::Graph& graph, const std::span<const Core::float4> parameters,
                                                  const std::span<const Scene::MaterialTexture> graphTextures, const TextureTable& textures,
                                                  Shaders::GraphBakeRecord record, const std::uint32_t threads, BakeInputs& inputs) {
    if (parameters.size() != graph.getParameterSlots() || graphTextures.size() != graph.getTextureCount())
        return Core::fail(Core::ErrorCode::InvalidArgument,
                          std::format("a light or volume graph has {} parameters and {} textures, but reads {} and {}", parameters.size(), graphTextures.size(),
                                      graph.getParameterSlots(), graph.getTextureCount()));
    std::expected<const NoorRHI::ComputePipeline*, Core::Error> pipeline = getKernel(device, graph);
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    std::vector<Shaders::MaterialTextureRecord> textureRecords;
    for (const Scene::MaterialTexture& texture : graphTextures)
        textureRecords.push_back(makeTextureRecord(texture, textures));
    if (auto result = uploadValues<NoorRHI::float4>(device, inputs.parameters, parameters, false); !result)
        return result;
    if (auto result = uploadValues<Shaders::MaterialTextureRecord>(device, inputs.textures, textureRecords, false); !result)
        return result;
    record.parameters = inputs.parameters.getPtr();
    record.textures = inputs.textures.getPtr();
    if (auto result = uploadValues<Shaders::GraphBakeRecord>(device, inputs.record, std::span(&record, 1), false); !result)
        return result;
    NoorRHI::CommandList list(device);
    list.pushLabel("GraphBake");
    list.dispatch(**pipeline, getDispatch(threads), Shaders::GraphBakeArguments{inputs.record.getPtr()});
    list.popLabel();
    if (auto token = Core::check(device.submit(std::move(list))); !token)
        return std::unexpected(std::move(token.error()));
    return {};
}

std::expected<void, Core::Error> GraphBakes::average(NoorRHI::Device& device, const std::uint32_t kind, const std::uint32_t resolution, Entry& entry) {
    if (!averagePipeline)
        if (auto opened = Core::check(averagePipeline.open(device, *Shaders::averageLightBake[0])); !opened)
            return opened;
    if (!entry.average)
        if (auto opened = Core::check(entry.average.open(device, 1)); !opened)
            return opened;
    if (!entry.readback)
        if (auto opened = Core::check(entry.readback.open(device, 1)); !opened)
            return opened;
    NoorRHI::CommandList list(device);
    list.pushLabel("LightAverage");
    list.dispatch(averagePipeline, NoorRHI::DispatchSize{Shaders::lightAverageGroupSize, 1, 1},
                  Shaders::LightAverageArguments{entry.output.getPtr(), entry.average.getPtr(), resolution, kind});
    list.download(entry.average, entry.readback);
    list.popLabel();
    auto token = Core::check(device.submit(std::move(list)));
    if (!token)
        return std::unexpected(std::move(token.error()));
    averageToken = *token;
    entry.pending = true;
    return {};
}

std::expected<void, Core::Error> GraphBakes::waitAverages(NoorRHI::Device& device) {
    if (!averageToken)
        return {};
    return Core::check(device.wait(std::exchange(averageToken, {})));
}

std::expected<bool, Core::Error> GraphBakes::collectAverages() {
    bool changed = false;
    for (auto& [key, entry] : entries) {
        if (!entry.pending || !entry.readback.isReady())
            continue;
        auto values = Core::check(entry.readback.read());
        if (!values)
            return std::unexpected(std::move(values.error()));
        entry.pending = false;
        const NoorRHI::float4 mean = (*values)[0];
        const Core::float3 average{mean.x, mean.y, mean.z};
        changed = changed || average != entry.bake.average;
        entry.bake.average = average;
        if (entry.light < lights.size())
            lights[entry.light].average = average;
    }
    return changed;
}

std::expected<void, Core::Error> GraphBakes::updateLights(NoorRHI::Device& device, const Scene::Scene& scene, const TextureTable& textures) {
    const Core::SlotMap<Scene::Light>& sceneLights = scene.getLights();
    lights.assign(sceneLights.size(), LightBake{});
    for (auto& [key, entry] : entries)
        entry.used = false;
    for (auto& [key, table] : distanceTables)
        table.used = false;
    for (std::uint32_t index = 0; index < sceneLights.size(); ++index) {
        const Scene::Light& light = sceneLights.getValues()[index];
        if (!light.graph)
            continue;
        const Materials::Graph& graph = *light.graph;
        if (const float* constant = graph.constantOf(graph.getOutput(Materials::GraphOutput::Emission))) {
            lights[index].average = Core::float3{constant[0], constant[1], constant[2]} * std::max(constant[3], 0.0f);
            continue;
        }
        //! Cycles evaluates a light shader at each receiver, so a falloff of the Ray Length becomes a table over the distance instead of a bake.
        if (light.type != Scene::LightType::Directional) {
            const std::uint64_t tableKey = hashGraphValues(graph, light.graphParameters, light.graphTextures);
            DistanceTable& table = distanceTables[getKey(sceneLights.keyAt(index))];
            if (!table.known || table.key != tableKey) {
                const std::optional<std::vector<NoorRHI::float4>> found = distanceValues(graph, light.graphParameters);
                table.applies = found.has_value();
                if (found) {
                    std::vector<NoorRHI::float4> values = *found;
                    float peak = 0.0f;
                    for (const NoorRHI::float4& value : values)
                        peak = std::max({peak, value.x, value.y, value.z});
                    for (NoorRHI::float4& value : values)
                        value = peak > 0.0f ? NoorRHI::float4{value.x / peak, value.y / peak, value.z / peak, 0.0f} : NoorRHI::float4{};
                    if (auto uploaded = uploadValues<NoorRHI::float4>(device, table.values, values, false); !uploaded)
                        return uploaded;
                    table.peak = {peak, peak, peak};
                }
                table.key = tableKey;
                table.known = true;
            }
            table.used = true;
            if (table.applies) {
                lights[index].average = table.peak;
                lights[index].distanceTable = table.values.getPtr();
                continue;
            }
        }
        const bool directional = readsOnlyDirection(graph);
        const std::uint32_t kind = bakeKind(light.type, directional);
        Shaders::GraphBakeRecord record = makeRecord(light.transform, kind);
        record.shape = {0.5f * light.width, 0.5f * light.height, light.radius, 0.5f / std::tan(0.5f * std::clamp(light.spotAngle, 1e-3f, 3.14f))};
        const std::uint32_t resolution = lightResolution(scene, light.graphTextures);
        record.resolution = {resolution, resolution, 1, 0};
        std::uint64_t hash = Core::combineHash(Core::combineHash(hashGraphValues(graph, light.graphParameters, light.graphTextures), kind), resolution);
        hash = Core::hashValue(record.shape, hash);
        if (readsPlacement(graph))
            hash = Core::hashValue(light.transform, hash);
        Entry& entry = entries[getKey(sceneLights.keyAt(index))];
        entry.used = true;
        entry.light = index;
        if (entry.key != hash || !entry.output) {
            const std::size_t texels = std::size_t{resolution} * resolution;
            if (!entry.output || entry.output.getSize() != texels)
                if (auto opened = Core::check(entry.output.open(device, texels)); !opened)
                    return opened;
            record.output = entry.output.getPtr();
            if (auto baked =
                    bake(device, graph, light.graphParameters, light.graphTextures, textures, record, static_cast<std::uint32_t>(texels), entry.inputs);
                !baked)
                return baked;
            //! A mean from an earlier bake, or the first mean of 1, still gives unbiased light sampling, since the sampling and its pdf read the same table.
            if (!entry.pending)
                if (auto averaged = average(device, kind, resolution, entry); !averaged)
                    return averaged;
            entry.key = hash;
            entry.bake.resolution = resolution;
            entry.bake.texels = entry.output.getPtr();
            entry.bake.directional = directional;
            if (light.type == Scene::LightType::Directional) {
                Core::Log::warning("light '{}': a sun shader bakes to its mean colour", light.name);
                entry.bake.texels = {};
                entry.bake.resolution = 0;
            }
        }
        lights[index] = entry.bake;
    }
    std::erase_if(entries, [](const auto& item) { return !item.second.used; });
    std::erase_if(distanceTables, [](const auto& item) { return !item.second.used; });
    return {};
}

std::expected<void, Core::Error> GraphBakes::bakeWorld(NoorRHI::Device& device, const Scene::Environment& environment, const TextureTable& textures,
                                                       const std::uint32_t kind, const std::uint32_t width, WorldBake& world) {
    //! The object space of the bake is the z-up space of Blender.
    Core::Transform toWorld;
    toWorld.rows[1][1] = 0.0f;
    toWorld.rows[1][2] = 1.0f;
    toWorld.rows[2][1] = -1.0f;
    toWorld.rows[2][2] = 0.0f;
    Shaders::GraphBakeRecord record = makeRecord(toWorld, kind);
    record.resolution = {width, width / 2, 1, 0};
    const std::size_t texels = std::size_t{width} * (width / 2);
    world.width = width;
    if (auto opened = Core::check(world.output.open(device, texels)); !opened)
        return opened;
    record.output = world.output.getPtr();
    return bake(device, *environment.graph, environment.graphParameters, environment.graphTextures, textures, record, static_cast<std::uint32_t>(texels),
                world.inputs);
}

std::expected<void, Core::Error> GraphBakes::bakeVolume(NoorRHI::Device& device, const Materials::Graph& graph, const std::span<const Core::float4> parameters,
                                                        const std::span<const Scene::MaterialTexture> graphTextures, const TextureTable& textures,
                                                        const Core::Transform& transform, const Core::Bounds& bounds, const Core::uint3 cells,
                                                        VolumeGrid& grid) {
    Shaders::GraphBakeRecord record = makeRecord(transform, Shaders::graphBakeVolumeCells);
    record.shape = {bounds.min.x, bounds.min.y, bounds.min.z, 0.0f};
    record.boundsMax = {bounds.max.x, bounds.max.y, bounds.max.z, 0.0f};
    //! The sample count comes from the record, so that the driver does not unroll the loop over a brick with the graph inlined, which never finishes compiling.
    record.resolution = {cells.x, cells.y, cells.z, Shaders::volumeBrickSamples * Shaders::volumeBrickSamples * Shaders::volumeBrickSamples};
    const std::size_t count = std::size_t{cells.x} * cells.y * cells.z;
    const auto blocks = [](const std::uint32_t side) { return std::size_t{(side + Shaders::volumeMajorantBlock - 1) / Shaders::volumeMajorantBlock}; };
    //! The cells, then their majorant blocks, which the bake raises from zero.
    if (auto opened = openZeroed(device, grid.cells, count + blocks(cells.x) * blocks(cells.y) * blocks(cells.z)); !opened)
        return opened;
    if (auto opened = openZeroed(device, grid.maximum, 3); !opened)
        return opened;
    if (!grid.readback)
        if (auto opened = Core::check(grid.readback.open(device, 3)); !opened)
            return opened;
    record.output = grid.cells.getPtr().as<std::uint32_t>();
    record.blocks = NoorRHI::AtomicPtr<std::uint32_t>(grid.cells.getPtr().getAddress() + count * sizeof(NoorRHI::uint2));
    record.maximum = grid.maximum.getPtr();
    if (auto baked = bake(device, graph, parameters, graphTextures, textures, record, static_cast<std::uint32_t>(count), grid.inputs); !baked)
        return baked;
    NoorRHI::CommandList list(device);
    list.download(grid.maximum, grid.readback);
    if (auto token = Core::check(device.submit(std::move(list))); !token)
        return std::unexpected(std::move(token.error()));
    grid.record = record;
    grid.counting = true;
    return {};
}

std::expected<bool, Core::Error> GraphBakes::finishVolume(NoorRHI::Device& device, const Materials::Graph& graph,
                                                          const std::span<const Core::float4> parameters,
                                                          const std::span<const Scene::MaterialTexture> graphTextures, const TextureTable& textures,
                                                          VolumeGrid& grid) {
    if (!grid.counting)
        return true;
    if (!grid.readback.isReady())
        return false;
    auto counts = Core::check(grid.readback.read());
    if (!counts)
        return std::unexpected(std::move(counts.error()));
    grid.counting = false;
    const std::size_t bricks = (*counts)[1].value;
    const std::size_t count = std::size_t{grid.record.resolution.x} * grid.record.resolution.y * grid.record.resolution.z;
    Core::Log::info(
        "baked a sparse volume grid of {}x{}x{} cells: {} bricks ({:.1f} MB)", grid.record.resolution.x, grid.record.resolution.y, grid.record.resolution.z,
        bricks, static_cast<double>(bricks * Shaders::volumeBrickSamples * Shaders::volumeBrickSamples * Shaders::volumeBrickSamples + count * 8) / (1 << 20));
    if (bricks == 0)
        return true;
    std::expected<BrickAtlas, Core::Error> layout = layoutAtlas(device, bricks, NoorRHI::ImageFormat::R8Unorm, 1);
    if (!layout)
        return std::unexpected(std::move(layout.error()));
    grid.atlasBricks = layout->bricks;
    grid.atlasRowBytes = layout->rowBytes;
    if (auto opened = openZeroed(device, grid.atlasWords, layout->getWords()); !opened)
        return std::unexpected(std::move(opened.error()));
    if (auto opened = openAtlas(device, grid.atlas, *layout, NoorRHI::ImageFormat::R8Unorm, "volume graph bricks"); !opened)
        return std::unexpected(std::move(opened.error()));
    Shaders::GraphBakeRecord record = grid.record;
    record.kind = Shaders::graphBakeVolumeBricks;
    record.atlas = grid.atlasWords.getPtr();
    record.atlasRowBytes = layout->rowBytes;
    record.atlasBricks = {layout->bricks.x, layout->bricks.y, layout->bricks.z, 0};
    if (auto baked = bake(device, graph, parameters, graphTextures, textures, record, static_cast<std::uint32_t>(count), grid.inputs); !baked)
        return std::unexpected(std::move(baked.error()));
    if (!layout->images)
        return true;
    //! The words go to the image once the bake that fills them is done, and then go.
    NoorRHI::CommandList list(device);
    list.copy(grid.atlasWords, 0, grid.atlas, 0);
    auto token = Core::check(device.submit(std::move(list)));
    if (!token)
        return std::unexpected(std::move(token.error()));
    if (auto waited = Core::check(device.wait(*token)); !waited)
        return std::unexpected(std::move(waited.error()));
    grid.atlasWords = {};
    return true;
}

}
