#include "NoorRay/Gpu/BrickVolumes.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <span>
#include <vector>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Device/Device.h"
#include "NoorRay/Core/Hash.h"
#include "NoorRay/Gpu/BufferUpload.h"
#include "NoorRay/Shaders/Scene/VolumeBricks.h"
#include "NoorRay/Spectral/Blackbody.h"
#include "NoorRayShadersVariants.h"

namespace NoorRay::Gpu {

namespace {

using Scene::GridCoord;

constexpr std::int32_t cellSide = static_cast<std::int32_t>(Shaders::volumeBrickSize);
constexpr std::int32_t nodeCells = static_cast<std::int32_t>(Shaders::brickNodeCells);
constexpr std::uint32_t slotCells = Shaders::brickNodeCells * Shaders::brickNodeCells * Shaders::brickNodeCells;
//! The most cells, source leaf entries and nodes of one volume; past them a volume fails rather than take the memory of the device.
constexpr std::size_t maxCells = std::size_t{1} << 24;
constexpr std::size_t maxEntries = std::size_t{1} << 26;
constexpr std::size_t maxNodes = std::size_t{1} << 24;
//! Smaller grids copy their values, as reading host memory in place costs an import of its pages.
constexpr std::size_t minHostBytes = std::size_t{4} << 20;

std::int32_t floorDiv(const std::int32_t value, const std::int32_t divisor) {
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

GridCoord floorDiv(const GridCoord value, const std::int32_t divisor) {
    return {floorDiv(value.x, divisor), floorDiv(value.y, divisor), floorDiv(value.z, divisor)};
}

GridCoord minCoord(const GridCoord a, const GridCoord b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

GridCoord maxCoord(const GridCoord a, const GridCoord b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

bool lessCoord(const GridCoord a, const GridCoord b) {
    if (a.z != b.z)
        return a.z < b.z;
    if (a.y != b.y)
        return a.y < b.y;
    return a.x < b.x;
}

std::size_t boxCount(const GridCoord low, const GridCoord high) {
    if (high.x < low.x || high.y < low.y || high.z < low.z)
        return 0;
    return std::size_t(high.x - low.x + 1) * std::size_t(high.y - low.y + 1) * std::size_t(high.z - low.z + 1);
}

template <class Visit>
void forBox(const GridCoord low, const GridCoord high, Visit&& visit) {
    for (std::int32_t z = low.z; z <= high.z; ++z)
        for (std::int32_t y = low.y; y <= high.y; ++y)
            for (std::int32_t x = low.x; x <= high.x; ++x)
                visit(GridCoord{x, y, z});
}

bool nearIdentity(const Core::Transform& transform) {
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 4; ++column)
            if (std::abs(transform.rows[row][column] - (row == column ? 1.0f : 0.0f)) > 1e-4f)
                return false;
    return true;
}

//! The index of one grid on the host, as the build reads it: see BrickSource.
struct SourceIndex {
    std::vector<std::uint32_t> nodes;
    std::vector<std::uint32_t> entries;
    std::vector<NoorRHI::float4> tiles;
    Shaders::BrickSource record{};
};

std::expected<SourceIndex, Core::Error> indexSource(const Scene::SparseGrid& grid, const Core::Transform& toSource) {
    SourceIndex index;
    for (int row = 0; row < 3; ++row)
        index.record.toSource[row] = {toSource.rows[row][0], toSource.rows[row][1], toSource.rows[row][2], toSource.rows[row][3]};
    index.record.size.w = nearIdentity(toSource) ? 1u : 0u;
    const auto vector = static_cast<std::int32_t>(grid.channels == 3 ? Shaders::brickSourceVector : 0u);
    if (grid.isDense()) {
        index.record.origin = {grid.origin.x, grid.origin.y, grid.origin.z, static_cast<std::int32_t>(Shaders::brickSourceDense) | vector};
        index.record.size = {grid.denseSize.x, grid.denseSize.y, grid.denseSize.z, index.record.size.w};
        return index;
    }
    //! The leaves of the grid by node, from the node at the lowest leaf.
    GridCoord low{INT32_MAX, INT32_MAX, INT32_MAX};
    GridCoord high{INT32_MIN, INT32_MIN, INT32_MIN};
    for (const GridCoord leaf : grid.leaves) {
        low = minCoord(low, floorDiv(leaf, cellSide));
        high = maxCoord(high, floorDiv(leaf, cellSide));
    }
    std::size_t tileLeaves = 0;
    for (const Scene::GridTile& tile : grid.tiles) {
        const std::int32_t side = static_cast<std::int32_t>(tile.side) / cellSide;
        const GridCoord first = floorDiv(tile.origin, cellSide);
        low = minCoord(low, first);
        high = maxCoord(high, {first.x + side - 1, first.y + side - 1, first.z + side - 1});
        tileLeaves += std::size_t(side) * side * side;
    }
    if (low.x > high.x)
        return index;
    if (tileLeaves > maxEntries)
        return Core::fail(Core::ErrorCode::InvalidArgument, std::format("the grid '{}' has tiles of more than {} leaves", grid.name, maxEntries));
    const GridCoord firstNode = floorDiv(low, nodeCells);
    const GridCoord lastNode = floorDiv(high, nodeCells);
    const std::size_t nodeCount = boxCount(firstNode, lastNode);
    if (nodeCount > maxNodes)
        return Core::fail(Core::ErrorCode::InvalidArgument, std::format("the grid '{}' spans more than {} nodes", grid.name, maxNodes));
    const Core::uint3 nodes{std::uint32_t(lastNode.x - firstNode.x + 1), std::uint32_t(lastNode.y - firstNode.y + 1),
                            std::uint32_t(lastNode.z - firstNode.z + 1)};
    index.record.origin = {firstNode.x * nodeCells, firstNode.y * nodeCells, firstNode.z * nodeCells, vector};
    index.record.size = {nodes.x, nodes.y, nodes.z, index.record.size.w};
    index.nodes.assign(nodeCount, Shaders::invalidIndex);
    const auto entry = [&](const GridCoord leaf) -> std::uint32_t& {
        const GridCoord local{leaf.x - index.record.origin.x, leaf.y - index.record.origin.y, leaf.z - index.record.origin.z};
        const GridCoord node = floorDiv(local, nodeCells);
        std::uint32_t& slot = index.nodes[(std::size_t(node.z) * nodes.y + node.y) * nodes.x + node.x];
        if (slot == Shaders::invalidIndex) {
            slot = static_cast<std::uint32_t>(index.entries.size() / slotCells);
            index.entries.resize(index.entries.size() + slotCells, Shaders::invalidIndex);
        }
        const GridCoord inside{local.x - node.x * nodeCells, local.y - node.y * nodeCells, local.z - node.z * nodeCells};
        return index.entries[std::size_t(slot) * slotCells + std::uint32_t(inside.x << 6 | inside.y << 3 | inside.z)];
    };
    for (std::uint32_t tile = 0; tile < grid.tiles.size(); ++tile) {
        const std::int32_t side = static_cast<std::int32_t>(grid.tiles[tile].side) / cellSide;
        const GridCoord first = floorDiv(grid.tiles[tile].origin, cellSide);
        forBox(first, {first.x + side - 1, first.y + side - 1, first.z + side - 1},
               [&](const GridCoord leaf) { entry(leaf) = Shaders::brickSourceTile | tile; });
        const Core::float3 value = grid.tiles[tile].value;
        index.tiles.push_back({value.x, value.y, value.z, 0.0f});
        if (index.entries.size() > maxEntries)
            return Core::fail(Core::ErrorCode::InvalidArgument, std::format("the grid '{}' has more than {} leaves", grid.name, maxEntries));
    }
    for (std::uint32_t leaf = 0; leaf < grid.leaves.size(); ++leaf)
        entry(floorDiv(grid.leaves[leaf], cellSide)) = leaf;
    return index;
}

//! A cell holds samples from its corner voxel to the next cell's, so a voxel on the low face of a cell is in the cells below it too.
std::expected<void, Core::Error> addCells(std::vector<GridCoord>& cells, const GridCoord low, const GridCoord high, const Core::Transform& toVolume,
                                          const bool identity) {
    GridCoord first;
    GridCoord last;
    if (identity) {
        first = {floorDiv(low.x - 1, cellSide), floorDiv(low.y - 1, cellSide), floorDiv(low.z - 1, cellSide)};
        last = floorDiv(high, cellSide);
    } else {
        //! A trilinear lookup reads the voxels up to one away, and the corners of that box bound it in the volume.
        Core::Bounds bounds;
        for (int corner = 0; corner < 8; ++corner)
            bounds.grow(toVolume.transformPoint(
                {float(corner & 1 ? high.x + 1 : low.x - 1), float(corner & 2 ? high.y + 1 : low.y - 1), float(corner & 4 ? high.z + 1 : low.z - 1)}));
        const auto cell = [](const float value) { return static_cast<std::int32_t>(std::floor(value / float(cellSide))); };
        first = {cell(bounds.min.x) - 1, cell(bounds.min.y) - 1, cell(bounds.min.z) - 1};
        last = {cell(bounds.max.x), cell(bounds.max.y), cell(bounds.max.z)};
    }
    if (cells.size() + boxCount(first, last) > 4 * maxCells)
        return Core::fail(Core::ErrorCode::InvalidArgument, std::format("the volume has more than {} cells", maxCells));
    forBox(first, last, [&](const GridCoord cell) { cells.push_back(cell); });
    return {};
}

std::expected<std::vector<GridCoord>, Core::Error> listCells(const Scene::Volume& volume, const std::span<const Core::Transform> toVolume) {
    std::vector<GridCoord> cells;
    for (std::size_t index = 0; index < volume.grids.size(); ++index) {
        const Scene::SparseGrid& grid = *volume.grids[index];
        const bool identity = nearIdentity(toVolume[index]);
        std::expected<void, Core::Error> added;
        if (grid.isDense()) {
            const GridCoord high{grid.origin.x + std::int32_t(grid.denseSize.x) - 1, grid.origin.y + std::int32_t(grid.denseSize.y) - 1,
                                 grid.origin.z + std::int32_t(grid.denseSize.z) - 1};
            added = addCells(cells, grid.origin, high, toVolume[index], identity);
        }
        for (const GridCoord leaf : grid.leaves) {
            if (!added)
                break;
            added = addCells(cells, leaf, {leaf.x + cellSide - 1, leaf.y + cellSide - 1, leaf.z + cellSide - 1}, toVolume[index], identity);
        }
        for (const Scene::GridTile& tile : grid.tiles) {
            if (!added)
                break;
            const std::int32_t side = static_cast<std::int32_t>(tile.side);
            added = addCells(cells, tile.origin, {tile.origin.x + side - 1, tile.origin.y + side - 1, tile.origin.z + side - 1}, toVolume[index], identity);
        }
        if (!added)
            return std::unexpected(std::move(added.error()));
        std::ranges::sort(cells, lessCoord);
        cells.erase(std::ranges::unique(cells).begin(), cells.end());
    }
    if (cells.size() > maxCells)
        return Core::fail(Core::ErrorCode::InvalidArgument, std::format("the volume '{}' has more than {} cells", volume.name, maxCells));
    return cells;
}

Shaders::BrickField brickField(const Scene::VolumeField& field, const Scene::Volume& volume) {
    Shaders::BrickField result{};
    result.value = {field.value.x, field.value.y, field.value.z, 0.0f};
    if (field.isConstant() || field.grid >= volume.grids.size() || std::size_t{field.first} + field.count > volume.fieldValues.size())
        return result;
    result.grid = field.grid;
    result.first = field.first;
    result.count = field.count;
    result.inverseMaximum = 1.0f / std::max(volume.grids[field.grid]->maximum, 1e-20f);
    //! A scalar grid reads its one channel; a vector grid the dot with the weights, or each channel through its own ramp.
    const bool vector = volume.grids[field.grid]->channels == 3;
    const Core::float3 weights = vector ? field.weights : Core::float3{1.0f, 0.0f, 0.0f};
    result.weights = {weights.x, weights.y, weights.z, vector && field.perChannel != 0 ? 1.0f : 0.0f};
    return result;
}

//! The largest value per channel that a field takes.
Core::float3 fieldMaximum(const Scene::VolumeField& field, const Scene::Volume& volume) {
    if (field.isConstant() || std::size_t{field.first} + field.count > volume.fieldValues.size())
        return field.value;
    Core::float3 largest = volume.fieldValues[field.first];
    for (std::uint32_t entry = 1; entry < field.count; ++entry)
        largest = Core::max(largest, volume.fieldValues[field.first + entry]);
    return largest;
}

const std::vector<NoorRHI::float4>& blackbodyTable() {
    static const std::vector<NoorRHI::float4> table = [] {
        std::vector<NoorRHI::float4> colors;
        for (std::uint32_t entry = 0; entry < Shaders::brickBlackbodyEntries; ++entry) {
            const Core::float3 color = Spectral::blackbodyColor(800.0f + 20.0f * float(entry));
            colors.push_back({color.x, color.y, color.z, 0.0f});
        }
        return colors;
    }();
    return table;
}

//! The emission of a term whose fields are constant, as Shaders/Entries/BuildBricks.slang.
Core::float3 constantEmission(const Scene::VolumeEmission& term) {
    Core::float3 value = Core::max(term.color.value, Core::float3{}) * std::max(term.strength.value.x, 0.0f);
    if (term.blackbody < 0.0f)
        return value;
    constexpr float sigma = 5.670373e-8f * 1e-6f / Core::pi;
    const float kelvin = std::max(term.temperature.value.x * term.temperatureGrid.value.x, 0.0f);
    const float power = sigma * (1.0f + term.blackbody * (kelvin * kelvin * kelvin * kelvin - 1.0f));
    const float position = std::clamp((kelvin - 800.0f) / 20.0f + 0.5f, 0.0f, float(Shaders::brickBlackbodyEntries - 1));
    const NoorRHI::float4 color = blackbodyTable()[static_cast<std::size_t>(position)];
    return value * Core::float3{color.x, color.y, color.z} * std::max(power, 0.0f);
}

std::uint64_t hashVolume(const Scene::Volume& volume) {
    std::uint64_t hash = Core::hashValue(volume.grids.size(), Core::hashSeed);
    for (const std::shared_ptr<const Scene::SparseGrid>& grid : volume.grids)
        hash = Core::combineHash(hash, grid->hash);
    hash = Core::hashBytes(std::as_bytes(std::span(volume.fieldValues)), hash);
    hash = Core::hashValue(volume.densityField, hash);
    hash = Core::hashValue(volume.densityFactor, hash);
    hash = Core::hashValue(volume.albedo, hash);
    hash = Core::hashBytes(std::as_bytes(std::span(volume.emissionFields)), hash);
    hash = Core::hashValue(volume.clipping, hash);
    return Core::hashValue(volume.fullPrecision, hash);
}

NoorRHI::DispatchSize threadsOf(const std::size_t threads) {
    const std::uint32_t width = Shaders::brickDispatchWidth;
    const auto count = static_cast<std::uint32_t>(threads);
    return {std::min(count, width), (count + width - 1) / width, 1};
}

}

std::expected<BrickAtlas, Core::Error> layoutAtlas(const NoorRHI::Device& device, const std::size_t bricks, const NoorRHI::ImageFormat format,
                                                   const std::uint32_t texelBytes) {
    //! The atlas side of a device without 3D images, whose words the shaders filter.
    constexpr std::uint32_t wordAtlasSide = 2048;
    BrickAtlas atlas;
    const std::uint32_t largest = device.getFeatures().maxVolumeSide;
    atlas.images = largest != 0;
    const std::size_t perSide = (atlas.images ? largest : wordAtlasSide) / Shaders::volumeBrickSamples;
    const std::size_t count = std::max<std::size_t>(bricks, 1);
    const auto ceilDiv = [](const std::size_t value, const std::size_t divisor) { return (value + divisor - 1) / divisor; };
    const std::size_t x = std::min(perSide, static_cast<std::size_t>(std::ceil(std::cbrt(double(count)))));
    const std::size_t y = std::min(perSide, static_cast<std::size_t>(std::ceil(std::sqrt(double(ceilDiv(count, x))))));
    const std::size_t z = ceilDiv(count, x * y);
    if (z > perSide)
        return Core::fail(Core::ErrorCode::InvalidArgument, std::format("{} volume bricks do not fit in a 3D image", bricks));
    atlas.bricks = {std::uint32_t(x), std::uint32_t(y), std::uint32_t(z)};
    atlas.size = {atlas.bricks.x * Shaders::volumeBrickSamples, atlas.bricks.y * Shaders::volumeBrickSamples, atlas.bricks.z * Shaders::volumeBrickSamples};
    atlas.rowBytes = atlas.images ? NoorRHI::getCopyRowPitch(format, atlas.size.x) : (atlas.size.x * texelBytes + 3) & ~3u;
    return atlas;
}

std::expected<void, Core::Error> openAtlas(NoorRHI::Device& device, NoorRHI::Image& image, const BrickAtlas& atlas, const NoorRHI::ImageFormat format,
                                           const char* name) {
    if (!atlas.images)
        return {};
    return Core::check(image.open(device, {.width = atlas.size.x,
                                           .height = atlas.size.y,
                                           .depth = atlas.size.z,
                                           .format = format,
                                           .usage = NoorRHI::ImageUsage::Sampled | NoorRHI::ImageUsage::Bindless,
                                           .name = name}));
}

std::expected<NoorRHI::SamplerHandle, Core::Error> BrickVolumes::getSampler(NoorRHI::Device& device) {
    if (!sampler)
        if (auto opened = Core::check(sampler.open(device, {.filter = NoorRHI::Filter::Linear,
                                                            .addressU = NoorRHI::AddressMode::ClampToEdge,
                                                            .addressV = NoorRHI::AddressMode::ClampToEdge,
                                                            .addressW = NoorRHI::AddressMode::ClampToEdge}));
            !opened)
            return std::unexpected(std::move(opened.error()));
    return sampler.getHandle();
}

void BrickVolumes::begin() {
    for (auto& [hash, entry] : volumes)
        entry.used = false;
}

void BrickVolumes::sweep() {
    std::erase_if(volumes, [](const auto& item) { return !item.second.used; });
}

std::expected<const BrickVolume*, Core::Error> BrickVolumes::get(NoorRHI::Device& device, const Scene::Volume& volume) {
    const std::uint64_t hash = hashVolume(volume);
    if (const auto found = volumes.find(hash); found != volumes.end()) {
        found->second.used = true;
        return &found->second.bricks;
    }
    Entry entry;
    if (auto built = build(device, volume, entry.bricks); !built)
        return std::unexpected(std::move(built.error()));
    entry.used = true;
    return &volumes.insert_or_assign(hash, std::move(entry)).first->second.bricks;
}

void BrickVolumes::fill(const BrickVolume& bricks, Shaders::VolumeRecord& record) const {
    record.kind = (record.kind & ~((1u << Shaders::lightSetShift) - 1u)) | Shaders::volumeKindBricks;
    record.boundsMin = {bricks.bounds.min.x, bricks.bounds.min.y, bricks.bounds.min.z, record.boundsMin.w};
    record.boundsMax = {bricks.bounds.max.x, bricks.bounds.max.y, bricks.bounds.max.z, record.boundsMax.w};
    record.density = bricks.nodes.getPtr();
    record.cells = bricks.records.getPtr();
    record.maximum = bricks.maximum.getPtr();
    if (bricks.densityWords)
        record.bricks = bricks.densityWords.getPtr();
    if (bricks.emissionWords)
        record.emissionGrid = bricks.emissionWords.getPtr();
    if (bricks.albedoWords)
        record.albedoWords = bricks.albedoWords.getPtr();
    if (bricks.albedoAtlas) {
        record.volumeFlags |= Shaders::volumeFlagAlbedo;
        record.extinctionBound = bricks.extinctionBound;
    }
    record.volumeTextures.x = bricks.albedo ? bricks.albedo.getSampledHandle().value : 0u;
    record.brickOrigin = {bricks.originCell.x, bricks.originCell.y, bricks.originCell.z, static_cast<std::int32_t>(bricks.texelBytes)};
    record.brickNodes = {bricks.nodeCount.x, bricks.nodeCount.y, bricks.nodeCount.z, bricks.densityRowWords};
    std::uint32_t flags = bricks.emissionAtlas ? Shaders::brickFlagEmissionAtlas : 0u;
    if (bricks.density)
        flags |= Shaders::brickFlagImages;
    record.brickTextures = {bricks.density ? bricks.density.getSampledHandle().value : 0u, bricks.emission ? bricks.emission.getSampledHandle().value : 0u,
                            sampler.getHandle().value, flags};
    record.brickAtlas = {bricks.atlas.x, bricks.atlas.y, bricks.atlas.z, bricks.emissionRowWords};
    record.brickEmission = {bricks.constantEmission.x, bricks.constantEmission.y, bricks.constantEmission.z, 0.0f};
}

std::expected<void, Core::Error> BrickVolumes::build(NoorRHI::Device& device, const Scene::Volume& volume, BrickVolume& bricks) {
    if (volume.grids.empty())
        return Core::fail(Core::ErrorCode::InvalidArgument, std::format("the volume '{}' has no grids", volume.name));
    //! The index space of the first grid is that of the volume.
    const Core::Transform toObject = volume.grids.front()->indexToObject;
    std::vector<Core::Transform> toVolume;
    std::vector<SourceIndex> sources;
    for (const std::shared_ptr<const Scene::SparseGrid>& grid : volume.grids) {
        toVolume.push_back(toObject.inverse() * grid->indexToObject);
        std::expected<SourceIndex, Core::Error> index = indexSource(*grid, grid->indexToObject.inverse() * toObject);
        if (!index)
            return std::unexpected(std::move(index.error()));
        sources.push_back(std::move(*index));
    }
    std::expected<std::vector<GridCoord>, Core::Error> listed = listCells(volume, toVolume);
    if (!listed)
        return std::unexpected(std::move(listed.error()));
    const std::vector<GridCoord>& cells = *listed;
    if (cells.empty())
        return Core::fail(Core::ErrorCode::InvalidArgument, std::format("the grids of the volume '{}' are empty", volume.name));

    //! The node table of the cells, and per cell its place in the records.
    GridCoord low{INT32_MAX, INT32_MAX, INT32_MAX};
    GridCoord high{INT32_MIN, INT32_MIN, INT32_MIN};
    for (const GridCoord cell : cells) {
        low = minCoord(low, cell);
        high = maxCoord(high, cell);
    }
    const GridCoord firstNode = floorDiv(low, nodeCells);
    const GridCoord lastNode = floorDiv(high, nodeCells);
    if (boxCount(firstNode, lastNode) > maxNodes)
        return Core::fail(Core::ErrorCode::InvalidArgument, std::format("the volume '{}' spans more than {} nodes", volume.name, maxNodes));
    bricks.originCell = {firstNode.x * nodeCells, firstNode.y * nodeCells, firstNode.z * nodeCells};
    bricks.nodeCount = {std::uint32_t(lastNode.x - firstNode.x + 1), std::uint32_t(lastNode.y - firstNode.y + 1), std::uint32_t(lastNode.z - firstNode.z + 1)};
    bricks.bounds = {{float(low.x * cellSide), float(low.y * cellSide), float(low.z * cellSide)},
                     {float((high.x + 1) * cellSide), float((high.y + 1) * cellSide), float((high.z + 1) * cellSide)}};
    std::vector<std::uint32_t> nodes(boxCount(firstNode, lastNode), Shaders::invalidIndex);
    std::vector<NoorRHI::int4> cellList;
    cellList.reserve(cells.size());
    std::uint32_t slots = 0;
    for (const GridCoord cell : cells) {
        const GridCoord local{cell.x - bricks.originCell.x, cell.y - bricks.originCell.y, cell.z - bricks.originCell.z};
        const GridCoord node = floorDiv(local, nodeCells);
        std::uint32_t& slot = nodes[(std::size_t(node.z) * bricks.nodeCount.y + node.y) * bricks.nodeCount.x + node.x];
        if (slot == Shaders::invalidIndex)
            slot = slots++;
        const GridCoord inside{local.x - node.x * nodeCells, local.y - node.y * nodeCells, local.z - node.z * nodeCells};
        const std::uint32_t record = slot * slotCells + std::uint32_t((inside.z * nodeCells + inside.y) * nodeCells + inside.x);
        cellList.push_back({local.x, local.y, local.z, static_cast<std::int32_t>(record)});
    }

    //! The atlas: a brick per cell.
    const NoorRHI::DeviceFeatures& features = device.getFeatures();
    const std::size_t count = cells.size();
    const NoorRHI::ImageFormat densityFormat = volume.fullPrecision ? NoorRHI::ImageFormat::R16Unorm : NoorRHI::ImageFormat::R8Unorm;
    constexpr NoorRHI::ImageFormat emissionFormat = NoorRHI::ImageFormat::B10g11r11Float;
    bricks.texelBytes = volume.fullPrecision ? 2 : 1;
    std::expected<BrickAtlas, Core::Error> densityAtlas = layoutAtlas(device, count, densityFormat, bricks.texelBytes);
    if (!densityAtlas)
        return std::unexpected(std::move(densityAtlas.error()));
    std::expected<BrickAtlas, Core::Error> emissionAtlas = layoutAtlas(device, count, emissionFormat, 4);
    if (!emissionAtlas)
        return std::unexpected(std::move(emissionAtlas.error()));
    const bool images = densityAtlas->images;
    bricks.atlas = densityAtlas->bricks;
    const std::uint32_t atlasX = bricks.atlas.x;
    const std::uint32_t atlasY = bricks.atlas.y;
    const std::uint32_t atlasZ = bricks.atlas.z;
    const std::uint32_t densityRowBytes = densityAtlas->rowBytes;
    const std::uint32_t emissionRowBytes = emissionAtlas->rowBytes;
    bricks.densityRowWords = densityRowBytes / 4;
    bricks.emissionRowWords = emissionRowBytes / 4;

    //! The emission: a field over the grids needs an atlas, a constant one only marks the cells that emit.
    std::vector<Shaders::BrickEmission> emissions;
    bool varies = false;
    for (const Scene::VolumeEmission& term : volume.emissionFields) {
        emissions.push_back({brickField(term.color, volume),
                             brickField(term.strength, volume),
                             brickField(term.temperature, volume),
                             brickField(term.temperatureGrid, volume),
                             {term.blackbody, 0.0f, 0.0f, 0.0f}});
        varies = varies || emissions.back().color.count != 0 || emissions.back().strength.count != 0 || emissions.back().temperature.count != 0
                 || emissions.back().temperatureGrid.count != 0;
        if (!varies)
            bricks.constantEmission = bricks.constantEmission + constantEmission(term);
    }
    bricks.emissionAtlas = varies;
    //! The volume reader folds a constant colour into the coefficients; a field gets an atlas in the layout of the emission atlas.
    bricks.albedoAtlas = !volume.albedo.isConstant();
    if (bricks.albedoAtlas) {
        const Core::float3 largest = Core::max(fieldMaximum(volume.albedo, volume), Core::float3{});
        const Core::float3 scattering = Core::max(volume.scattering, Core::float3{});
        const Core::float3 absorption = Core::max(volume.absorption, Core::float3{});
        //! Scattering times colour plus absorption times one minus it: bounded by the larger up to colour 1, by scattering times colour above.
        bricks.extinctionBound = Core::maxComponent(Core::max(scattering * Core::max(largest, Core::float3{1.0f, 1.0f, 1.0f}), absorption));
    }
    bricks.emits = varies || Core::maxComponent(bricks.constantEmission) > 0.0f;
    if (varies)
        bricks.constantEmission = {};

    //! The device buffers: the grid values in place where the device reads host memory, the indices, and the outputs.
    std::vector<NoorRHI::Buffer<std::uint32_t>> sourceNodes(sources.size());
    std::vector<NoorRHI::Buffer<std::uint32_t>> sourceEntries(sources.size());
    std::vector<NoorRHI::Buffer<float>> sourceValues(sources.size());
    std::vector<NoorRHI::Buffer<NoorRHI::float4>> sourceTiles(sources.size());
    std::vector<bool> copyValues(sources.size(), false);
    std::vector<Shaders::BrickSource> sourceRecords;
    for (std::size_t index = 0; index < sources.size(); ++index) {
        const Scene::SparseGrid& grid = *volume.grids[index];
        const std::span<const float> values(reinterpret_cast<const float*>(grid.values.data()), grid.values.size() / sizeof(float));
        const bool inPlace = features.hostBuffers && values.size_bytes() >= minHostBytes && sourceValues[index].openHost(device, values);
        if (!inPlace) {
            if (auto opened = Core::check(sourceValues[index].open(device, std::max<std::size_t>(values.size(), 1))); !opened)
                return opened;
            copyValues[index] = !values.empty();
        }
        if (auto uploaded = uploadValues<std::uint32_t>(device, sourceNodes[index], sources[index].nodes, false); !uploaded)
            return uploaded;
        if (auto uploaded = uploadValues<std::uint32_t>(device, sourceEntries[index], sources[index].entries, false); !uploaded)
            return uploaded;
        if (auto uploaded = uploadValues<NoorRHI::float4>(device, sourceTiles[index], sources[index].tiles, false); !uploaded)
            return uploaded;
        Shaders::BrickSource record = sources[index].record;
        record.nodes = sourceNodes[index].getPtr();
        record.entries = sourceEntries[index].getPtr();
        record.values = sourceValues[index].getPtr();
        record.tiles = sourceTiles[index].getPtr();
        sourceRecords.push_back(record);
    }
    std::vector<NoorRHI::float4> fieldValues;
    fieldValues.reserve(volume.fieldValues.size());
    for (const Core::float3 value : volume.fieldValues)
        fieldValues.push_back({value.x, value.y, value.z, 0.0f});
    NoorRHI::Buffer<Shaders::BrickSource> sourceBuffer;
    NoorRHI::Buffer<NoorRHI::float4> fieldBuffer;
    NoorRHI::Buffer<Shaders::BrickEmission> emissionBuffer;
    NoorRHI::Buffer<NoorRHI::float4> blackbodyBuffer;
    NoorRHI::Buffer<NoorRHI::int4> cellBuffer;
    std::expected<void, Core::Error> uploaded = uploadValues<Shaders::BrickSource>(device, sourceBuffer, sourceRecords, false);
    if (uploaded)
        uploaded = uploadValues<NoorRHI::float4>(device, fieldBuffer, fieldValues, false);
    if (uploaded)
        uploaded = uploadValues<Shaders::BrickEmission>(device, emissionBuffer, emissions, false);
    if (uploaded)
        uploaded = uploadValues<NoorRHI::float4>(device, blackbodyBuffer, blackbodyTable(), false);
    if (uploaded)
        uploaded = uploadValues<NoorRHI::int4>(device, cellBuffer, cellList, false);
    if (uploaded)
        uploaded = uploadValues<std::uint32_t>(device, bricks.nodes, nodes, false);
    if (uploaded)
        uploaded = openZeroed(device, bricks.records, std::size_t{std::max(slots, 1u)} * slotCells);
    if (uploaded)
        uploaded = openZeroed(device, bricks.maximum, 1);
    if (!uploaded)
        return uploaded;
    if (auto opened = Core::check(bricks.densityWords.open(device, densityAtlas->getWords())); !opened)
        return opened;
    if (bricks.emissionAtlas)
        if (auto opened = Core::check(bricks.emissionWords.open(device, emissionAtlas->getWords())); !opened)
            return opened;
    if (bricks.albedoAtlas)
        if (auto opened = Core::check(bricks.albedoWords.open(device, emissionAtlas->getWords())); !opened)
            return opened;
    if (bricks.albedoAtlas)
        if (auto opened = openAtlas(device, bricks.albedo, *emissionAtlas, emissionFormat, "volume colour bricks"); !opened)
            return opened;
    if (auto opened = openAtlas(device, bricks.density, *densityAtlas, densityFormat, "volume density bricks"); !opened)
        return opened;
    if (bricks.emissionAtlas)
        if (auto opened = openAtlas(device, bricks.emission, *emissionAtlas, emissionFormat, "volume emission bricks"); !opened)
            return opened;
    if (images)
        if (auto opened = getSampler(device); !opened)
            return std::unexpected(std::move(opened.error()));
    if (!builder)
        if (auto opened = Core::check(builder.open(device, *Shaders::buildBricks[0])); !opened)
            return opened;

    //! One list: the values, then the passes, then the copies to the images.
    NoorRHI::CommandList list(device);
    for (std::size_t index = 0; index < sources.size(); ++index)
        if (copyValues[index])
            list.upload(sourceValues[index],
                        std::span(reinterpret_cast<const float*>(volume.grids[index]->values.data()), volume.grids[index]->values.size() / sizeof(float)));
    Shaders::BrickBuildArguments arguments{};
    arguments.sources = sourceBuffer.getPtr();
    arguments.fieldValues = fieldBuffer.getPtr();
    arguments.emissions = emissionBuffer.getPtr();
    arguments.blackbody = blackbodyBuffer.getPtr();
    arguments.cells = cellBuffer.getPtr();
    arguments.records = bricks.records.getPtr();
    arguments.densityWords = bricks.densityWords.getPtr();
    arguments.emissionWords = bricks.emissionAtlas ? bricks.emissionWords.getPtr() : NoorRHI::Ptr<std::uint32_t>{};
    arguments.albedoWords = bricks.albedoAtlas ? bricks.albedoWords.getPtr() : NoorRHI::Ptr<std::uint32_t>{};
    arguments.albedo = brickField(volume.albedo, volume);
    arguments.hasAlbedo = bricks.albedoAtlas ? 1u : 0u;
    arguments.maximum = bricks.maximum.getPtr();
    arguments.density = brickField(volume.densityField, volume);
    arguments.densityFactor = brickField(volume.densityFactor, volume);
    arguments.origin = {bricks.originCell.x * cellSide, bricks.originCell.y * cellSide, bricks.originCell.z * cellSide, 0};
    arguments.atlas = {atlasX, atlasY, atlasZ, static_cast<std::uint32_t>(count)};
    arguments.pitch = {densityRowBytes, emissionRowBytes, bricks.texelBytes, bricks.emissionAtlas ? 1u : 0u};
    arguments.clipping = volume.clipping;
    arguments.emissionCount = bricks.emits ? static_cast<std::uint32_t>(emissions.size()) : 0u;
    const auto pass = [&](const std::uint32_t number, const std::size_t threads) {
        arguments.pass = number;
        arguments.threads = static_cast<std::uint32_t>(threads);
        list.dispatch(builder, threadsOf(threads), arguments);
    };
    pass(0, count);
    pass(1, bricks.densityWords.getSize());
    if (bricks.emissionAtlas)
        pass(2, bricks.emissionWords.getSize());
    if (bricks.albedoAtlas)
        pass(3, bricks.albedoWords.getSize());
    if (images) {
        list.copy(bricks.densityWords, 0, bricks.density, 0);
        if (bricks.emissionAtlas)
            list.copy(bricks.emissionWords, 0, bricks.emission, 0);
        if (bricks.albedoAtlas)
            list.copy(bricks.albedoWords, 0, bricks.albedo, 0);
    }
    auto token = Core::check(device.submit(std::move(list)));
    if (!token)
        return std::unexpected(std::move(token.error()));
    //! The sources and the words of the images go as soon as the device is done with them.
    if (auto waited = Core::check(device.wait(*token)); !waited)
        return waited;
    if (images) {
        bricks.densityWords = {};
        bricks.emissionWords = {};
        bricks.albedoWords = {};
    }
    return {};
}

}
