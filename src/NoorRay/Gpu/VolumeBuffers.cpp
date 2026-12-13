#include "NoorRay/Gpu/VolumeBuffers.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <span>
#include <vector>

#include "NoorRHI/Device/Device.h"
#include "NoorRay/Core/Hash.h"
#include "NoorRay/Core/Log.h"
#include "NoorRay/Gpu/BufferUpload.h"
#include "NoorRay/Materials/Graph.h"

namespace NoorRay::Gpu {

namespace {

//! A density graph bakes to a sparse grid with this many times the voxels per side of the volume resolution, which fits noise finer than the dense grid did.
constexpr std::uint32_t graphGridDetail = 2;

Core::uint3 graphGridCells(const Core::uint3 resolution) {
    const auto cells = [](const std::uint32_t side) {
        return std::max((side * graphGridDetail + Shaders::volumeBrickSize - 1) / Shaders::volumeBrickSize, 1u);
    };
    return {cells(resolution.x), cells(resolution.y), cells(resolution.z)};
}

}

namespace {

std::vector<std::uint32_t> packPairs(const std::span<const std::uint16_t> values) {
    std::vector<std::uint32_t> packed((values.size() + 1) / 2, 0);
    for (std::size_t i = 0; i < values.size(); ++i)
        packed[i / 2] |= std::uint32_t{values[i]} << (16 * (i % 2));
    return packed;
}

//! False without 3D images of that size or for a grid one voxel deep, which an image of depth 1 would make 2D; those keep the grid in a buffer.
template <class T>
std::expected<bool, Core::Error> uploadImage(NoorRHI::Device& device, NoorRHI::Image& image, const Core::uint3 size, const NoorRHI::ImageFormat format,
                                             const std::span<const T> texels, const char* name) {
    const std::uint32_t largest = device.getFeatures().maxVolumeSide;
    if (largest == 0 || size.z < 2 || std::max({size.x, size.y, size.z}) > largest || texels.size() != std::size_t{size.x} * size.y * size.z || texels.empty())
        return false;
    if (auto opened = Core::check(image.open(device, {.width = size.x,
                                                      .height = size.y,
                                                      .depth = size.z,
                                                      .format = format,
                                                      .usage = NoorRHI::ImageUsage::Sampled | NoorRHI::ImageUsage::Bindless,
                                                      .name = name}));
        !opened)
        return std::unexpected(std::move(opened.error()));
    if (auto uploaded = Core::check(image.upload(std::as_bytes(texels))); !uploaded)
        return std::unexpected(std::move(uploaded.error()));
    return true;
}

std::expected<void, Core::Error> uploadEmissionAndMask(NoorRHI::Device& device, const Scene::Volume& volume, VolumeGrid& grid) {
    if (!volume.emissionGrid.empty()) {
        std::expected<bool, Core::Error> image = uploadImage<std::uint32_t>(device, grid.emissionImage, volume.resolution, NoorRHI::ImageFormat::E5b9g9r9Ufloat,
                                                                            volume.emissionGrid, "volume emission");
        if (!image)
            return std::unexpected(std::move(image.error()));
        if (!*image)
            if (auto uploaded = uploadValues<std::uint32_t>(device, grid.emission, volume.emissionGrid, false); !uploaded)
                return uploaded;
    }
    if (volume.mask.empty())
        return {};
    std::expected<bool, Core::Error> image =
        uploadImage<std::uint16_t>(device, grid.maskImage, volume.maskResolution, NoorRHI::ImageFormat::R16Float, volume.mask, "volume mask");
    if (!image)
        return std::unexpected(std::move(image.error()));
    if (*image)
        return {};
    return uploadValues<std::uint32_t>(device, grid.mask, packPairs(volume.mask), false);
}

//! A volume with an emission of its own has some collisions across its bounds, at which the paths gather it.
float emissionMajorant(const Scene::Volume& volume) {
    constexpr float collisions = 8.0f;
    const Core::float3 rate = volume.emissionRate;
    if (rate.x + rate.y + rate.z <= 0.0f && volume.emissionGrid.empty())
        return 0.0f;
    const Core::float3 diagonal = volume.transform.transformVector(volume.bounds.max - volume.bounds.min);
    return collisions / std::max(Core::length(diagonal), 1e-6f);
}

}

std::expected<const VolumeGrid*, Core::Error> VolumeBuffers::getGrid(NoorRHI::Device& device, const Scene::Volume& volume, GraphBakes& bakes,
                                                                     const TextureTable& textures, std::uint64_t& hash) {
    hash = Core::hashValue(volume.resolution, Core::hashSeed);
    if (volume.densityGraph) {
        hash = Core::hashValue(volume.bounds, Core::combineHash(hash, hashGraphValues(*volume.densityGraph, volume.densityParameters, volume.densityTextures)));
        if (readsPlacement(*volume.densityGraph))
            hash = Core::hashValue(volume.transform, hash);
    } else
        hash = Core::hashBytes(std::as_bytes(std::span(volume.density)), hash);
    hash = Core::hashBytes(std::as_bytes(std::span(volume.emissionGrid)), hash);
    hash = Core::hashBytes(std::as_bytes(std::span(volume.mask)), hash);
    const auto finish = [&](VolumeGrid& grid) -> std::expected<const VolumeGrid*, Core::Error> {
        if (!volume.densityGraph)
            return &grid;
        std::expected<bool, Core::Error> finished =
            bakes.finishVolume(device, *volume.densityGraph, volume.densityParameters, volume.densityTextures, textures, grid);
        if (!finished)
            return std::unexpected(std::move(finished.error()));
        return *finished ? &grid : nullptr;
    };
    if (const auto found = grids.find(hash); found != grids.end()) {
        found->second.used = true;
        return finish(found->second.device);
    }
    Grid& grid = grids[hash];
    grid.used = true;
    if (auto uploaded = uploadEmissionAndMask(device, volume, grid.device); !uploaded) {
        grids.erase(hash);
        return std::unexpected(std::move(uploaded.error()));
    }
    if (volume.densityGraph) {
        if (auto baked = bakes.bakeVolume(device, *volume.densityGraph, volume.densityParameters, volume.densityTextures, textures, volume.transform,
                                          volume.bounds, graphGridCells(volume.resolution), grid.device);
            !baked) {
            grids.erase(hash);
            return std::unexpected(std::move(baked.error()));
        }
        return finish(grid.device);
    }
    //! A file grid comes from the host once, so its maximum is found there.
    float maximum = 0.0f;
    for (const std::uint16_t value : volume.density)
        maximum = std::max(maximum, Core::fromHalf(Core::half{value}));
    const NoorRHI::Atomic<std::uint32_t> bits{std::bit_cast<std::uint32_t>(maximum)};
    std::expected<bool, Core::Error> image =
        uploadImage<std::uint16_t>(device, grid.device.densityImage, volume.resolution, NoorRHI::ImageFormat::R16Float, volume.density, "volume density");
    if (!image) {
        grids.erase(hash);
        return std::unexpected(std::move(image.error()));
    }
    std::expected<void, Core::Error> uploaded =
        *image ? std::expected<void, Core::Error>{} : uploadValues<std::uint32_t>(device, grid.device.density, packPairs(volume.density), false);
    if (uploaded)
        uploaded = uploadValues<NoorRHI::Atomic<std::uint32_t>>(device, grid.device.maximum, std::span(&bits, 1), false);
    if (!uploaded) {
        grids.erase(hash);
        return std::unexpected(std::move(uploaded.error()));
    }
    return &grid.device;
}

void VolumeBuffers::setExactDensity(const bool exact) {
    exactDensity = exact;
}

std::expected<std::shared_ptr<const Materials::GraphCode>, Core::Error> VolumeBuffers::predictGraphCode(const std::span<const Scene::Volume> volumes) {
    const auto graphVolume =
        std::ranges::find_if(volumes, [](const Scene::Volume& volume) { return volume.kind == Scene::VolumeKind::Grid && volume.densityGraph; });
    if (!exactDensity || graphVolume == volumes.end())
        return nullptr;
    if (codeGraph && codeGraph->hasSameProgram(*graphVolume->densityGraph))
        return graphCode;
    if (predictedGraph && predictedGraph->hasSameProgram(*graphVolume->densityGraph))
        return predictedCode;
    std::expected<Materials::GraphCode, Core::Error> code = Materials::writeGraphCode(*graphVolume->densityGraph);
    if (!code)
        return std::unexpected(std::move(code.error()));
    predictedGraph = graphVolume->densityGraph;
    predictedCode = std::make_shared<const Materials::GraphCode>(std::move(*code));
    return predictedCode;
}

std::expected<void, Core::Error> VolumeBuffers::updateGraphCode(const std::span<const Scene::Volume> volumes) {
    std::expected<std::shared_ptr<const Materials::GraphCode>, Core::Error> code = predictGraphCode(volumes);
    if (!code)
        return std::unexpected(std::move(code.error()));
    if (!*code)
        codeGraph.reset();
    else if (*code == predictedCode)
        codeGraph = predictedGraph;
    graphCode = std::move(*code);
    predictedGraph.reset();
    predictedCode.reset();
    return {};
}

namespace {

//! A volume without density and emission, as fog whose density is 0, changes no ray, so the kernels skip it and a scene of such volumes has none.
bool isEmptyVolume(const Scene::Volume& volume) {
    if (volume.kind == Scene::VolumeKind::Sparse && volume.grids.empty())
        return true;
    const Core::float3 rate = volume.emissionRate;
    const bool emits = volume.emission.x > 0.0f || volume.emission.y > 0.0f || volume.emission.z > 0.0f || rate.x > 0.0f || rate.y > 0.0f || rate.z > 0.0f
                       || !volume.emissionGrid.empty() || (volume.kind == Scene::VolumeKind::Sparse && !volume.emissionFields.empty());
    const bool extinct =
        volume.absorption.x + volume.absorption.y + volume.absorption.z + volume.scattering.x + volume.scattering.y + volume.scattering.z > 0.0f;
    return !emits && (volume.densityScale <= 0.0f || !extinct);
}

}

bool VolumeBuffers::showsAny(const std::span<const Scene::Volume> volumes) {
    return std::ranges::any_of(volumes, [](const Scene::Volume& volume) { return !isEmptyVolume(volume); });
}

std::expected<void, Core::Error> VolumeBuffers::update(NoorRHI::Device& device, const Scene::Scene& scene, GraphBakes& bakes, const TextureTable& textures) {
    const std::span<const Scene::Volume> volumes = scene.getVolumes().getValues();
    if (auto updated = updateGraphCode(volumes); !updated)
        return updated;
    for (auto& [hash, grid] : grids)
        grid.used = false;
    bricks.begin();
    baking = false;
    std::unordered_map<std::uint64_t, Shown> nextShown;
    std::vector<Shaders::VolumeRecord> values;
    values.reserve(volumes.size());
    for (std::uint32_t index = 0; index < volumes.size(); ++index) {
        const Scene::Volume& volume = volumes[index];
        if (isEmptyVolume(volume))
            continue;
        Shaders::VolumeRecord& record = values.emplace_back();
        const Core::Transform inverse = volume.transform.inverse();
        for (int row = 0; row < 3; ++row)
            record.worldToObject[row] = {inverse.rows[row][0], inverse.rows[row][1], inverse.rows[row][2], inverse.rows[row][3]};
        record.boundsMin = {volume.bounds.min.x, volume.bounds.min.y, volume.bounds.min.z, volume.densityScale};
        record.boundsMax = {volume.bounds.max.x, volume.bounds.max.y, volume.bounds.max.z, volume.anisotropy};
        record.absorption = {volume.absorption.x, volume.absorption.y, volume.absorption.z, volume.emissionRate.x};
        record.scattering = {volume.scattering.x, volume.scattering.y, volume.scattering.z, volume.emissionRate.y};
        record.emission = {volume.emission.x, volume.emission.y, volume.emission.z, volume.emissionRate.z};
        record.extinctionBound = Core::maxComponent(Core::max(volume.absorption, Core::float3{}) + Core::max(volume.scattering, Core::float3{}));
        record.maskResolution.w = std::bit_cast<std::uint32_t>(emissionMajorant(volume));
        record.resolution = {volume.resolution.x, volume.resolution.y, volume.resolution.z, 0};
        record.kind = volume.kind == Scene::VolumeKind::Grid ? Shaders::volumeKindGrid : Shaders::volumeKindHomogeneous;
        record.draineAlpha = volume.draineAlpha;
        const std::uint32_t lightSet = std::min(volume.lightSet, Shaders::lightSetCount - 1) << Shaders::lightSetShift;
        record.kind |= lightSet;
        if (volume.kind == Scene::VolumeKind::Sparse) {
            std::expected<const BrickVolume*, Core::Error> built = bricks.get(device, volume);
            if (!built) {
                //! A volume whose grids do not build stays out of the frame rather than stop it.
                Core::Log::warning("the volume '{}' does not render: {}", volume.name, built.error().message);
                values.pop_back();
                continue;
            }
            bricks.fill(**built, record);
            //! An emitting cell gets enough collisions per voxel to gather its emission.
            const float voxel = std::cbrt(std::abs(volume.transform.determinant()));
            record.maskResolution.w = (*built)->emits ? std::bit_cast<std::uint32_t>(1.0f / std::max(8.0f * voxel, 1e-20f)) : 0u;
            continue;
        }
        const std::size_t expected = std::size_t{volume.resolution.x} * volume.resolution.y * volume.resolution.z;
        const bool grid = volume.kind == Scene::VolumeKind::Grid && expected > 0 && (volume.densityGraph || volume.density.size() == expected);
        if (!grid) {
            record.kind = Shaders::volumeKindHomogeneous | lightSet;
            continue;
        }
        std::uint64_t hash = 0;
        std::expected<const VolumeGrid*, Core::Error> found = getGrid(device, volume, bakes, textures, hash);
        if (!found)
            return std::unexpected(std::move(found.error()));
        const Core::Handle<Scene::Volume> handle = scene.getVolumes().keyAt(index);
        const std::uint64_t key = std::uint64_t{handle.generation} << 32 | handle.index;
        Shown shape{hash, volume.bounds, volume.resolution, volume.maskResolution, !volume.emissionGrid.empty(), !volume.mask.empty()};
        if (*found)
            nextShown[key] = shape;
        else if (const auto last = shown.find(key); last != shown.end())
            if (const auto kept = grids.find(last->second.hash); kept != grids.end()) {
                //! The grid that the volume showed before stays until the new one is baked, in the local bounds and resolution that it was baked for.
                kept->second.used = true;
                found = &kept->second.device;
                shape = last->second;
                nextShown[key] = shape;
                baking = true;
                record.boundsMin = {shape.bounds.min.x, shape.bounds.min.y, shape.bounds.min.z, volume.densityScale};
                record.boundsMax = {shape.bounds.max.x, shape.bounds.max.y, shape.bounds.max.z, volume.anisotropy};
                record.resolution = {shape.resolution.x, shape.resolution.y, shape.resolution.z, 0};
            }
        if (!*found) {
            record.kind = Shaders::volumeKindHomogeneous | lightSet;
            record.boundsMin.w = 0.0f;
            record.absorption = {};
            record.scattering = {};
            record.emission = {};
            record.maskResolution.w = 0;
            baking = true;
            continue;
        }
        const VolumeGrid& deviceGrid = **found;
        if (deviceGrid.density)
            record.density = deviceGrid.density.getPtr();
        record.maximum = deviceGrid.maximum.getPtr();
        if (shape.emission) {
            if (deviceGrid.emission)
                record.emissionGrid = deviceGrid.emission.getPtr();
            record.flags.x = 1;
        }
        if (shape.mask) {
            if (deviceGrid.mask)
                record.mask = deviceGrid.mask.getPtr();
            record.maskResolution = {shape.maskResolution.x, shape.maskResolution.y, shape.maskResolution.z, record.maskResolution.w};
        }
        const auto sampled = [](const NoorRHI::Image& image) { return image ? image.getSampledHandle().value : 0u; };
        record.volumeTextures.y = sampled(deviceGrid.maskImage);
        record.volumeTextures.z = sampled(deviceGrid.densityImage);
        record.volumeTextures.w = sampled(deviceGrid.emissionImage);
        if (record.volumeTextures.y != 0 || record.volumeTextures.z != 0 || record.volumeTextures.w != 0) {
            std::expected<NoorRHI::SamplerHandle, Core::Error> sampler = bricks.getSampler(device);
            if (!sampler)
                return std::unexpected(std::move(sampler.error()));
            record.brickTextures.z = sampler->value;
        }
        if (!volume.densityGraph)
            continue;
        const Core::uint3 cells = graphGridCells(shape.resolution);
        record.resolution = {cells.x, cells.y, cells.z, 0};
        record.cells = (*found)->cells.getPtr();
        //! The 8-bit atlas of the graph grid, sampled as a 3D image where the device has them.
        const VolumeGrid& baked = **found;
        if (baked.atlasWords)
            record.bricks = NoorRHI::Ptr<std::uint32_t>(baked.atlasWords.getPtr().getAddress());
        record.brickOrigin.w = 1;
        record.brickNodes.w = baked.atlasRowBytes / 4;
        record.brickAtlas = {baked.atlasBricks.x, baked.atlasBricks.y, baked.atlasBricks.z, 0};
        if (baked.atlas) {
            std::expected<NoorRHI::SamplerHandle, Core::Error> sampler = bricks.getSampler(device);
            if (!sampler)
                return std::unexpected(std::move(sampler.error()));
            record.brickTextures = {baked.atlas.getSampledHandle().value, 0, sampler->value, Shaders::brickFlagImages};
        }
        record.kind = Shaders::volumeKindSparse | lightSet;
        if (!codeGraph)
            continue;
        //! The medium kernels hold one density program, so the volumes of other programs keep their sparse grid.
        if (!codeGraph->hasSameProgram(*volume.densityGraph)) {
            Core::Log::warning("the volume '{}' has a second density graph program, so it uses its sparse grid", volume.name);
            continue;
        }
        record.kind = Shaders::volumeKindGraph | lightSet;
        record.graphParameters = (*found)->inputs.parameters.getPtr();
        record.graphTextures = (*found)->inputs.textures.getPtr();
    }
    std::erase_if(grids, [](const auto& item) { return !item.second.used; });
    bricks.sweep();
    shown = std::move(nextShown);
    count = static_cast<std::uint32_t>(values.size());
    return uploadValues<Shaders::VolumeRecord>(device, records, values);
}
}
