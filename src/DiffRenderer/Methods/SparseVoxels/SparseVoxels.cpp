#include "DiffRenderer/Methods/SparseVoxels/SparseVoxels.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <numeric>
#include <utility>

#include "SparseVoxelEditing.slang.h"
#include "SparseVoxelImaging.slang.h"
#include "SparseVoxelRasterizing.slang.h"

namespace DiffRenderer::Methods {

using namespace NoorRHI;

namespace {

constexpr Description description{
    .id = "svraster",
    .name = "SVRaster",
    .representation = "adaptive sparse voxels of an octree: trilinear density on shared corners and SH degree 3 per voxel",
    .renderer = "emission-absorption rasterization of voxels in the view-dependent octree order",
    .discontinuities = "none: the density is continuous, the octree refines at edges",
    .reference = "Sun et al. 2025",
    .scene = true,
    .object = true,
    .volume = true,
    .result = Result::Volume,
};

constexpr std::uint32_t maxLevels = 16;
constexpr std::uint32_t maxShDegree = 3;
constexpr std::uint32_t shRestCount = 15;
constexpr std::uint32_t tileSize = 16;
constexpr std::uint32_t orderBits = 48;
constexpr std::uint32_t gridKeyBits = 3 * (maxLevels + 1);
constexpr std::uint32_t keepChild = 8;
constexpr std::uint32_t maxVoxels = 10'000'000;
constexpr std::uint32_t insideLevels = 6;
constexpr double outsideRatio = 2.0;
constexpr float nearDistance = 0.02f;
constexpr float initialDensity = -10.0f;
constexpr float noInterval = 1e30f;
constexpr double evaluationSupersampling = 1.5;
constexpr double maxSupersampling = 1.5;
constexpr int supersamplingFrom = 1000;
constexpr int shDegreeEvery = 1000;
constexpr int adaptMargin = 500;
constexpr double baseIterations = 20000.0;
constexpr double geometryRate = 0.025;
constexpr double sh0Rate = 0.01;
constexpr double shRestRate = 0.00025;
constexpr double rateDecay = 0.1;
constexpr Training::AdamSettings adamSettings{.beta1 = 0.1f, .beta2 = 0.99f, .epsilon = 1e-15f};
constexpr float ssimWeight = 0.02f;
constexpr float colorConcentration = 0.01f;
constexpr float distortionWeight = 0.1f;
constexpr float variationWeight = 1e-10f;
constexpr float pruneStart = 1e-4f;
constexpr float pruneEnd = 0.05f;
constexpr double subdivideQuantile = 0.95;
constexpr double outsideQuantile = 0.9;
constexpr std::size_t sumCount = 11;
constexpr std::size_t rasterLossSlot = 9;
constexpr std::size_t momentPlanes = 5;
constexpr std::size_t partialPlanes = 3;
constexpr int ssimBorder = 5;
constexpr float stepScale = 100.0f;
constexpr float shC0 = 0.28209479177387814f;
//! The cells along the longest side of the volume that readVolume samples.
constexpr std::uint32_t volumeCells = 256;
//! The bounds of the volume hold the voxels that stop at least this share of the light.
constexpr float volumeAlpha = 0.01f;
//! A dispatch has at most 65535 groups in x; the kernels loop with a stride of the thread count.
constexpr std::uint32_t maxThreads = 65535u * 256u;

std::uint32_t getThreads(const std::size_t count) {
    return static_cast<std::uint32_t>(std::clamp<std::size_t>(count, 1, maxThreads));
}

std::uint32_t getTiles(const std::uint32_t size) {
    return (size + tileSize - 1) / tileSize;
}

//! Python round, which rounds a half to the even neighbour.
int roundEven(const double value) {
    return static_cast<int>(std::nearbyint(value));
}

std::uint32_t getScaled(const std::uint32_t size, const double scale) {
    return static_cast<std::uint32_t>(roundEven(size * scale));
}

int getShift(const std::uint32_t level) {
    return 3 * static_cast<int>(maxLevels - level);
}

float3 getLookAt(const Scenes::Camera& camera) {
    return {camera.worldToCamera[2].x, camera.worldToCamera[2].y, camera.worldToCamera[2].z};
}

float3 operator-(const float3 a, const float3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

float3 operator+(const float3 a, const float3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

float3 operator*(const float value, const float3 a) {
    return {value * a.x, value * a.y, value * a.z};
}

float dot(const float3 a, const float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

float getLength(const float3 a) {
    return std::sqrt(dot(a, a));
}

SparseVoxelLayout::Camera toCamera(const Scenes::Camera& camera, const std::uint32_t width, const std::uint32_t height) {
    const float scaleX = static_cast<float>(width) / static_cast<float>(camera.width);
    const float scaleY = static_cast<float>(height) / static_cast<float>(camera.height);
    const float3 position = camera.getPosition();
    return {
        .worldToCamera = {camera.worldToCamera[0], camera.worldToCamera[1], camera.worldToCamera[2]},
        .intrinsics = {camera.intrinsics.x * scaleX, camera.intrinsics.y * scaleY, camera.intrinsics.z * scaleX, camera.intrinsics.w * scaleY},
        .origin = {position.x, position.y, position.z, nearDistance},
        .width = width,
        .height = height,
        .tilesX = getTiles(width),
        .tilesY = getTiles(height),
    };
}

//! exp_linear_11 of SVRaster.
float activateDensity(const float raw) {
    return raw > 1.1f ? raw : std::exp(0.909090909091f * raw - 0.904689820196f);
}

std::array<std::uint32_t, 3> getCell(const std::uint64_t path, const std::uint32_t level) {
    std::array<std::uint32_t, 3> cell{};
    for (std::uint32_t depth = 1; depth <= level; ++depth) {
        const auto bits = static_cast<std::uint32_t>(path >> getShift(depth) & 7u);
        cell = {cell[0] << 1 | bits >> 2, cell[1] << 1 | (bits >> 1 & 1u), cell[2] << 1 | (bits & 1u)};
    }
    return cell;
}

std::uint64_t getRootPath(const std::uint32_t octant, const std::uint32_t depth) {
    std::uint64_t path = std::uint64_t{octant} << getShift(1);
    for (std::uint32_t level = 0; level < depth; ++level)
        path |= std::uint64_t{octant ^ 7u} << getShift(level + 2);
    return path;
}

template <class T>
std::expected<void, Error> openNonEmpty(Buffer<T>& buffer, Device& device, const std::size_t count) {
    return buffer.open(device, std::max<std::size_t>(count, 1));
}

}

const Description& SparseVoxels::getDescription() const {
    return description;
}

SparseVoxels::Schedule SparseVoxels::getSchedule(const int iterations) {
    const double multiplier = static_cast<double>(iterations) / baseIterations;
    const auto scale = [multiplier](const double value) { return roundEven(value * multiplier); };
    return {
        .iterations = iterations,
        .adaptFrom = scale(1000),
        .adaptEvery = std::max(scale(1000), 1),
        .pruneUntil = scale(18000),
        .subdivideUntil = scale(15000),
        .subdivideAllUntil = 0,
        .distortionFrom = scale(10000),
        .variationFrom = 0,
        .variationUntil = scale(10000),
        .learningRateDecay = scale(19000),
        .multiplier = multiplier,
    };
}

SparseVoxels::Configuration SparseVoxels::getConfiguration(const Scenes::Dataset& dataset) {
    Configuration configuration{
        .outsideLevel = 0,
        .shDegreeStart = 0,
        .sampleThreshold = 0.5f,
        .subdivideAllUntil = 1000,
        .transmittanceConcentration = 0.1f,
        .transmittanceInside = 0.0f,
        .meanBackground = false,
        .background = dataset.background,
        .boundCenter = {},
        .boundRadius = dataset.kind == Scenes::Kind::Volume ? 0.5f : 1.5f,
    };
    if (dataset.kind != Scenes::Kind::Scene || dataset.train.empty())
        return configuration;
    configuration.outsideLevel = 5;
    configuration.shDegreeStart = 3;
    configuration.sampleThreshold = 1.0f;
    configuration.subdivideAllUntil = 0;
    configuration.transmittanceConcentration = 0.0f;
    configuration.transmittanceInside = 0.01f;
    configuration.meanBackground = true;
    configuration.background = {};
    std::vector<float3> positions;
    float3 center{};
    float3 lookAt{};
    float minDot = 1.0f;
    for (const Scenes::View& view : dataset.train) {
        positions.push_back(view.camera.getPosition());
        center = center + positions.back();
        lookAt = lookAt + getLookAt(view.camera);
        for (const Scenes::View& other : dataset.train)
            minDot = std::min(minDot, dot(getLookAt(view.camera), getLookAt(other.camera)));
    }
    const float count = static_cast<float>(positions.size());
    center = (1.0f / count) * center;
    std::vector<float> distances;
    for (const float3 position : positions)
        distances.push_back(getLength(position - center));
    if (minDot > 0.0f) {
        const float extent = 2.0f * std::ranges::max(distances);
        configuration.boundCenter = center + extent * ((1.0f / getLength(lookAt)) * lookAt);
        configuration.boundRadius = 0.8f * extent;
        return configuration;
    }
    std::ranges::sort(distances);
    const std::size_t middle = distances.size() / 2;
    configuration.boundCenter = center;
    configuration.boundRadius = distances.size() % 2 == 1 ? distances[middle] : 0.5f * (distances[middle - 1] + distances[middle]);
    return configuration;
}

SparseVoxels::Layout SparseVoxels::getDenseLayout(const std::uint32_t outsideLevel, const std::uint32_t levels) {
    const std::uint64_t denseCount = std::uint64_t{1} << (3 * (levels - 1));
    const int denseShift = getShift(outsideLevel + levels);
    Layout layout;
    for (std::uint32_t octant = 0; octant < 8; ++octant)
        for (std::uint64_t dense = 0; dense < denseCount; ++dense) {
            layout.paths.push_back(getRootPath(octant, outsideLevel) | dense << denseShift);
            layout.levels.push_back(outsideLevel + levels);
        }
    return layout;
}

SparseVoxels::Layout SparseVoxels::getShellLayout(const std::uint32_t shellLevel) {
    Layout layout;
    for (std::uint32_t octant = 0; octant < 8; ++octant)
        for (std::uint32_t child = 0; child < 8; ++child) {
            if (child == (octant ^ 7u))
                continue;
            layout.paths.push_back(getRootPath(octant, shellLevel - 1) | std::uint64_t{child} << getShift(shellLevel + 1));
            layout.levels.push_back(shellLevel + 1);
        }
    return layout;
}

void SparseVoxels::subdivide(Layout& layout, const std::vector<bool>& mask) {
    Layout next;
    for (std::size_t index = 0; index < layout.paths.size(); ++index) {
        if (mask[index])
            continue;
        next.paths.push_back(layout.paths[index]);
        next.levels.push_back(layout.levels[index]);
    }
    for (std::size_t index = 0; index < layout.paths.size(); ++index) {
        if (!mask[index])
            continue;
        const std::uint32_t level = layout.levels[index] + 1;
        for (std::uint64_t child = 0; child < 8; ++child) {
            next.paths.push_back(layout.paths[index] | child << getShift(level));
            next.levels.push_back(level);
        }
    }
    layout = std::move(next);
}

float SparseVoxels::getQuantile(std::vector<float> values, const double quantile) {
    if (values.empty())
        return 0.0f;
    std::ranges::sort(values);
    const double position = quantile * static_cast<double>(values.size() - 1);
    const auto low = static_cast<std::size_t>(std::floor(position));
    const std::size_t high = std::min(low + 1, values.size() - 1);
    const double fraction = position - static_cast<double>(low);
    return static_cast<float>(values[low] + fraction * (values[high] - values[low]));
}

std::expected<void, Error> SparseVoxels::open(Device& target, const Scenes::Dataset& source, const Settings& chosen) {
    close();
    device = &target;
    dataset = &source;
    settings = chosen;
    schedule = getSchedule(chosen.iterations);
    configuration = getConfiguration(source);
    schedule.subdivideAllUntil = roundEven(configuration.subdivideAllUntil * schedule.multiplier);
    random.seed(chosen.seed);
    shDegree = std::min({configuration.shDegreeStart, chosen.shDegree, maxShDegree});
    const float extent = 2.0f * configuration.boundRadius * static_cast<float>(1u << configuration.outsideLevel);
    scene = {configuration.boundCenter.x, configuration.boundCenter.y, configuration.boundCenter.z, extent};
    std::size_t outputPixels = 0;
    std::size_t rawPixels = 0;
    std::size_t tiles = 0;
    for (const auto* views : {&source.train, &source.validation, &source.test})
        for (const Scenes::View& view : *views) {
            const std::uint32_t width = getScaled(view.camera.width, maxSupersampling);
            const std::uint32_t height = getScaled(view.camera.height, maxSupersampling);
            outputPixels = std::max(outputPixels, std::size_t{view.camera.width} * view.camera.height);
            rawPixels = std::max(rawPixels, std::size_t{width} * height);
            tiles = std::max(tiles, std::size_t{getTiles(width)} * getTiles(height));
        }
    if (tiles >= (std::size_t{1} << 16))
        return fail(ErrorCode::InvalidArgument, "SVRaster keeps the tile in 16 bits of the sort key, and the views have more tiles");
    for (std::expected<void, Error> opened : {preparePipeline.open(target, SparseVoxelRasterizing::prepare),
                                              countPipeline.open(target, SparseVoxelRasterizing::countInstances),
                                              duplicatePipeline.open(target, SparseVoxelRasterizing::duplicate),
                                              clearRangesPipeline.open(target, SparseVoxelRasterizing::clearRanges),
                                              identifyRangesPipeline.open(target, SparseVoxelRasterizing::identifyRanges),
                                              rasterizePipeline.open(target, SparseVoxelRasterizing::rasterize),
                                              rasterizeBackwardPipeline.open(target, SparseVoxelRasterizing::rasterizeBackward),
                                              scatterPipeline.open(target, SparseVoxelRasterizing::scatterGradients),
                                              variationPipeline.open(target, SparseVoxelRasterizing::totalVariation),
                                              mergePipeline.open(target, SparseVoxelRasterizing::mergeStatistics),
                                              sampleRatePipeline.open(target, SparseVoxelRasterizing::measureSampleRates),
                                              resampleTargetPipeline.open(target, SparseVoxelImaging::resampleTarget),
                                              sumRawPipeline.open(target, SparseVoxelImaging::sumRaw),
                                              resamplePipeline.open(target, SparseVoxelImaging::resample),
                                              ssimRowsPipeline.open(target, SparseVoxelImaging::ssimRows),
                                              ssimColumnsPipeline.open(target, SparseVoxelImaging::ssimColumns),
                                              ssimGradientRowsPipeline.open(target, SparseVoxelImaging::ssimGradientRows),
                                              ssimGradientColumnsPipeline.open(target, SparseVoxelImaging::ssimGradientColumns),
                                              resampleBackwardPipeline.open(target, SparseVoxelImaging::resampleBackward),
                                              sumGradientsPipeline.open(target, SparseVoxelImaging::sumGradients),
                                              finishGradientsPipeline.open(target, SparseVoxelImaging::finishGradients),
                                              fillPipeline.open(target, SparseVoxelEditing::fill),
                                              cornerKeysPipeline.open(target, SparseVoxelEditing::cornerKeys),
                                              markUniquePipeline.open(target, SparseVoxelEditing::markUnique),
                                              countUniquePipeline.open(target, SparseVoxelEditing::countUnique),
                                              linkCornersPipeline.open(target, SparseVoxelEditing::linkCorners),
                                              gatherCornersPipeline.open(target, SparseVoxelEditing::gatherCorners),
                                              adam.open(target, adamSettings),
                                              openNonEmpty(ranges, target, tiles),
                                              openNonEmpty(tileLast, target, tiles),
                                              openNonEmpty(raw, target, rawPixels * 3),
                                              openNonEmpty(transmittance, target, rawPixels),
                                              openNonEmpty(distortion, target, rawPixels),
                                              openNonEmpty(contributors, target, rawPixels),
                                              openNonEmpty(rawGradients, target, rawPixels * 3),
                                              openNonEmpty(transmittanceGradients, target, rawPixels),
                                              openNonEmpty(targetResampled, target, rawPixels * 3),
                                              openNonEmpty(output, target, outputPixels * 3),
                                              openNonEmpty(outputGradients, target, outputPixels * 3),
                                              openNonEmpty(rows, target, outputPixels * 3 * momentPlanes),
                                              openNonEmpty(partials, target, outputPixels * 3 * partialPlanes),
                                              sums.open(target, sumCount),
                                              sumsReadback.open(target, sumCount),
                                              instanceCounts.open(target, 2),
                                              instanceReadback.open(target, 2),
                                              openNonEmpty(trainCameras, target, source.train.size())})
        if (!opened)
            return opened;
    std::vector<SparseVoxelLayout::Camera> cameras;
    for (const Scenes::View& view : source.train)
        cameras.push_back(toCamera(view.camera, view.camera.width, view.camera.height));
    if (std::expected<void, Error> uploaded = trainCameras.upload(cameras); !uploaded)
        return uploaded;
    std::expected<Layout, Error> initial = initializeLayout();
    if (!initial)
        return std::unexpected(std::move(initial.error()));
    if (initial->paths.empty())
        return fail(ErrorCode::InvalidState, "no voxel of the initial octree is in a train view");
    return openVoxels(*initial);
}

void SparseVoxels::close() {
    *this = SparseVoxels();
}

std::expected<void, Error> SparseVoxels::submit(CommandList&& list) {
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device->wait(*token);
}

void SparseVoxels::recordFill(CommandList& list, const std::uint64_t address, const std::size_t count, const uint value) const {
    const std::uint32_t threads = getThreads(count);
    list.dispatch(fillPipeline, {threads}, SparseVoxelLayout::FillArguments{Ptr<uint>(address), static_cast<uint>(count), threads, value, 0});
}

std::expected<void, Error> SparseVoxels::reserveSorting(const std::size_t count) {
    if (count > sortCapacity) {
        if (std::expected<void, Error> opened = sort.open(*device, count); !opened)
            return opened;
        sortCapacity = count;
    }
    if (count > scanCapacity) {
        if (std::expected<void, Error> opened = scan.open(*device, count); !opened)
            return opened;
        scanCapacity = count;
    }
    return {};
}

std::expected<std::vector<float>, Error> SparseVoxels::measureSampleRates(const Layout& candidates) {
    const auto count = static_cast<std::uint32_t>(candidates.paths.size());
    Buffer<std::uint64_t> candidatePaths;
    Buffer<uint> candidateLevels;
    Buffer<float> rates;
    for (std::expected<void, Error> opened : {candidatePaths.open(*device, count), candidateLevels.open(*device, count), rates.open(*device, count)})
        if (!opened)
            return std::unexpected(std::move(opened.error()));
    for (std::expected<void, Error> uploaded : {candidatePaths.upload(candidates.paths), candidateLevels.upload(candidates.levels)})
        if (!uploaded)
            return std::unexpected(std::move(uploaded.error()));
    const SparseVoxelLayout::Voxels voxels{.paths = Ptr<uint2>(candidatePaths.getPtr().getAddress()),
                                           .levels = candidateLevels.getPtr(),
                                           .scene = scene,
                                           .count = count,
                                           .threads = getThreads(count)};
    CommandList list(*device);
    list.dispatch(
        sampleRatePipeline, {voxels.threads},
        SparseVoxelLayout::SampleRateArguments{voxels, trainCameras.getPtr(), rates.getPtr(), static_cast<uint>(dataset->train.size()), nearDistance});
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::vector<float> values(count);
    if (std::expected<void, Error> downloaded = rates.download(values); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    return values;
}

std::expected<SparseVoxels::Layout, Error> SparseVoxels::initializeLayout() {
    const auto keepVisible = [](Layout& candidates, std::vector<float>& rates) {
        std::size_t kept = 0;
        for (std::size_t index = 0; index < rates.size(); ++index) {
            if (rates[index] <= 0.0f)
                continue;
            candidates.paths[kept] = candidates.paths[index];
            candidates.levels[kept] = candidates.levels[index];
            rates[kept] = rates[index];
            ++kept;
        }
        candidates.paths.resize(kept);
        candidates.levels.resize(kept);
        rates.resize(kept);
    };
    Layout inside = getDenseLayout(configuration.outsideLevel, insideLevels);
    std::expected<std::vector<float>, Error> insideRates = measureSampleRates(inside);
    if (!insideRates)
        return std::unexpected(std::move(insideRates.error()));
    keepVisible(inside, *insideRates);
    if (configuration.outsideLevel == 0)
        return inside;
    const double minCount = static_cast<double>(inside.paths.size()) * outsideRatio;
    const std::uint32_t maxLevel = configuration.outsideLevel + insideLevels;
    Layout outside;
    for (std::uint32_t level = 1; level <= configuration.outsideLevel; ++level) {
        Layout shell = getShellLayout(level);
        outside.paths.insert(outside.paths.end(), shell.paths.begin(), shell.paths.end());
        outside.levels.insert(outside.levels.end(), shell.levels.begin(), shell.levels.end());
    }
    while (!outside.paths.empty()) {
        std::expected<std::vector<float>, Error> rates = measureSampleRates(outside);
        if (!rates)
            return std::unexpected(std::move(rates.error()));
        keepVisible(outside, *rates);
        const std::size_t count = outside.paths.size();
        for (std::size_t index = 0; index < count; ++index)
            if (outside.levels[index] >= maxLevel)
                (*rates)[index] = 0.0f;
        const double needed = std::floor((minCount - static_cast<double>(count)) / 7.0);
        const int remaining = std::min(static_cast<int>(count), roundEven(needed));
        if (remaining <= 0)
            break;
        std::vector<float> ranks(count);
        for (std::size_t index = 0; index < count; ++index)
            ranks[index] = outside.levels[index] < maxLevels ? (*rates)[index] : 0.0f;
        std::vector<float> sorted = ranks;
        std::ranges::sort(sorted);
        const float cut = sorted[count - static_cast<std::size_t>(remaining)];
        std::vector<bool> mask(count);
        for (std::size_t index = 0; index < count; ++index) {
            mask[index] = ranks[index] >= cut && outside.levels[index] < maxLevels && outside.levels[index] < maxLevel;
            if (!mask[index])
                (*rates)[index] = 0.0f;
        }
        const float quantile = getQuantile(*rates, outsideQuantile);
        bool any = false;
        for (std::size_t index = 0; index < count; ++index) {
            mask[index] = mask[index] && (*rates)[index] >= quantile;
            any = any || mask[index];
        }
        if (!any)
            break;
        subdivide(outside, mask);
    }
    std::expected<std::vector<float>, Error> rates = measureSampleRates(outside);
    if (!rates)
        return std::unexpected(std::move(rates.error()));
    keepVisible(outside, *rates);
    outside.paths.insert(outside.paths.end(), inside.paths.begin(), inside.paths.end());
    outside.levels.insert(outside.levels.end(), inside.levels.begin(), inside.levels.end());
    return outside;
}

std::expected<void, Error> SparseVoxels::openVoxels(const Layout& initial) {
    layout = initial;
    voxelCount = static_cast<std::uint32_t>(initial.paths.size());
    Buffer<float> cornerValues;
    for (std::expected<void, Error> opened : {paths.open(*device, voxelCount), levels.open(*device, voxelCount), sh0.open(*device, std::size_t{voxelCount} * 3),
                                              shRest.open(*device, std::size_t{voxelCount} * shRestCount * 3), priorities.open(*device, voxelCount),
                                              cornerValues.open(*device, std::size_t{voxelCount} * 8)})
        if (!opened)
            return opened;
    for (std::expected<void, Error> uploaded : {paths.upload(layout.paths), levels.upload(layout.levels)})
        if (!uploaded)
            return uploaded;
    CommandList list(*device);
    recordFill(list, sh0.getPtr().getAddress(), sh0.getSize(), 0);
    recordFill(list, shRest.getPtr().getAddress(), shRest.getSize(), 0);
    recordFill(list, priorities.getPtr().getAddress(), priorities.getSize(), 0);
    recordFill(list, cornerValues.getPtr().getAddress(), cornerValues.getSize(), std::bit_cast<uint>(initialDensity));
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    if (std::expected<void, Error> linked = linkGrid(cornerValues); !linked)
        return linked;
    return openParameters();
}

SparseVoxelLayout::Voxels SparseVoxels::getVoxels() const {
    return {
        .paths = Ptr<uint2>(paths.getPtr().getAddress()),
        .levels = levels.getPtr(),
        .corners = corners.getPtr(),
        .densities = densities.getPtr(),
        .sh0 = sh0.getPtr(),
        .shRest = shRest.getPtr(),
        .scene = scene,
        .count = voxelCount,
        .threads = getThreads(voxelCount),
        .shDegree = shDegree,
    };
}

std::expected<void, Error> SparseVoxels::linkGrid(const Buffer<float>& cornerValues) {
    const std::uint32_t count = voxelCount * 8;
    const std::uint32_t threads = getThreads(count);
    Buffer<std::uint64_t> cornerKeys;
    Buffer<uint> cornerIndices;
    Buffer<uint> flags;
    Buffer<uint> ranks;
    Buffer<uint> uniqueCount;
    Readback<uint> uniqueReadback;
    for (std::expected<void, Error> opened :
         {cornerKeys.open(*device, count), cornerIndices.open(*device, count), flags.open(*device, count), ranks.open(*device, count),
          uniqueCount.open(*device, 1), uniqueReadback.open(*device, 1), corners.open(*device, count), reserveSorting(count)})
        if (!opened)
            return opened;
    const auto getArguments = [&] {
        return SparseVoxelLayout::TopologyArguments{.voxels = getVoxels(),
                                                    .keys = Ptr<uint2>(cornerKeys.getPtr().getAddress()),
                                                    .values = cornerIndices.getPtr(),
                                                    .flags = flags.getPtr(),
                                                    .ranks = ranks.getPtr(),
                                                    .gridCount = uniqueCount.getPtr(),
                                                    .cornerValues = cornerValues.getPtr(),
                                                    .count = count,
                                                    .threads = threads};
    };
    CommandList list(*device);
    list.dispatch(cornerKeysPipeline, {threads}, getArguments());
    if (std::expected<void, Error> sorted = sort.record(list, cornerKeys.getPtr(), cornerIndices.getPtr(), count, gridKeyBits); !sorted)
        return sorted;
    list.dispatch(markUniquePipeline, {threads}, getArguments());
    if (std::expected<void, Error> scanned = scan.record(list, flags.getPtr(), ranks.getPtr(), count); !scanned)
        return scanned;
    list.dispatch(countUniquePipeline, {1}, getArguments());
    list.download(uniqueCount, uniqueReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    std::expected<std::span<const uint>, Error> unique = uniqueReadback.read();
    if (!unique)
        return std::unexpected(std::move(unique.error()));
    gridCount = unique->front();
    if (std::expected<void, Error> opened = densities.open(*device, gridCount); !opened)
        return opened;
    CommandList link(*device);
    link.dispatch(linkCornersPipeline, {threads}, getArguments());
    return submit(std::move(link));
}

std::expected<void, Error> SparseVoxels::openParameters() {
    const std::size_t count = voxelCount;
    for (std::expected<void, Error> opened : {densityGradients.open(*device, gridCount),
                                              densityMoments[0].open(*device, gridCount),
                                              densityMoments[1].open(*device, gridCount),
                                              sh0Gradients.open(*device, count * 3),
                                              sh0Moments[0].open(*device, count * 3),
                                              sh0Moments[1].open(*device, count * 3),
                                              shRestGradients.open(*device, count * shRestCount * 3),
                                              shRestMoments[0].open(*device, count * shRestCount * 3),
                                              shRestMoments[1].open(*device, count * shRestCount * 3),
                                              centers.open(*device, count),
                                              geometry.open(*device, count * 8),
                                              colors.open(*device, count * 3),
                                              boxes.open(*device, count),
                                              quadrants.open(*device, count),
                                              duplicates.open(*device, count),
                                              offsets.open(*device, count),
                                              geometryGradients.open(*device, count * 8),
                                              colorGradients.open(*device, count * 3),
                                              cameraWeights.open(*device, count),
                                              maxWeights.open(*device, count),
                                              intervals.open(*device, count),
                                              reserveSorting(count)})
        if (!opened)
            return opened;
    CommandList list(*device);
    for (const auto* moments : {&densityMoments, &sh0Moments, &shRestMoments})
        for (const Buffer<float>& moment : *moments)
            recordFill(list, moment.getPtr().getAddress(), moment.getSize(), 0);
    optimizerStep = 0;
    return submit(std::move(list));
}

SparseVoxels::Frame SparseVoxels::getFrame(const Scenes::Camera& camera, const double supersampling) const {
    const std::uint32_t width = getScaled(camera.width, supersampling);
    const std::uint32_t height = getScaled(camera.height, supersampling);
    return {toCamera(camera, width, height), width, height};
}

SparseVoxelLayout::RasterArguments SparseVoxels::getRasterArguments(const Frame& frame, const Pass pass, const std::uint32_t instances,
                                                                    const Regularizers regularizers) const {
    const float pixels = static_cast<float>(frame.width) * static_cast<float>(frame.height);
    const float3 background = configuration.meanBackground ? float3{} : configuration.background;
    return {
        .camera = frame.camera,
        .voxels = getVoxels(),
        .background = {background.x, background.y, background.z, 0.0f},
        .centers = centers.getPtr(),
        .geometry = geometry.getPtr(),
        .colors = colors.getPtr(),
        .boxes = Ptr<uint2>(boxes.getPtr().getAddress()),
        .quadrants = quadrants.getPtr(),
        .duplicates = duplicates.getPtr(),
        .offsets = offsets.getPtr(),
        .instanceCounts = instanceCounts.getPtr(),
        .keys = Ptr<uint2>(keys ? keys.getPtr().getAddress() : 0),
        .values = values ? values.getPtr() : Ptr<uint>(),
        .ranges = Ptr<uint2>(ranges.getPtr().getAddress()),
        .tileLast = tileLast.getPtr(),
        .image = raw.getPtr(),
        .transmittance = transmittance.getPtr(),
        .distortion = distortion.getPtr(),
        .contributors = contributors.getPtr(),
        .maxWeights = cameraWeights.getPtr(),
        .imageGradient = Ptr<float>(rawGradients.getPtr().getAddress()),
        .transmittanceGradient = transmittanceGradients.getPtr(),
        .target = targetResampled.getPtr(),
        .geometryGradient = geometryGradients.getPtr(),
        .colorGradient = colorGradients.getPtr(),
        .priorities = priorities.getPtr(),
        .densityGradient = densityGradients.getPtr(),
        .sh0Gradient = sh0Gradients.getPtr(),
        .shRestGradient = shRestGradients.getPtr(),
        .instanceCapacity = static_cast<uint>(keys.getSize()),
        .trackWeights = pass == Pass::Weigh ? 1u : 0u,
        .computeColors = pass == Pass::Weigh ? 0u : 1u,
        .distortionWeight = regularizers.distortion ? distortionWeight / pixels : 0.0f,
        .concentrationWeight = regularizers.colorConcentration ? colorConcentration / pixels : 0.0f,
        .variationWeight = variationWeight,
        .instanceThreads = getThreads(instances),
        .padding = 0,
        .losses = sums.getPtr() + rasterLossSlot,
    };
}

std::expected<std::uint32_t, Error> SparseVoxels::prepare(const Frame& frame, const Pass pass) {
    const SparseVoxelLayout::RasterArguments arguments = getRasterArguments(frame, pass, 0, {});
    CommandList list(*device);
    if (pass == Pass::Weigh)
        recordFill(list, cameraWeights.getPtr().getAddress(), voxelCount, 0);
    list.dispatch(preparePipeline, {arguments.voxels.threads}, arguments);
    if (std::expected<void, Error> scanned = scan.record(list, duplicates.getPtr(), offsets.getPtr(), voxelCount); !scanned)
        return std::unexpected(std::move(scanned.error()));
    list.dispatch(countPipeline, {1}, arguments);
    list.download(instanceCounts, instanceReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::expected<std::span<const uint>, Error> counts = instanceReadback.read();
    if (!counts)
        return std::unexpected(std::move(counts.error()));
    const uint instances = (*counts)[1];
    if (instances <= keys.getSize())
        return instances;
    const std::size_t capacity = std::size_t{instances} + instances / 2;
    for (std::expected<void, Error> opened : {keys.open(*device, capacity), values.open(*device, capacity), reserveSorting(capacity)})
        if (!opened)
            return std::unexpected(std::move(opened.error()));
    return instances;
}

std::expected<void, Error> SparseVoxels::recordRaster(CommandList& list, const Frame& frame, const Pass pass, const std::uint32_t instances,
                                                      const Regularizers regularizers) {
    const SparseVoxelLayout::RasterArguments arguments = getRasterArguments(frame, pass, instances, regularizers);
    recordFill(list, sums.getPtr().getAddress(), sumCount, 0);
    const std::uint32_t tiles = frame.camera.tilesX * frame.camera.tilesY;
    list.dispatch(clearRangesPipeline, {tiles}, arguments);
    if (instances > 0) {
        list.dispatch(duplicatePipeline, {arguments.voxels.threads}, arguments);
        const std::uint32_t keyBits = orderBits + std::max<std::uint32_t>(std::bit_width(tiles - 1), 1);
        if (std::expected<void, Error> sorted = sort.record(list, keys.getPtr(), values.getPtr(), instances, keyBits); !sorted)
            return sorted;
        list.dispatch(identifyRangesPipeline, {arguments.instanceThreads}, arguments);
    }
    list.dispatch(rasterizePipeline, {frame.camera.tilesX * tileSize, frame.camera.tilesY * tileSize}, arguments);
    return {};
}

SparseVoxelLayout::ImageArguments SparseVoxels::getImageArguments(const Frame& frame, const Scenes::Camera& camera, const Ptr<uint> target) const {
    return {
        .raw = raw.getPtr(),
        .transmittance = transmittance.getPtr(),
        .target = target,
        .output = output.getPtr(),
        .targetResampled = targetResampled.getPtr(),
        .sums = sums.getPtr(),
        .outputGradient = outputGradients.getPtr(),
        .rawGradient = rawGradients.getPtr(),
        .transmittanceGradient = transmittanceGradients.getPtr(),
        .rows = rows.getPtr(),
        .partials = partials.getPtr(),
        .rawWidth = frame.width,
        .rawHeight = frame.height,
        .width = camera.width,
        .height = camera.height,
        .meanBackground = configuration.meanBackground ? 1u : 0u,
        .ssimWeight = ssimWeight,
        .concentrationWeight = configuration.transmittanceConcentration,
        .insideWeight = configuration.transmittanceInside,
    };
}

void SparseVoxels::recordImage(CommandList& list, const Frame& frame, const Scenes::Camera& camera, const Ptr<uint> target, const bool training) {
    const SparseVoxelLayout::ImageArguments arguments = getImageArguments(frame, camera, target);
    const DispatchSize rawSize{frame.width, frame.height};
    const DispatchSize outputSize{camera.width, camera.height};
    list.dispatch(sumRawPipeline, rawSize, arguments);
    list.dispatch(resamplePipeline, outputSize, arguments);
    if (!training)
        return;
    list.dispatch(ssimRowsPipeline, outputSize, arguments);
    list.dispatch(ssimColumnsPipeline, outputSize, arguments);
    list.dispatch(ssimGradientRowsPipeline, outputSize, arguments);
    list.dispatch(ssimGradientColumnsPipeline, outputSize, arguments);
    recordFill(list, rawGradients.getPtr().getAddress(), std::size_t{frame.width} * frame.height * 3, 0);
    list.dispatch(resampleBackwardPipeline, outputSize, arguments);
    list.dispatch(sumGradientsPipeline, rawSize, arguments);
    list.dispatch(finishGradientsPipeline, rawSize, arguments);
}

void SparseVoxels::recordOptimizer(CommandList& list) {
    const double decay = iteration > schedule.learningRateDecay ? rateDecay : 1.0;
    const double scale = settings.learningRateScale * decay / schedule.multiplier;
    const auto group = [&](const Buffer<float>& parameters, const std::uint64_t gradients, const std::array<Buffer<float>, 2>& moments, const double rate) {
        return Training::AdamGroup{parameters.getPtr(),
                                   Ptr<float>(gradients),
                                   moments[0].getPtr(),
                                   moments[1].getPtr(),
                                   static_cast<std::uint32_t>(parameters.getSize()),
                                   static_cast<float>(rate * scale)};
    };
    ++optimizerStep;
    adam.record(list, group(densities, densityGradients.getPtr().getAddress(), densityMoments, geometryRate), optimizerStep);
    adam.record(list, group(sh0, sh0Gradients.getPtr().getAddress(), sh0Moments, sh0Rate), optimizerStep);
    adam.record(list, group(shRest, shRestGradients.getPtr().getAddress(), shRestMoments, shRestRate), optimizerStep);
}

std::expected<double, Error> SparseVoxels::computeGradients(const Target& target, const double supersampling, const Regularizers regularizers,
                                                            const bool update) {
    const Scenes::Camera& camera = target.view->camera;
    if (camera.width <= 2 * ssimBorder || camera.height <= 2 * ssimBorder)
        return fail(ErrorCode::InvalidArgument, "the SSIM of SVRaster needs views larger than its 11 pixel window");
    const Frame frame = getFrame(camera, supersampling);
    std::expected<std::uint32_t, Error> instances = prepare(frame, Pass::Train);
    if (!instances)
        return std::unexpected(std::move(instances.error()));
    const SparseVoxelLayout::RasterArguments arguments = getRasterArguments(frame, Pass::Train, *instances, regularizers);
    CommandList list(*device);
    recordFill(list, densityGradients.getPtr().getAddress(), gridCount, 0);
    recordFill(list, geometryGradients.getPtr().getAddress(), std::size_t{voxelCount} * 8, 0);
    recordFill(list, colorGradients.getPtr().getAddress(), std::size_t{voxelCount} * 3, 0);
    list.dispatch(resampleTargetPipeline, {frame.width, frame.height}, getImageArguments(frame, camera, target.image));
    if (std::expected<void, Error> rasterized = recordRaster(list, frame, Pass::Train, *instances, regularizers); !rasterized)
        return std::unexpected(std::move(rasterized.error()));
    recordImage(list, frame, camera, target.image, true);
    list.dispatch(rasterizeBackwardPipeline, {frame.camera.tilesX * tileSize, frame.camera.tilesY * tileSize}, arguments);
    list.dispatch(scatterPipeline, {arguments.voxels.threads}, arguments);
    if (update && iteration >= schedule.variationFrom && iteration <= schedule.variationUntil)
        list.dispatch(variationPipeline, {arguments.voxels.threads}, arguments);
    if (update)
        recordOptimizer(list);
    list.download(sums, sumsReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::expected<std::span<const Atomic<float>>, Error> values = sumsReadback.read();
    if (!values)
        return std::unexpected(std::move(values.error()));
    const double count = 3.0 * (camera.width - 2.0 * ssimBorder) * (camera.height - 2.0 * ssimBorder);
    double loss = (*values)[6].value + ssimWeight * (1.0 - (*values)[7].value / count);
    for (std::size_t slot = 8; slot < sumCount; ++slot)
        loss += (*values)[slot].value;
    return loss;
}

std::expected<double, Error> SparseVoxels::step(const Target& target, Training::Loss&) {
    ++iteration;
    if (iteration % shDegreeEvery == 0)
        shDegree = std::min({shDegree + 1, settings.shDegree, maxShDegree});
    double supersampling = 1.0;
    if (iteration > supersamplingFrom)
        supersampling = std::uniform_real_distribution<double>(1.0, maxSupersampling)(random);
    const Regularizers regularizers{.distortion = iteration >= schedule.distortionFrom, .colorConcentration = true};
    std::expected<double, Error> loss = computeGradients(target, supersampling, regularizers, true);
    if (!loss)
        return loss;
    const bool adaptive = iteration % schedule.adaptEvery == 0 && iteration >= schedule.adaptFrom && iteration <= schedule.iterations - adaptMargin;
    const bool pruning = adaptive && iteration <= schedule.pruneUntil;
    const bool subdividing = adaptive && iteration <= schedule.subdivideUntil && voxelCount < maxVoxels;
    if (pruning || subdividing)
        if (std::expected<void, Error> adapted = adapt(pruning, subdividing); !adapted)
            return std::unexpected(std::move(adapted.error()));
    return loss;
}

std::expected<double, Error> SparseVoxels::computeLoss(const Target& target, const double supersampling, const Regularizers regularizers) {
    return computeGradients(target, supersampling, regularizers, false);
}

std::expected<SparseVoxels::Fields, Error> SparseVoxels::readParameters() const {
    Fields fields{std::vector<float>(densities.getSize()), std::vector<float>(sh0.getSize()), std::vector<float>(shRest.getSize())};
    for (std::expected<void, Error> downloaded : {densities.download(fields.densities), sh0.download(fields.sh0), shRest.download(fields.shRest)})
        if (!downloaded)
            return std::unexpected(std::move(downloaded.error()));
    return fields;
}

SparseVoxels::VoxelBox SparseVoxels::getVoxelBox(const std::size_t voxel) const {
    const float size = scene.w * std::exp2(-static_cast<float>(layout.levels[voxel]));
    const std::array<std::uint32_t, 3> cell = getCell(layout.paths[voxel], layout.levels[voxel]);
    const std::array<float, 3> sceneLower{scene.x - 0.5f * scene.w, scene.y - 0.5f * scene.w, scene.z - 0.5f * scene.w};
    VoxelBox box{.size = size};
    for (std::size_t axis = 0; axis < 3; ++axis)
        box.lower[axis] = sceneLower[axis] + static_cast<float>(cell[axis]) * size;
    return box;
}

std::expected<std::optional<TrainedVolume>, Error> SparseVoxels::readVolume() {
    if (!device || voxelCount == 0)
        return std::nullopt;
    std::expected<Fields, Error> fields = readParameters();
    if (!fields)
        return std::unexpected(std::move(fields.error()));
    std::vector<uint> cornerPoints(corners.getSize());
    if (std::expected<void, Error> downloaded = corners.download(cornerPoints); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    const std::array<float, 3> center{configuration.boundCenter.x, configuration.boundCenter.y, configuration.boundCenter.z};
    const float minimumIntegral = -std::log(1.0f - volumeAlpha);
    std::array<float, 3> lower{center[0] + configuration.boundRadius, center[1] + configuration.boundRadius, center[2] + configuration.boundRadius};
    std::array<float, 3> upper{center[0] - configuration.boundRadius, center[1] - configuration.boundRadius, center[2] - configuration.boundRadius};
    for (std::size_t voxel = 0; voxel < voxelCount; ++voxel) {
        float largest = 0.0f;
        for (std::size_t corner = 0; corner < 8; ++corner)
            largest = std::max(largest, fields->densities[cornerPoints[voxel * 8 + corner]]);
        const VoxelBox box = getVoxelBox(voxel);
        if (stepScale * activateDensity(largest) * box.size < minimumIntegral)
            continue;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            lower[axis] = std::min(lower[axis], box.lower[axis]);
            upper[axis] = std::max(upper[axis], box.lower[axis] + box.size);
        }
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
        lower[axis] = std::max(lower[axis], center[axis] - configuration.boundRadius);
        upper[axis] = std::min(upper[axis], center[axis] + configuration.boundRadius);
    }
    if (lower[0] >= upper[0] || lower[1] >= upper[1] || lower[2] >= upper[2])
        return fail(ErrorCode::InvalidState, "the voxels hold no density yet");
    const float cellSize = std::max({upper[0] - lower[0], upper[1] - lower[1], upper[2] - lower[2]}) / static_cast<float>(volumeCells);
    TrainedVolume volume;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        volume.resolution[axis] = std::max(1u, static_cast<std::uint32_t>(std::ceil((upper[axis] - lower[axis]) / cellSize)));
        upper[axis] = lower[axis] + static_cast<float>(volume.resolution[axis]) * cellSize;
    }
    volume.lower = {lower[0], lower[1], lower[2]};
    volume.upper = {upper[0], upper[1], upper[2]};
    const std::size_t cellCount = std::size_t{volume.resolution[0]} * volume.resolution[1] * volume.resolution[2];
    volume.densities.resize(cellCount);
    volume.colors.resize(cellCount * 3);
    for (std::size_t voxel = 0; voxel < voxelCount; ++voxel) {
        const VoxelBox box = getVoxelBox(voxel);
        std::array<std::uint32_t, 3> first{};
        std::array<std::uint32_t, 3> last{};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const auto toCell = [&](const float position) {
                return static_cast<std::uint32_t>(std::clamp(std::ceil((position - lower[axis]) / cellSize - 0.5f), 0.0f, static_cast<float>(volume.resolution[axis])));
            };
            first[axis] = toCell(box.lower[axis]);
            last[axis] = toCell(box.lower[axis] + box.size);
        }
        if (first[0] >= last[0] || first[1] >= last[1] || first[2] >= last[2])
            continue;
        std::array<float, 8> raws{};
        for (std::size_t corner = 0; corner < 8; ++corner)
            raws[corner] = fields->densities[cornerPoints[voxel * 8 + corner]];
        std::array<float, 3> color{};
        for (std::size_t channel = 0; channel < 3; ++channel)
            color[channel] = std::max(shC0 * fields->sh0[voxel * 3 + channel] + 0.5f, 0.0f);
        const auto getLocal = [&](const std::size_t axis, const std::uint32_t index) {
            return (lower[axis] + (static_cast<float>(index) + 0.5f) * cellSize - box.lower[axis]) / box.size;
        };
        for (std::uint32_t z = first[2]; z < last[2]; ++z)
            for (std::uint32_t y = first[1]; y < last[1]; ++y)
                for (std::uint32_t x = first[0]; x < last[0]; ++x) {
                    const std::array<float, 3> local{getLocal(0, x), getLocal(1, y), getLocal(2, z)};
                    float raw = 0.0f;
                    for (std::uint32_t corner = 0; corner < 8; ++corner) {
                        const float wx = (corner >> 2) != 0 ? local[0] : 1.0f - local[0];
                        const float wy = (corner >> 1 & 1u) != 0 ? local[1] : 1.0f - local[1];
                        const float wz = (corner & 1u) != 0 ? local[2] : 1.0f - local[2];
                        raw += wx * wy * wz * raws[corner];
                    }
                    const std::size_t cell = (std::size_t{z} * volume.resolution[1] + y) * volume.resolution[0] + x;
                    volume.densities[cell] = stepScale * activateDensity(raw);
                    std::ranges::copy(color, volume.colors.begin() + static_cast<std::ptrdiff_t>(cell * 3));
                }
    }
    return volume;
}

std::expected<SparseVoxels::Fields, Error> SparseVoxels::readGradients() const {
    std::vector<Atomic<float>> densityValues(densityGradients.getSize());
    Fields fields{{}, std::vector<float>(sh0Gradients.getSize()), std::vector<float>(shRestGradients.getSize())};
    for (std::expected<void, Error> downloaded :
         {densityGradients.download(densityValues), sh0Gradients.download(fields.sh0), shRestGradients.download(fields.shRest)})
        if (!downloaded)
            return std::unexpected(std::move(downloaded.error()));
    for (const Atomic<float> value : densityValues)
        fields.densities.push_back(value.value);
    return fields;
}

std::expected<void, Error> SparseVoxels::writeParameters(const Fields& fields) {
    if (fields.densities.size() != densities.getSize() || fields.sh0.size() != sh0.getSize() || fields.shRest.size() != shRest.getSize())
        return fail(ErrorCode::InvalidArgument, "the fields do not match the voxels");
    for (std::expected<void, Error> uploaded : {densities.upload(fields.densities), sh0.upload(fields.sh0), shRest.upload(fields.shRest)})
        if (!uploaded)
            return uploaded;
    return {};
}

std::expected<void, Error> SparseVoxels::weighViews() {
    CommandList clear(*device);
    recordFill(clear, maxWeights.getPtr().getAddress(), voxelCount, 0);
    recordFill(clear, intervals.getPtr().getAddress(), voxelCount, std::bit_cast<uint>(noInterval));
    if (std::expected<void, Error> submitted = submit(std::move(clear)); !submitted)
        return submitted;
    for (const Scenes::View& view : dataset->train) {
        const Frame frame = getFrame(view.camera, evaluationSupersampling);
        std::expected<std::uint32_t, Error> instances = prepare(frame, Pass::Weigh);
        if (!instances)
            return std::unexpected(std::move(instances.error()));
        const float3 position = view.camera.getPosition();
        const float3 lookAt = getLookAt(view.camera);
        CommandList list(*device);
        if (std::expected<void, Error> rasterized = recordRaster(list, frame, Pass::Weigh, *instances, {}); !rasterized)
            return rasterized;
        list.dispatch(mergePipeline, {getThreads(voxelCount)},
                      SparseVoxelLayout::StatisticsArguments{getVoxels(),
                                                             {position.x, position.y, position.z, 0.0f},
                                                             {lookAt.x, lookAt.y, lookAt.z, 1.0f / view.camera.intrinsics.x},
                                                             centers.getPtr(),
                                                             Ptr<uint>(cameraWeights.getPtr().getAddress()),
                                                             maxWeights.getPtr(),
                                                             intervals.getPtr()});
        if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
            return submitted;
    }
    return {};
}

std::expected<void, Error> SparseVoxels::adapt(const bool pruning, const bool subdividing) {
    if (std::expected<void, Error> weighed = weighViews(); !weighed)
        return weighed;
    const std::size_t count = voxelCount;
    std::vector<uint> weightBits(count);
    std::vector<float> minIntervals(count);
    std::vector<Atomic<float>> priorityValues(count);
    for (std::expected<void, Error> downloaded : {maxWeights.download(weightBits), intervals.download(minIntervals), priorities.download(priorityValues)})
        if (!downloaded)
            return downloaded;
    std::vector<std::uint32_t> kept;
    if (pruning) {
        const double progress =
            std::clamp(static_cast<double>(iteration - schedule.adaptFrom) / std::max(schedule.pruneUntil - schedule.adaptFrom, 1), 0.0, 1.0);
        const auto threshold = static_cast<float>(pruneStart + progress * (pruneEnd - pruneStart));
        for (std::uint32_t index = 0; index < count; ++index)
            if (std::bit_cast<float>(weightBits[index]) >= threshold)
                kept.push_back(index);
    }
    if (kept.empty()) {
        kept.resize(count);
        std::iota(kept.begin(), kept.end(), 0u);
    }
    std::vector<bool> split(kept.size(), false);
    if (subdividing) {
        std::vector<float> ranks(kept.size());
        std::vector<bool> valid(kept.size());
        for (std::size_t index = 0; index < kept.size(); ++index) {
            const std::uint32_t voxel = kept[index];
            const float size = scene.w * std::exp2(-static_cast<float>(layout.levels[voxel]));
            valid[index] = size * 0.5f > minIntervals[voxel] * configuration.sampleThreshold && layout.levels[voxel] < maxLevels;
            ranks[index] = valid[index] ? priorityValues[voxel].value : 0.0f;
        }
        const float threshold = iteration <= schedule.subdivideAllUntil ? -1.0f : getQuantile(ranks, subdivideQuantile);
        std::vector<float> chosen;
        for (std::size_t index = 0; index < kept.size(); ++index) {
            split[index] = valid[index] && ranks[index] > threshold;
            if (split[index])
                chosen.push_back(ranks[index]);
        }
        const auto maxSplits = static_cast<std::int64_t>(roundEven((static_cast<double>(maxVoxels) - static_cast<double>(kept.size())) / 7.0));
        const auto splits = static_cast<std::int64_t>(chosen.size());
        if (splits > maxSplits) {
            std::ranges::sort(chosen);
            const float cut = chosen[static_cast<std::size_t>(std::clamp<std::int64_t>(splits - maxSplits, 1, splits) - 1)];
            for (std::size_t index = 0; index < kept.size(); ++index)
                split[index] = split[index] && ranks[index] > cut;
        }
    }
    Adaptation adaptation;
    for (std::size_t index = 0; index < kept.size(); ++index) {
        if (split[index])
            continue;
        adaptation.sources.push_back(kept[index]);
        adaptation.children.push_back(keepChild);
        adaptation.layout.paths.push_back(layout.paths[kept[index]]);
        adaptation.layout.levels.push_back(layout.levels[kept[index]]);
    }
    for (std::size_t index = 0; index < kept.size(); ++index) {
        if (!split[index])
            continue;
        const std::uint32_t voxel = kept[index];
        const std::uint32_t level = layout.levels[voxel] + 1;
        for (std::uint32_t child = 0; child < 8; ++child) {
            adaptation.sources.push_back(voxel);
            adaptation.children.push_back(child);
            adaptation.layout.paths.push_back(layout.paths[voxel] | std::uint64_t{child} << getShift(level));
            adaptation.layout.levels.push_back(level);
        }
    }
    return rebuild(adaptation, subdividing);
}

std::expected<void, Error> SparseVoxels::rebuild(const Adaptation& adaptation, const bool resetPriorities) {
    const auto count = static_cast<std::uint32_t>(adaptation.sources.size());
    Buffer<uint> sources;
    Buffer<uint> children;
    Buffer<std::uint64_t> nextPaths;
    Buffer<uint> nextLevels;
    Buffer<float> nextSh0;
    Buffer<float> nextShRest;
    Buffer<Atomic<float>> nextPriorities;
    Buffer<float> cornerValues;
    for (std::expected<void, Error> opened :
         {sources.open(*device, count), children.open(*device, count), nextPaths.open(*device, count), nextLevels.open(*device, count),
          nextSh0.open(*device, std::size_t{count} * 3), nextShRest.open(*device, std::size_t{count} * shRestCount * 3), nextPriorities.open(*device, count),
          cornerValues.open(*device, std::size_t{count} * 8)})
        if (!opened)
            return opened;
    for (std::expected<void, Error> uploaded : {sources.upload(adaptation.sources), children.upload(adaptation.children),
                                                nextPaths.upload(adaptation.layout.paths), nextLevels.upload(adaptation.layout.levels)})
        if (!uploaded)
            return uploaded;
    const std::uint32_t threads = getThreads(std::size_t{count} * 8);
    CommandList list(*device);
    adam.recordGather(list, sh0.getPtr(), nextSh0.getPtr(), sources.getPtr(), count, 3);
    adam.recordGather(list, shRest.getPtr(), nextShRest.getPtr(), sources.getPtr(), count, shRestCount * 3);
    if (resetPriorities)
        recordFill(list, nextPriorities.getPtr().getAddress(), count, 0);
    else
        adam.recordGather(list, Ptr<float>(priorities.getPtr().getAddress()), Ptr<float>(nextPriorities.getPtr().getAddress()), sources.getPtr(), count, 1);
    list.dispatch(gatherCornersPipeline, {threads},
                  SparseVoxelLayout::TopologyArguments{.voxels = getVoxels(),
                                                       .cornerValues = cornerValues.getPtr(),
                                                       .sources = sources.getPtr(),
                                                       .children = children.getPtr(),
                                                       .sourceCorners = corners.getPtr(),
                                                       .sourceDensities = densities.getPtr(),
                                                       .count = count,
                                                       .threads = threads});
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    paths = std::move(nextPaths);
    levels = std::move(nextLevels);
    sh0 = std::move(nextSh0);
    shRest = std::move(nextShRest);
    priorities = std::move(nextPriorities);
    layout = adaptation.layout;
    voxelCount = count;
    if (std::expected<void, Error> linked = linkGrid(cornerValues); !linked)
        return linked;
    return openParameters();
}

std::expected<void, Error> SparseVoxels::render(const Scenes::Camera& camera, Core::Image& target) {
    const Frame frame = getFrame(camera, evaluationSupersampling);
    const std::size_t pixels = std::size_t{camera.width} * camera.height;
    if (pixels * 3 > output.getSize() || std::size_t{frame.width} * frame.height > transmittance.getSize()
        || std::size_t{frame.camera.tilesX} * frame.camera.tilesY > ranges.getSize())
        return fail(ErrorCode::InvalidArgument, "the camera is larger than the views of the dataset");
    if (imageReadback.getSize() != pixels * 3)
        if (std::expected<void, Error> opened = imageReadback.open(*device, pixels * 3); !opened)
            return opened;
    std::expected<std::uint32_t, Error> instances = prepare(frame, Pass::Evaluate);
    if (!instances)
        return std::unexpected(std::move(instances.error()));
    CommandList list(*device);
    if (std::expected<void, Error> rasterized = recordRaster(list, frame, Pass::Evaluate, *instances, {}); !rasterized)
        return rasterized;
    recordImage(list, frame, camera, {}, false);
    list.download(output, imageReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    std::expected<std::span<const float>, Error> values = imageReadback.read();
    if (!values)
        return std::unexpected(std::move(values.error()));
    std::ranges::transform(*values, target.getPixels().begin(), [](const float value) { return std::clamp(value, 0.0f, 1.0f); });
    return {};
}

Statistics SparseVoxels::getStatistics() const {
    std::size_t bytes = paths.getByteSize() + levels.getByteSize() + corners.getByteSize() + densities.getByteSize() + sh0.getByteSize() + shRest.getByteSize()
                        + densityGradients.getByteSize() + sh0Gradients.getByteSize() + shRestGradients.getByteSize() + priorities.getByteSize();
    for (const auto* moments : {&densityMoments, &sh0Moments, &shRestMoments})
        for (const Buffer<float>& moment : *moments)
            bytes += moment.getByteSize();
    return {voxelCount, bytes};
}

}
