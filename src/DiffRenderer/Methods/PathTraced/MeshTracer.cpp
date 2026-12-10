#include "DiffRenderer/Methods/PathTraced/MeshTracer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>
#include <vector>

#include "ProjectiveTracing.slang.h"

namespace DiffRenderer::Methods {

using namespace NoorRHI;

namespace {

//! proj_seed_spp of Mitsuba: the seed paths per pixel that are projected to build the guiding octree.
constexpr std::uint32_t seedSamples = 512;
//! octree_max_leaf_cnt of Mitsuba; scatter_inc keeps one point less.
constexpr std::uint32_t maxLeaves = 1u << 24;
constexpr std::uint32_t pointCapacity = maxLeaves - 1;
constexpr std::uint32_t extraLeafSamples = 256;
constexpr std::uint32_t walkCount = 30;
constexpr std::uint32_t nonZeroLowerBound = 1u << 20;
constexpr float constructionMeanFactor = 0.1f;
constexpr float nearClip = 0.01f;
constexpr std::uint32_t leafChunk = 1u << 16;
constexpr std::uint32_t maxDepth = 6;
constexpr std::uint32_t rouletteDepth = 5;

std::expected<void, Error> submit(Device& device, CommandList&& list) {
    std::expected<Token, Error> token = device.submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device.wait(*token);
}

std::uint32_t getScanBlocks(const std::size_t count) {
    return static_cast<std::uint32_t>((count + ProjectiveTracing::scanBlock - 1) / ProjectiveTracing::scanBlock);
}

//! The directed edge 3f + k runs from corner k to corner k + 1 and faces corner k + 2, whose opposite corner faces the twin edge.
std::vector<std::uint32_t> findOppositeEdges(const SurfaceMesh& mesh) {
    const std::vector<std::int32_t> corners = mesh.findOppositeCorners();
    std::vector<std::uint32_t> edges(corners.size(), ProjectiveTracing::invalidEdge);
    for (std::size_t edge = 0; edge < edges.size(); ++edge) {
        const std::int32_t opposite = corners[edge / 3 * 3 + (edge + 2) % 3];
        if (opposite < 0)
            continue;
        const auto corner = static_cast<std::uint32_t>(opposite);
        edges[edge] = corner / 3 * 3 + (corner + 1) % 3;
    }
    return edges;
}

std::vector<float> interleave(const SurfaceMesh& mesh) {
    std::vector<float> values;
    values.reserve(mesh.getVertexCount() * ProjectiveTracing::materialChannels);
    for (std::size_t vertex = 0; vertex < mesh.getVertexCount(); ++vertex) {
        const Vector3 color = mesh.colors[vertex];
        const Vector3 shape = mesh.materials[vertex];
        values.insert(values.end(), {color.x, color.y, color.z, shape.x, shape.y, shape.z});
    }
    return values;
}

}

std::expected<void, Error> MeshTracer::open(Device& target, const std::size_t pixels, const std::uint32_t samples, const float3 background) {
    device = &target;
    maxPixels = pixels;
    maxSamples = samples;
    massThreshold = -1.0f;
    guided = false;
    for (auto [pipeline, shader] : std::array<std::pair<ComputePipeline*, const Shader*>, 29>{{
             {&addCornerNormals, &ProjectiveTracing::accumulateNormals},
             {&finishNormals, &ProjectiveTracing::finishNormals},
             {&backpropagateNormals, &ProjectiveTracing::backpropagateNormals},
             {&backpropagateCorners, &ProjectiveTracing::backpropagateCornerNormals},
             {&buildEnvironmentRows, &ProjectiveTracing::buildEnvironmentRows},
             {&buildEnvironmentMarginal, &ProjectiveTracing::buildEnvironmentMarginal},
             {&renderSamples, &ProjectiveTracing::renderSamples},
             {&resolveImage, &ProjectiveTracing::resolveImage},
             {&computeAdjoints, &ProjectiveTracing::computeAdjoints},
             {&replaySamples, &ProjectiveTracing::replaySamples},
             {&writePrimaryWeights, &ProjectiveTracing::writePrimaryWeights},
             {&writeIndirectWeights, &ProjectiveTracing::writeIndirectWeights},
             {&samplePrimaryBoundary, &ProjectiveTracing::samplePrimaryBoundary},
             {&scanBlocks, &ProjectiveTracing::scanBlocks},
             {&addScanOffsets, &ProjectiveTracing::addScanOffsets},
             {&traceSeeds, &ProjectiveTracing::traceSeeds},
             {&initializeOctree, &ProjectiveTracing::initializeOctree},
             {&locatePoints, &ProjectiveTracing::locatePoints},
             {&splitNodes, &ProjectiveTracing::splitNodes},
             {&assignPoints, &ProjectiveTracing::assignPoints},
             {&classifyChildren, &ProjectiveTracing::classifyChildren},
             {&compactChildren, &ProjectiveTracing::compactChildren},
             {&remapPoints, &ProjectiveTracing::remapPoints},
             {&flushNodes, &ProjectiveTracing::flushNodes},
             {&estimateLeafMasses, &ProjectiveTracing::estimateLeafMasses},
             {&writeLeafWeights, &ProjectiveTracing::writeLeafWeights},
             {&sampleIndirectBoundary, &ProjectiveTracing::sampleIndirectBoundary},
             {&gatherGradients, &ProjectiveTracing::gatherGradients},
             {&clampParameters, &ProjectiveTracing::clampParameters},
         }})
        if (std::expected<void, Error> opened = pipeline->open(target, *shader); !opened)
            return opened;
    if (std::expected<void, Error> opened = prefixScan.open(target, maxLeaves); !opened)
        return opened;
    for (std::expected<void, Error> step : {statistics.open(target, ProjectiveTracing::statisticCount), counters.open(target, ProjectiveTracing::counterCount)})
        if (!step)
            return step;
    if (std::expected<void, Error> opened = openTargets(pixels); !opened)
        return opened;
    scanTotals.clear();
    for (std::size_t blocks = getScanBlocks(maxLeaves); blocks > 0; blocks = blocks > 1 ? getScanBlocks(blocks) : 0)
        if (std::expected<void, Error> opened = scanTotals.emplace_back().open(target, blocks); !opened)
            return opened;
    arguments = {};
    arguments.background = {background.x, background.y, background.z, 0.0f};
    arguments.statistics = statistics.getPtr();
    arguments.counters = counters.getPtr();
    arguments.maxDepth = maxDepth;
    arguments.rrDepth = rouletteDepth;
    arguments.nearClip = nearClip;
    arguments.extraLeafSamples = extraLeafSamples;
    arguments.walkCount = walkCount;
    arguments.pointCapacity = pointCapacity;
    arguments.sampleRadiance = sampleRadiance.getPtr();
    arguments.radiance = radiance.getPtr();
    arguments.image = image.getPtr();
    arguments.imageGradient = imageGradient.getPtr();
    arguments.adjoint = adjoint.getPtr();
    return {};
}

std::expected<void, Error> MeshTracer::openTargets(const std::size_t pixels) {
    for (std::expected<void, Error> step : {sampleRadiance.open(*device, pixels * maxSamples * 3), radiance.open(*device, pixels * 3),
                                            image.open(*device, pixels * 3), imageGradient.open(*device, pixels * 3), adjoint.open(*device, pixels * 3)})
        if (!step)
            return step;
    return {};
}

std::expected<void, Error> MeshTracer::openGuiding() {
    if (points)
        return {};
    constexpr std::size_t boxes = std::size_t{maxLeaves} * ProjectiveTracing::nodeFloats;
    for (std::expected<void, Error> step :
         {points.open(*device, std::size_t{pointCapacity} * ProjectiveTracing::pointFloats), pointNodes.open(*device, pointCapacity),
          nodes.open(*device, boxes), nextNodes.open(*device, boxes), leaves.open(*device, boxes), childCounts.open(*device, maxLeaves),
          leafFlags.open(*device, maxLeaves), leafRanks.open(*device, maxLeaves), leafMass.open(*device, maxLeaves), leafCdf.open(*device, maxLeaves)})
        if (!step)
            return step;
    if (std::expected<void, Error> cleared = leafMass.clear(); !cleared)
        return cleared;
    arguments.points = points.getPtr();
    arguments.pointNodes = pointNodes.getPtr();
    arguments.nodes = nodes.getPtr();
    arguments.nextNodes = nextNodes.getPtr();
    arguments.leaves = leaves.getPtr();
    arguments.childCounts = childCounts.getPtr();
    arguments.leafFlags = leafFlags.getPtr();
    arguments.leafRanks = leafRanks.getPtr();
    arguments.leafMass = leafMass.getPtr();
    arguments.leafCdf = leafCdf.getPtr();
    return {};
}

void MeshTracer::close() {
    *this = MeshTracer();
}

std::expected<void, Error> MeshTracer::upload(const SurfaceMesh& mesh) {
    const std::size_t vertices = mesh.getVertexCount();
    const std::size_t edges = mesh.triangles.size();
    const std::size_t materialValues = vertices * ProjectiveTracing::materialChannels;
    const std::vector<std::uint32_t> opposites = findOppositeEdges(mesh);
    for (std::expected<void, Error> step :
         {positions.open(*device, vertices * 3), triangles.open(*device, edges), oppositeEdges.open(*device, edges), normals.open(*device, vertices * 3),
          normalSums.open(*device, vertices * 3), normalSumGradients.open(*device, vertices * 3), normalAccumulator.open(*device, vertices * 3),
          normalGradients.open(*device, vertices * 3), positionAccumulator.open(*device, vertices * 3), positionGradient.open(*device, vertices * 3),
          materials.open(*device, materialValues), materialAccumulator.open(*device, materialValues), materialGradient.open(*device, materialValues),
          primaryCdf.open(*device, edges), edgeCdf.open(*device, edges), scanInput.open(*device, std::max<std::size_t>(edges, maxLeaves))})
        if (!step)
            return step;
    for (std::expected<void, Error> step : {positions.upload({reinterpret_cast<const float*>(mesh.positions.data()), vertices * 3}),
                                            triangles.upload(mesh.triangles), oppositeEdges.upload(opposites), materials.upload(interleave(mesh)),
                                            normalAccumulator.clear(), normalGradients.clear(), positionAccumulator.clear(), materialAccumulator.clear()})
        if (!step)
            return step;
    arguments.positions = positions.getPtr();
    arguments.triangles = triangles.getPtr();
    arguments.oppositeEdges = oppositeEdges.getPtr();
    arguments.normals = normals.getPtr();
    arguments.normalSums = normalSums.getPtr();
    arguments.normalSumGradients = normalSumGradients.getPtr();
    arguments.normalAccumulator = normalAccumulator.getPtr();
    arguments.normalGradients = normalGradients.getPtr();
    arguments.positionGradients = positionAccumulator.getPtr();
    arguments.materials = materials.getPtr();
    arguments.materialGradients = materialAccumulator.getPtr();
    arguments.primaryCdf = primaryCdf.getPtr();
    arguments.edgeCdf = edgeCdf.getPtr();
    arguments.scanInput = scanInput.getPtr();
    arguments.vertexCount = static_cast<uint>(vertices);
    arguments.triangleCount = static_cast<uint>(mesh.getTriangleCount());
    arguments.textured = 0;
    arguments.textureWidth = 0;
    arguments.textureHeight = 0;
    return buildScene();
}

std::expected<void, Error> MeshTracer::buildScene() {
    const TriangleGeometry geometry{.positions = positions.getPtr().as<float3>(), .indices = triangles.getPtr(), .triangleCount = arguments.triangleCount};
    if (std::expected<void, Error> built = blas.build(*device, {&geometry, 1}, BuildMode::Dynamic); !built)
        return built;
    Instance instance{.blas = &blas};
    for (std::size_t index = 0; index < 4; ++index)
        instance.transform.values[index][index] = 1.0f;
    if (std::expected<void, Error> built = tlas.build(*device, {&instance, 1}); !built)
        return built;
    arguments.scene = tlas.getHandle();
    return {};
}

std::expected<void, Error> MeshTracer::updateScene(const bool rebuild) {
    if (rebuild)
        return buildScene();
    if (std::expected<void, Error> refitted = blas.update(); !refitted)
        return refitted;
    Instance instance{.blas = &blas};
    for (std::size_t index = 0; index < 4; ++index)
        instance.transform.values[index][index] = 1.0f;
    return tlas.update({&instance, 1});
}

std::expected<void, Error> MeshTracer::download(SurfaceMesh& mesh) const {
    mesh.positions.resize(arguments.vertexCount);
    mesh.colors.resize(arguments.vertexCount);
    mesh.materials.resize(arguments.vertexCount);
    if (std::expected<void, Error> downloaded = positions.download({reinterpret_cast<float*>(mesh.positions.data()), mesh.positions.size() * 3}); !downloaded)
        return downloaded;
    if (arguments.textured != 0)
        return {};
    std::vector<float> values(materials.getSize());
    if (std::expected<void, Error> downloaded = materials.download(values); !downloaded)
        return downloaded;
    for (std::size_t vertex = 0; vertex < arguments.vertexCount; ++vertex) {
        const float* value = values.data() + vertex * ProjectiveTracing::materialChannels;
        mesh.colors[vertex] = {value[0], value[1], value[2]};
        mesh.materials[vertex] = {value[3], value[4], value[5]};
    }
    return {};
}

std::expected<void, Error> MeshTracer::setTexture(const TextureAtlas& atlas, const std::span<const float> values) {
    std::vector<float> uvs;
    uvs.reserve(atlas.uvTriangles.size() * 2);
    for (const std::uint32_t corner : atlas.uvTriangles)
        uvs.insert(uvs.end(), {atlas.uvs[corner].x, atlas.uvs[corner].y});
    for (std::expected<void, Error> step : {cornerUvs.open(*device, uvs.size()), materials.open(*device, values.size()),
                                            materialAccumulator.open(*device, values.size()), materialGradient.open(*device, values.size())})
        if (!step)
            return step;
    for (std::expected<void, Error> step : {cornerUvs.upload(uvs), materials.upload(values), materialAccumulator.clear()})
        if (!step)
            return step;
    arguments.cornerUvs = cornerUvs.getPtr();
    arguments.materials = materials.getPtr();
    arguments.materialGradients = materialAccumulator.getPtr();
    arguments.textured = 1;
    arguments.textureWidth = atlas.width;
    arguments.textureHeight = atlas.height;
    return {};
}

std::expected<void, Error> MeshTracer::downloadTexture(const std::span<float> values) const {
    return materials.download(values);
}

std::expected<void, Error> MeshTracer::setEnvironment(const std::uint32_t width, const std::uint32_t height, const std::span<const float> values) {
    const std::size_t texels = std::size_t{width} * height;
    for (std::expected<void, Error> step :
         {environment.open(*device, texels * 3), environmentRows.open(*device, std::size_t{width + 1} * height), environmentRowIntegrals.open(*device, height),
          environmentMarginal.open(*device, height), environmentAccumulator.open(*device, texels * 3), environmentGradient.open(*device, texels * 3)})
        if (!step)
            return step;
    for (std::expected<void, Error> step : {environment.upload(values), environmentAccumulator.clear()})
        if (!step)
            return step;
    arguments.environment = environment.getPtr();
    arguments.environmentRows = environmentRows.getPtr();
    arguments.environmentRowIntegrals = environmentRowIntegrals.getPtr();
    arguments.environmentMarginal = environmentMarginal.getPtr();
    arguments.environmentGradients = environmentAccumulator.getPtr();
    arguments.environmentWidth = width;
    arguments.environmentHeight = height;
    return {};
}

std::expected<void, Error> MeshTracer::downloadEnvironment(const std::span<float> values) const {
    return environment.download(values);
}

void MeshTracer::setCamera(const Scenes::Camera& camera, const std::uint32_t seed) {
    const float3 position = camera.getPosition();
    arguments.rows[0] = camera.worldToCamera[0];
    arguments.rows[1] = camera.worldToCamera[1];
    arguments.rows[2] = camera.worldToCamera[2];
    arguments.intrinsics = camera.intrinsics;
    arguments.origin = {position.x, position.y, position.z, 0.0f};
    arguments.width = camera.width;
    arguments.height = camera.height;
    arguments.seed = seed;
}

void MeshTracer::recordPrepare(CommandList& list) const {
    list.dispatch(addCornerNormals, {arguments.triangleCount}, arguments);
    list.dispatch(finishNormals, {arguments.vertexCount}, arguments);
    list.dispatch(buildEnvironmentRows, {arguments.environmentHeight}, arguments);
    list.dispatch(buildEnvironmentMarginal, {1}, arguments);
}

void MeshTracer::recordScan(CommandList& list, const Ptr<float> input, const Ptr<float> output, const std::uint32_t count, const std::size_t level) const {
    ProjectiveTracing::Arguments scan = arguments;
    scan.scanInput = input;
    scan.scanOutput = output;
    scan.scanTotals = scanTotals[level].getPtr();
    scan.scanCount = count;
    const std::uint32_t blocks = getScanBlocks(count);
    list.dispatch(scanBlocks, {blocks * ProjectiveTracing::groupSize}, scan);
    if (blocks <= 1)
        return;
    recordScan(list, scanTotals[level].getPtr(), scanTotals[level].getPtr(), blocks, level + 1);
    list.dispatch(addScanOffsets, {count}, scan);
}

void MeshTracer::recordGather(CommandList& list, const AtomicPtr<float> source, const Ptr<float> destination, const std::size_t count) const {
    ProjectiveTracing::Arguments gather = arguments;
    gather.atomicValues = source;
    gather.values = destination;
    gather.valueCount = static_cast<uint>(count);
    list.dispatch(gatherGradients, {gather.valueCount}, gather);
}

std::expected<bool, Error> MeshTracer::findThreshold() {
    if (massThreshold >= 0.0f)
        return true;
    for (std::expected<void, Error> step : {statistics.clear(), counters.clear()})
        if (!step)
            return std::unexpected(std::move(step.error()));
    CommandList list(*device);
    ProjectiveTracing::Arguments seeds = arguments;
    seeds.samplesPerPixel = seedSamples;
    seeds.appendPoints = 0;
    list.dispatch(traceSeeds, {seeds.width, seeds.height, seedSamples}, seeds);
    if (std::expected<void, Error> submitted = submit(*device, std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::array<Atomic<float>, ProjectiveTracing::statisticCount> sums{};
    std::array<Atomic<uint>, ProjectiveTracing::counterCount> counts{};
    for (std::expected<void, Error> step : {statistics.download(sums), counters.download(counts)})
        if (!step)
            return std::unexpected(std::move(step.error()));
    const std::uint32_t nonZero = counts[ProjectiveTracing::counterNonZero].value;
    if (nonZero == 0)
        return false;
    massThreshold = nonZero < nonZeroLowerBound ? std::numeric_limits<float>::min()
                                                : sums[ProjectiveTracing::statisticMass].value / static_cast<float>(nonZero) * constructionMeanFactor;
    return true;
}

std::expected<std::uint32_t, Error> MeshTracer::collectPoints() {
    if (std::expected<void, Error> cleared = counters.clear(); !cleared)
        return std::unexpected(std::move(cleared.error()));
    CommandList list(*device);
    ProjectiveTracing::Arguments seeds = arguments;
    seeds.samplesPerPixel = seedSamples;
    seeds.appendPoints = 1;
    seeds.massThreshold = massThreshold;
    list.dispatch(traceSeeds, {seeds.width, seeds.height, seedSamples}, seeds);
    if (std::expected<void, Error> submitted = submit(*device, std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::array<Atomic<uint>, ProjectiveTracing::counterCount> counts{};
    if (std::expected<void, Error> downloaded = counters.download(counts); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    return std::min(counts[ProjectiveTracing::counterPoints].value, pointCapacity);
}

std::expected<void, Error> MeshTracer::buildOctree(const std::uint32_t pointCount) {
    ProjectiveTracing::Arguments octree = arguments;
    octree.sampleCount = pointCount;
    octree.nodeCount = ProjectiveTracing::octreeSlices;
    CommandList start(*device);
    start.dispatch(initializeOctree, {ProjectiveTracing::octreeSlices}, octree);
    start.dispatch(locatePoints, {pointCount}, octree);
    if (std::expected<void, Error> submitted = submit(*device, std::move(start)); !submitted)
        return submitted;
    std::uint32_t leafCount = 0;
    for (std::uint32_t depth = 1;; ++depth) {
        const std::uint32_t children = octree.nodeCount * 8;
        octree.octreeDepth = depth;
        octree.leafOffset = leafCount;
        CommandList list(*device);
        list.dispatch(splitNodes, {octree.nodeCount}, octree);
        list.dispatch(assignPoints, {pointCount}, octree);
        list.dispatch(classifyChildren, {children}, octree);
        if (std::expected<void, Error> scanned = prefixScan.record(list, leafFlags.getPtr(), leafRanks.getPtr(), children); !scanned)
            return scanned;
        list.dispatch(compactChildren, {children}, octree);
        list.dispatch(remapPoints, {pointCount}, octree);
        if (std::expected<void, Error> submitted = submit(*device, std::move(list)); !submitted)
            return submitted;
        std::array<uint, 1> lastRank{};
        std::array<uint, 1> lastFlag{};
        for (std::expected<void, Error> step : {leafRanks.download(lastRank, children - 1), leafFlags.download(lastFlag, children - 1)})
            if (!step)
                return step;
        const std::uint32_t newLeaves = lastRank[0] + lastFlag[0];
        leafCount += newLeaves;
        octree.nodeCount = children - newLeaves;
        if (octree.nodeCount == 0)
            break;
        if (std::size_t{leafCount} + std::size_t{octree.nodeCount} * 8 <= maxLeaves)
            continue;
        octree.leafOffset = leafCount;
        CommandList flush(*device);
        flush.dispatch(flushNodes, {octree.nodeCount}, octree);
        if (std::expected<void, Error> submitted = submit(*device, std::move(flush)); !submitted)
            return submitted;
        leafCount += octree.nodeCount;
        break;
    }
    arguments.leafCount = leafCount;
    return {};
}

std::expected<void, Error> MeshTracer::weighLeaves() {
    if (std::expected<void, Error> cleared = statistics.clear(); !cleared)
        return cleared;
    CommandList list(*device);
    ProjectiveTracing::Arguments weigh = arguments;
    weigh.sampleCount = leafChunk * extraLeafSamples;
    for (std::uint32_t first = 0; first < arguments.leafCount; first += leafChunk) {
        weigh.leafOffset = first;
        list.dispatch(estimateLeafMasses, {std::min(arguments.leafCount - first, leafChunk) * extraLeafSamples}, weigh);
    }
    list.dispatch(writeLeafWeights, {arguments.leafCount}, arguments);
    recordScan(list, scanInput.getPtr(), leafCdf.getPtr(), arguments.leafCount, 0);
    return submit(*device, std::move(list));
}

std::expected<void, Error> MeshTracer::prepareGuiding(const Scenes::Camera& camera, const std::uint32_t seed) {
    guided = false;
    setCamera(camera, seed);
    if (std::expected<void, Error> opened = openGuiding(); !opened)
        return opened;
    CommandList list(*device);
    recordPrepare(list);
    list.dispatch(writeIndirectWeights, {arguments.triangleCount * 3}, arguments);
    recordScan(list, scanInput.getPtr(), edgeCdf.getPtr(), arguments.triangleCount * 3, 0);
    if (std::expected<void, Error> submitted = submit(*device, std::move(list)); !submitted)
        return submitted;
    std::expected<bool, Error> found = findThreshold();
    if (!found)
        return std::unexpected(std::move(found.error()));
    if (!*found)
        return {};
    std::expected<std::uint32_t, Error> pointCount = collectPoints();
    if (!pointCount)
        return std::unexpected(std::move(pointCount.error()));
    if (*pointCount == 0)
        return {};
    if (std::expected<void, Error> built = buildOctree(*pointCount); !built)
        return built;
    if (std::expected<void, Error> weighed = weighLeaves(); !weighed)
        return weighed;
    guided = true;
    return {};
}

std::expected<void, Error> MeshTracer::recordForward(CommandList& list, const Scenes::Camera& camera, const std::uint32_t seed, const std::uint32_t samples) {
    if (std::size_t{camera.width} * camera.height > maxPixels || samples > maxSamples)
        return fail(ErrorCode::InvalidArgument, "the view has more pixels or samples than the tracer was opened for");
    setCamera(camera, seed);
    arguments.samplesPerPixel = samples;
    recordPrepare(list);
    list.dispatch(renderSamples, {camera.width, camera.height, samples}, arguments);
    list.dispatch(resolveImage, {camera.width, camera.height}, arguments);
    return {};
}

void MeshTracer::recordBackward(CommandList& list, const TraceBudget& budget) {
    const std::uint32_t pixels = arguments.width * arguments.height;
    list.dispatch(computeAdjoints, {arguments.width, arguments.height}, arguments);
    list.dispatch(replaySamples, {arguments.width, arguments.height, arguments.samplesPerPixel}, arguments);
    if (budget.boundary && budget.primary > 0) {
        const std::uint32_t edges = arguments.triangleCount * 3;
        list.dispatch(writePrimaryWeights, {edges}, arguments);
        recordScan(list, scanInput.getPtr(), primaryCdf.getPtr(), edges, 0);
        ProjectiveTracing::Arguments primary = arguments;
        primary.sampleCount = budget.primary * pixels;
        list.dispatch(samplePrimaryBoundary, {primary.sampleCount}, primary);
    }
    if (budget.boundary && budget.indirect > 0 && guided) {
        ProjectiveTracing::Arguments indirect = arguments;
        indirect.sampleCount = budget.indirect * pixels;
        list.dispatch(sampleIndirectBoundary, {indirect.sampleCount}, indirect);
    }
    list.dispatch(backpropagateNormals, {arguments.vertexCount}, arguments);
    list.dispatch(backpropagateCorners, {arguments.triangleCount}, arguments);
    recordGather(list, positionAccumulator.getPtr(), positionGradient.getPtr(), positionGradient.getSize());
    recordGather(list, materialAccumulator.getPtr(), materialGradient.getPtr(), materialGradient.getSize());
    recordGather(list, environmentAccumulator.getPtr(), environmentGradient.getPtr(), environmentGradient.getSize());
}

void MeshTracer::recordClamp(CommandList& list) const {
    ProjectiveTracing::Arguments clamp = arguments;
    clamp.values = materials.getPtr();
    clamp.valueCount = getMaterialValueCount();
    clamp.lowValue = 0.0f;
    clamp.highValue = 1.0f;
    list.dispatch(clampParameters, {clamp.valueCount}, clamp);
    clamp.values = environment.getPtr();
    clamp.valueCount = getEnvironmentValueCount();
    clamp.highValue = std::numeric_limits<float>::max();
    list.dispatch(clampParameters, {clamp.valueCount}, clamp);
}

std::expected<void, Error> MeshTracer::render(const Scenes::Camera& camera, const std::uint32_t samples, Core::Image& result) {
    const std::size_t values = std::size_t{camera.width} * camera.height * 3;
    if (imageReadback.getSize() != values)
        if (std::expected<void, Error> opened = imageReadback.open(*device, values); !opened)
            return opened;
    CommandList list(*device);
    if (std::expected<void, Error> recorded = recordForward(list, camera, 0, samples); !recorded)
        return recorded;
    list.download(image, imageReadback);
    if (std::expected<void, Error> submitted = submit(*device, std::move(list)); !submitted)
        return submitted;
    std::expected<std::span<const float>, Error> read = imageReadback.read();
    if (!read)
        return std::unexpected(std::move(read.error()));
    std::ranges::copy(*read, result.getPixels().begin());
    return {};
}

std::expected<void, Error> MeshTracer::downloadGradients(const std::span<float> positions, const std::span<float> materials,
                                                         const std::span<float> environment) const {
    for (std::expected<void, Error> step :
         {positionGradient.download(positions), materialGradient.download(materials), environmentGradient.download(environment)})
        if (!step)
            return step;
    return {};
}

}
