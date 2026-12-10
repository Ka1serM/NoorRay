#include "DiffRenderer/Methods/SdfGrid/SdfGrid.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <utility>

#include "DiffRenderer/Methods/SdfGrid/IsoSurface.h"

namespace DiffRenderer::Methods {

using namespace NoorRHI;

namespace {

//! Wang et al. 2024 average the loss over 5 views before each Adam step.
constexpr std::uint32_t batchSize = 5;
//! The grid starts at 32^3 and doubles at 500, 1000, 2000 and 3000 of the 5000 steps of Wang et al. 2024.
constexpr std::array<std::uint32_t, 5> stageEdges{32, 64, 128, 256, 512};
constexpr std::array<float, 4> upsampleFractions{0.1f, 0.2f, 0.4f, 0.6f};
//! The learning rate halves at each upsampling and again at 3500, 4000 and 4500 of the 5000 steps.
constexpr std::array<float, 7> decayFractions{0.1f, 0.2f, 0.4f, 0.6f, 0.7f, 0.8f, 0.9f};
constexpr float baseLearningRate = 0.01f;
constexpr float laplacianWeight = 1e-5f;
//! The thresholds of Wang et al. 2024 in the unit cube: sdf_eps, itx_eps and ray_eps.
constexpr float sdfThreshold = 1e-4f;
constexpr float hitThreshold = 1e-5f;
constexpr float rayOffset = 1e-3f;
//! The radius of the start sphere relative to the shortest side of the bounds; 0.3 in the unit cube in Wang et al. 2024.
constexpr float startRadius = 0.3f;
constexpr float startAlbedo = 0.5f;
constexpr float startRoughness = 0.5f;
constexpr float startMetallic = 0.0f;
constexpr float startRadiance = 1.0f;
//! 64 samples per pixel as spp and spp_grad of Wang et al. 2024.
constexpr std::uint32_t samplesPerSide = 8;
constexpr std::uint32_t environmentWidth = 512;
constexpr std::uint32_t environmentHeight = 256;
constexpr float objectPadding = 1.15f;
constexpr float scenePercentile = 0.05f;

const Description description{
    .id = "sdf",
    .name = "SDF grid (relaxed boundary)",
    .representation = "SDF grid with principled BSDF materials and a learned environment map",
    .renderer = "sphere tracing of the opaque zero level set with MIS direct lighting from the environment map",
    .discontinuities = "relaxed boundary: the point of a ray closest to grazing the surface adds the silhouette term, for camera and shadow rays",
    .reference = "Wang et al. 2024 (A Simple Approach to Differentiable Rendering of SDFs)",
    .scene = true,
    .object = true,
    .hasBoundaryTerm = true,
    .result = Result::Mesh,
};

float3 operator+(const float3 a, const float3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

float3 operator-(const float3 a, const float3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

float3 operator*(const float3 a, const float b) {
    return {a.x * b, a.y * b, a.z * b};
}

//! Cubic voxels with edge nodes along the longest side of the bounds.
SurfaceRendering::Grid getGrid(const float3 lower, const float3 upper, const std::uint32_t edge) {
    const float3 extent = upper - lower;
    const float voxel = std::max({extent.x, extent.y, extent.z}) / static_cast<float>(edge - 1);
    const auto getCount = [voxel, edge](const float length) { return std::clamp(static_cast<std::uint32_t>(std::ceil(length / voxel - 1e-3f)) + 1, 2u, edge); };
    const uint4 size{getCount(extent.x), getCount(extent.y), getCount(extent.z), 0};
    const float3 half{static_cast<float>(size.x - 1) * voxel * 0.5f, static_cast<float>(size.y - 1) * voxel * 0.5f,
                      static_cast<float>(size.z - 1) * voxel * 0.5f};
    const float3 origin = (lower + upper) * 0.5f - half;
    return {{origin.x, origin.y, origin.z, voxel}, {size.x, size.y, size.z, size.x * size.y * size.z}};
}

float3 getNode(const SurfaceRendering::Grid& grid, const std::uint32_t x, const std::uint32_t y, const std::uint32_t z) {
    return {grid.origin.x + static_cast<float>(x) * grid.origin.w, grid.origin.y + static_cast<float>(y) * grid.origin.w,
            grid.origin.z + static_cast<float>(z) * grid.origin.w};
}

float getComponent(const float3 value, const int axis) {
    return axis == 0 ? value.x : (axis == 1 ? value.y : value.z);
}

float& getAxis(float3& value, const int axis) {
    return axis == 0 ? value.x : (axis == 1 ? value.y : value.z);
}

//! The trilinear material of the nodes at a point: albedo, roughness and metallic.
std::array<float, SurfaceRendering::materialChannels> sampleMaterial(const std::span<const float> materials, const SurfaceRendering::Grid& grid,
                                                                       const std::span<const float, 3> point) {
    std::array<std::uint32_t, 3> base{};
    std::array<float, 3> fraction{};
    const std::array<std::uint32_t, 3> size{grid.size.x, grid.size.y, grid.size.z};
    const std::array<float, 3> origin{grid.origin.x, grid.origin.y, grid.origin.z};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const float position = std::clamp((point[axis] - origin[axis]) / grid.origin.w, 0.0f, static_cast<float>(size[axis] - 1));
        base[axis] = std::min(static_cast<std::uint32_t>(position), size[axis] - 2);
        fraction[axis] = position - static_cast<float>(base[axis]);
    }
    std::array<float, SurfaceRendering::materialChannels> result{};
    for (std::uint32_t corner = 0; corner < 8; ++corner) {
        float weight = 1.0f;
        std::array<std::uint32_t, 3> node{};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const std::uint32_t offset = corner >> axis & 1;
            node[axis] = base[axis] + offset;
            weight *= offset != 0 ? fraction[axis] : 1.0f - fraction[axis];
        }
        const std::size_t index = (std::size_t{node[2]} * size[1] + node[1]) * size[0] + node[0];
        for (std::size_t channel = 0; channel < result.size(); ++channel)
            result[channel] += weight * materials[index * SurfaceRendering::materialChannels + channel];
    }
    return result;
}

float getPercentile(std::vector<float>& values, const float fraction) {
    const auto position = values.begin() + static_cast<std::ptrdiff_t>(fraction * static_cast<float>(values.size() - 1));
    std::ranges::nth_element(values, position);
    return *position;
}

}

std::expected<void, Error> GridParameters::open(Device& device, const std::size_t count) {
    for (std::expected<void, Error> opened : {values.open(device, count), gradients.open(device, count), first.open(device, count), second.open(device, count)})
        if (!opened)
            return opened;
    return {};
}

Training::AdamGroup GridParameters::getGroup(const float learningRate) const {
    return {values.getPtr(), getGradientPtr(), first.getPtr(), second.getPtr(), static_cast<std::uint32_t>(values.getSize()), learningRate};
}

const Description& SdfGrid::getDescription() const {
    return description;
}

std::expected<void, Error> SdfGrid::open(Device& target, const Scenes::Dataset& dataset, const Settings& chosen) {
    if (dataset.kind == Scenes::Kind::Volume)
        return fail(ErrorCode::InvalidArgument, "the SDF grid does not support volume scenarios");
    if (dataset.points.positions.empty())
        return fail(ErrorCode::InvalidArgument, "the SDF grid needs the start points for its bounds");
    device = &target;
    settings = chosen;
    stage = 0;
    iteration = 0;
    update = 0;
    gridAdamStep = 0;
    environmentAdamStep = 0;
    closedSdf.clear();
    if (std::expected<void, Error> opened = kernels.open(target); !opened)
        return opened;
    if (std::expected<void, Error> opened = adam.open(target, {0.9f, 0.999f, 1e-8f}); !opened)
        return opened;
    const bool object = dataset.kind == Scenes::Kind::Object;
    for (int axis = 0; axis < 3; ++axis) {
        std::vector<float> values;
        values.reserve(dataset.points.positions.size());
        for (const float3 position : dataset.points.positions)
            values.push_back(getComponent(position, axis) - getComponent(dataset.center, axis));
        const float fraction = object ? 0.0f : scenePercentile;
        const float padding = object ? objectPadding : 1.0f;
        getAxis(boundsLower, axis) = getPercentile(values, fraction) * padding + getComponent(dataset.center, axis);
        getAxis(boundsUpper, axis) = getPercentile(values, 1.0f - fraction) * padding + getComponent(dataset.center, axis);
    }
    background = object ? float4{dataset.background.x, dataset.background.y, dataset.background.z, 0.0f} : float4{0.0f, 0.0f, 0.0f, 1.0f};
    const float3 extent = boundsUpper - boundsLower;
    cubeSide = std::max({extent.x, extent.y, extent.z});
    const SurfaceRendering::Grid start = getGrid(boundsLower, boundsUpper, stageEdges.front());
    if (std::expected<void, Error> opened = openGrid(start, nullptr, nullptr); !opened)
        return opened;
    const float3 center = (boundsLower + boundsUpper) * 0.5f;
    const float radius = startRadius * std::min({extent.x, extent.y, extent.z});
    std::vector<float> sphere(grid.size.w);
    std::vector<float> materials(std::size_t{grid.size.w} * SurfaceRendering::materialChannels);
    for (std::uint32_t z = 0; z < grid.size.z; ++z)
        for (std::uint32_t y = 0; y < grid.size.y; ++y)
            for (std::uint32_t x = 0; x < grid.size.x; ++x) {
                const std::size_t index = (std::size_t{z} * grid.size.y + y) * grid.size.x + x;
                const float3 offset = getNode(grid, x, y, z) - center;
                sphere[index] = std::sqrt(offset.x * offset.x + offset.y * offset.y + offset.z * offset.z) - radius;
                std::ranges::copy(std::array{startAlbedo, startAlbedo, startAlbedo, startRoughness, startMetallic},
                                  materials.begin() + static_cast<std::ptrdiff_t>(index * SurfaceRendering::materialChannels));
            }
    if (std::expected<void, Error> uploaded = sdf.values.upload(sphere); !uploaded)
        return uploaded;
    if (std::expected<void, Error> uploaded = material.values.upload(materials); !uploaded)
        return uploaded;
    const std::size_t texels = std::size_t{environmentWidth} * environmentHeight;
    for (std::expected<void, Error> opened :
         {environment.open(target, texels * 3), environmentRows.open(target, texels), environmentMarginal.open(target, environmentHeight)})
        if (!opened)
            return opened;
    if (std::expected<void, Error> uploaded = environment.values.upload(std::vector<float>(texels * 3, startRadiance)); !uploaded)
        return uploaded;
    CommandList list(target);
    kernels.recordClear(list, environment.first.getPtr(), environment.first.getSize());
    kernels.recordClear(list, environment.second.getPtr(), environment.second.getSize());
    kernels.recordEnvironmentSums(list, getGridArguments());
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    for (const Scenes::View& view : dataset.train) {
        width = std::max(width, view.camera.width);
        height = std::max(height, view.camera.height);
    }
    return openImage(width, height);
}

//! A new grid starts with zero Adam moments, as the optimizer that Wang et al. 2024 recreate after each upsampling.
std::expected<void, Error> SdfGrid::openGrid(const SurfaceRendering::Grid& chosen, const GridParameters* sourceSdf, const GridParameters* sourceMaterial) {
    GridParameters newSdf;
    GridParameters newMaterial;
    if (std::expected<void, Error> opened = newSdf.open(*device, chosen.size.w); !opened)
        return opened;
    if (std::expected<void, Error> opened = newMaterial.open(*device, std::size_t{chosen.size.w} * SurfaceRendering::materialChannels); !opened)
        return opened;
    distances = {};
    frozen = {};
    if (std::expected<void, Error> opened = distances.open(*device, chosen.size.w); !opened)
        return opened;
    if (std::expected<void, Error> opened = frozen.open(*device, (std::size_t{chosen.size.w} + 31) / 32); !opened)
        return opened;
    CommandList list(*device);
    for (const GridParameters* parameters : {&newSdf, &newMaterial}) {
        kernels.recordClear(list, parameters->first.getPtr(), parameters->first.getSize());
        kernels.recordClear(list, parameters->second.getPtr(), parameters->second.getSize());
    }
    if (sourceSdf && sourceMaterial) {
        SurfaceRendering::Arguments arguments{};
        arguments.grid = chosen;
        arguments.source = grid;
        arguments.sdf = newSdf.values.getPtr();
        arguments.material = newMaterial.values.getPtr();
        arguments.sourceSdf = sourceSdf->values.getPtr();
        arguments.sourceMaterial = sourceMaterial->values.getPtr();
        kernels.recordResample(list, arguments);
    }
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    sdf = std::move(newSdf);
    material = std::move(newMaterial);
    grid = chosen;
    gridAdamStep = 0;
    return {};
}

std::expected<void, Error> SdfGrid::openImage(const std::uint32_t width, const std::uint32_t height) {
    const std::size_t pixels = std::size_t{width} * height;
    for (std::expected<void, Error> opened :
         {image.open(*device, pixels * 3), imageGradient.open(*device, pixels * 3), imageReadback.open(*device, pixels * 3)})
        if (!opened)
            return opened;
    imageWidth = width;
    imageHeight = height;
    return {};
}

std::expected<std::vector<float>, Error> SdfGrid::downloadSdf() const {
    std::vector<float> values(grid.size.w);
    if (std::expected<void, Error> downloaded = sdf.values.download(values); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    return values;
}

std::expected<void, Error> SdfGrid::submit(CommandList&& list) const {
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device->wait(*token);
}

float SdfGrid::getLearningRate() const {
    const std::uint32_t updates = std::max(1u, static_cast<std::uint32_t>(settings.iterations) / batchSize);
    const float progress = static_cast<float>(update) / static_cast<float>(updates);
    const auto halvings = std::ranges::count_if(decayFractions, [progress](const float fraction) { return progress >= fraction; });
    return baseLearningRate * std::ldexp(1.0f, -static_cast<int>(halvings)) * settings.learningRateScale;
}

SurfaceRendering::Arguments SdfGrid::getGridArguments() const {
    SurfaceRendering::Arguments arguments{};
    arguments.background = background;
    arguments.grid = grid;
    arguments.sdf = sdf.values.getPtr();
    arguments.material = material.values.getPtr();
    arguments.environment = environment.values.getPtr();
    arguments.sdfGradient = sdf.gradients.getPtr();
    arguments.materialGradient = material.gradients.getPtr();
    arguments.environmentGradient = environment.gradients.getPtr();
    arguments.environmentRows = environmentRows.getPtr();
    arguments.environmentMarginal = environmentMarginal.getPtr();
    arguments.distances = distances.getPtr();
    arguments.frozen = frozen.getPtr();
    arguments.environmentWidth = environmentWidth;
    arguments.environmentHeight = environmentHeight;
    arguments.samplesPerSide = samplesPerSide;
    arguments.boundaryTerm = settings.boundaryTerm ? 1 : 0;
    arguments.sdfThreshold = sdfThreshold * cubeSide;
    arguments.hitThreshold = hitThreshold * cubeSide;
    arguments.rayOffset = rayOffset * cubeSide;
    arguments.gradientScale = 1.0f / static_cast<float>(batchSize);
    arguments.laplacianScale = 2.0f * laplacianWeight / (cubeSide * cubeSide);
    return arguments;
}

SurfaceRendering::Arguments SdfGrid::getArguments(const Scenes::Camera& camera) const {
    const auto& [right, down, forward] = camera.worldToCamera;
    const float3 position = camera.getPosition();
    SurfaceRendering::Arguments arguments = getGridArguments();
    arguments.cameraRight = {right.x, right.y, right.z, 0.0f};
    arguments.cameraDown = {down.x, down.y, down.z, 0.0f};
    arguments.cameraForward = {forward.x, forward.y, forward.z, 0.0f};
    arguments.cameraPosition = {position.x, position.y, position.z, 0.0f};
    arguments.intrinsics = camera.intrinsics;
    arguments.image = image.getPtr();
    arguments.imageGradient = imageGradient.getPtr();
    arguments.width = camera.width;
    arguments.height = camera.height;
    return arguments;
}

//! The Adam step of Wang et al. 2024 with the projections of the materials and the environment map to their valid ranges and the redistancing.
void SdfGrid::recordUpdate(CommandList& list) {
    const SurfaceRendering::Arguments arguments = getGridArguments();
    kernels.recordLaplacian(list, arguments);
    const float learningRate = getLearningRate();
    ++gridAdamStep;
    ++environmentAdamStep;
    adam.record(list, sdf.getGroup(learningRate * cubeSide), gridAdamStep);
    adam.record(list, material.getGroup(learningRate), gridAdamStep);
    adam.record(list, environment.getGroup(learningRate), environmentAdamStep);
    kernels.recordClampUnit(list, material.values.getPtr(), material.values.getSize());
    kernels.recordClampPositive(list, environment.values.getPtr(), environment.values.getSize());
    kernels.recordRedistance(list, arguments);
    kernels.recordEnvironmentSums(list, arguments);
}

std::expected<double, Error> SdfGrid::step(const Target& target, Training::Loss& loss) {
    const Scenes::Camera& camera = target.view->camera;
    if (camera.width > imageWidth || camera.height > imageHeight)
        return fail(ErrorCode::InvalidArgument, "a train view is larger than the train views at open");
    SurfaceRendering::Arguments arguments = getArguments(camera);
    arguments.seed = static_cast<std::uint32_t>(settings.seed * 0x9e3779b9u) ^ (iteration * 0x85ebca6bu);
    CommandList list(*device);
    if (iteration % batchSize == 0)
        for (const GridParameters* parameters : {&sdf, &material, &environment})
            kernels.recordClear(list, parameters->getGradientPtr(), parameters->values.getSize());
    kernels.recordRender(list, arguments);
    loss.record(list, image.getPtr(), target.image, imageGradient.getPtr(), camera.width, camera.height);
    kernels.recordBackward(list, arguments);
    const bool updating = iteration % batchSize == batchSize - 1;
    if (updating)
        recordUpdate(list);
    loss.recordReadback(list);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    ++iteration;
    if (!updating)
        return loss.read();
    ++update;
    const std::uint32_t updates = std::max(1u, static_cast<std::uint32_t>(settings.iterations) / batchSize);
    const float progress = static_cast<float>(update) / static_cast<float>(updates);
    if (stage < upsampleFractions.size() && progress >= upsampleFractions[stage]) {
        ++stage;
        const GridParameters oldSdf = std::move(sdf);
        const GridParameters oldMaterial = std::move(material);
        if (std::expected<void, Error> opened = openGrid(getGrid(boundsLower, boundsUpper, stageEdges[stage]), &oldSdf, &oldMaterial); !opened)
            return std::unexpected(std::move(opened.error()));
    }
    return loss.read();
}

std::expected<void, Error> SdfGrid::render(const Scenes::Camera& camera, Core::Image& result) {
    if (camera.width > imageWidth || camera.height > imageHeight)
        if (std::expected<void, Error> opened = openImage(std::max(camera.width, imageWidth), std::max(camera.height, imageHeight)); !opened)
            return opened;
    const SurfaceRendering::Arguments arguments = getArguments(camera);
    CommandList list(*device);
    kernels.recordRender(list, arguments);
    list.download(image, imageReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    std::expected<std::span<const float>, Error> values = imageReadback.read();
    if (!values)
        return std::unexpected(std::move(values.error()));
    std::ranges::copy(values->first(std::size_t{camera.width} * camera.height * 3), result.getPixels().begin());
    return {};
}

Statistics SdfGrid::getStatistics() const {
    const std::size_t floats = sdf.values.getSize() + material.values.getSize() + environment.values.getSize();
    return {grid.size.w, floats * sizeof(float)};
}

void SdfGrid::close() {
    if (device && sdf.values)
        if (std::expected<std::vector<float>, Error> values = downloadSdf(); values) {
            closedSdf = std::move(*values);
            closedGrid = grid;
        }
    sdf = {};
    material = {};
    environment = {};
    environmentRows = {};
    environmentMarginal = {};
    distances = {};
    frozen = {};
    image = {};
    imageGradient = {};
    imageReadback = {};
    kernels.close();
    adam = {};
    imageWidth = 0;
    imageHeight = 0;
}

std::expected<std::optional<TrainedMesh>, Error> SdfGrid::readMesh() {
    if (!device || !sdf.values)
        return std::nullopt;
    std::expected<std::vector<float>, Error> values = downloadSdf();
    if (!values)
        return std::unexpected(std::move(values.error()));
    std::vector<float> materials(material.values.getSize());
    if (std::expected<void, Error> downloaded = material.values.download(materials); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    std::expected<IsoSurface, std::string> surface = extractIsoSurface(*values, grid);
    if (!surface)
        return fail(ErrorCode::InvalidState, std::move(surface.error()));
    TrainedMesh result{.positions = std::move(surface->positions), .triangles = std::move(surface->triangles)};
    const std::size_t vertices = result.positions.size() / 3;
    result.vertexMaterials.reserve(vertices * 6);
    for (std::size_t vertex = 0; vertex < vertices; ++vertex) {
        const auto [red, green, blue, roughness, metallic] =
            sampleMaterial(materials, grid, std::span<const float, 3>(result.positions.data() + vertex * 3, 3));
        result.vertexMaterials.insert(result.vertexMaterials.end(), {red, green, blue, 0.0f, roughness, metallic});
    }
    return result;
}

std::expected<void, std::string> SdfGrid::writeMesh(const std::filesystem::path& path) const {
    if (!closedSdf.empty())
        return writeIsoSurface(closedSdf, closedGrid, path);
    if (!sdf.values)
        return std::unexpected("the SDF grid has no trained SDF to write");
    std::expected<std::vector<float>, Error> values = downloadSdf();
    if (!values)
        return std::unexpected(values.error().message);
    return writeIsoSurface(*values, grid, path);
}

}
