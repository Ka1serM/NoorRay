#include "DiffRenderer/Methods/PathTraced/PathTracedMesh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <print>
#include <utility>

#include "DiffRenderer/Methods/Mesh/Remesher.h"
#include "DiffRenderer/Methods/Mesh/VisualHull.h"

namespace DiffRenderer::Methods {

using namespace NoorRHI;

namespace {

constexpr int hullResolution = 160;
constexpr int sphereSubdivisions = 4;
constexpr float startEdgesAcross = 64.0f;
constexpr int startPasses = 6;
constexpr int remeshPasses = 3;
constexpr int remeshCount = 20;
constexpr float remeshEnd = 0.5f;
constexpr float refineEnd = 0.4f;
constexpr float finestFraction = 1.0f / 12.0f;
constexpr float maxTriangles = 400'000.0f;
constexpr float positionRate = 1.0f;
constexpr std::array<float, 2> materialRates{0.03f, 0.01f};
constexpr int textureWarmup = 100;
constexpr float finalDecay = 0.1f;
constexpr std::uint32_t textureResolution = 1024;
constexpr std::uint32_t environmentWidth = 256;
constexpr std::uint32_t environmentHeight = 128;
constexpr float environmentStart = 0.5f;
constexpr int rebuildInterval = 100;
constexpr std::uint32_t texelValues = 9;
//! The defaults of the principled BSDF of Mitsuba: base_color 0.5, spec_trans 0, roughness 0.5 and metallic 0.
constexpr Vector3 startColor{0.5f, 0.5f, 0.5f};
constexpr Vector3 startShape{0.0f, 0.5f, 0.0f};
constexpr TraceBudget traceBudget{};

constexpr Description description{
    .id = "mesh-pt",
    .name = "Mesh + principled BSDF, path traced (PRB + projective sampling)",
    .representation = "triangle mesh with a principled BSDF on each vertex, then in a texture; a learned latitude-longitude environment",
    .renderer = "unidirectional path tracer with next event estimation and MIS; path replay backpropagation for the interior derivatives",
    .discontinuities = "projective sampling of the primary and indirect silhouettes with a guiding octree (Mitsuba 3 prb_projective)",
    .reference = "Vicini et al. 2021; Zhang et al. 2023; Nicolet et al. 2021",
    .scene = true,
    .object = true,
    .volume = false,
    .hasBoundaryTerm = true,
    .result = Result::Mesh,
};

std::expected<void, Error> submit(Device& device, CommandList&& list) {
    std::expected<Token, Error> token = device.submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device.wait(*token);
}

SurfaceMesh makeStartSphere(const Scenes::Dataset& dataset) {
    const Vector3 center{dataset.center.x, dataset.center.y, dataset.center.z};
    std::vector<float> distances;
    distances.reserve(dataset.points.positions.size());
    for (const float3 point : dataset.points.positions)
        distances.push_back((Vector3{point.x, point.y, point.z} - center).getLength());
    float radius = 0.25f * dataset.extent;
    if (!distances.empty()) {
        const auto middle = distances.begin() + static_cast<std::ptrdiff_t>(distances.size() / 2);
        std::ranges::nth_element(distances, middle);
        radius = *middle;
    }
    return makeIcosphere(center, radius, sphereSubdivisions);
}

float getDiagonal(const SurfaceMesh& mesh) {
    Vector3 low{1e30f, 1e30f, 1e30f};
    Vector3 high{-1e30f, -1e30f, -1e30f};
    for (const Vector3 point : mesh.positions) {
        low = {std::min(low.x, point.x), std::min(low.y, point.y), std::min(low.z, point.z)};
        high = {std::max(high.x, point.x), std::max(high.y, point.y), std::max(high.z, point.z)};
    }
    return (high - low).getLength();
}

std::size_t getMaxPixels(const Scenes::Dataset& dataset) {
    std::size_t pixels = 0;
    for (const std::vector<Scenes::View>* views : {&dataset.train, &dataset.validation, &dataset.test})
        for (const Scenes::View& view : *views)
            pixels = std::max(pixels, std::size_t{view.camera.width} * view.camera.height);
    return pixels;
}

}

const Description& PathTracedMesh::getDescription() const {
    return description;
}

std::expected<void, Error> PathTracedMesh::open(Device& target, const Scenes::Dataset& dataset, const Settings& chosen) {
    device = &target;
    settings = chosen;
    iteration = 0;
    textureStart = -1;
    atlas = {};
    texture.clear();
    std::optional<SurfaceMesh> hull = carveVisualHull(dataset, hullResolution);
    mesh = hull ? std::move(*hull) : makeStartSphere(dataset);
    startLength = getDiagonal(mesh) / startEdgesAcross;
    Remesher(mesh).remesh(startLength, startPasses);
    std::ranges::fill(mesh.colors, startColor);
    std::ranges::fill(mesh.materials, startShape);
    area = mesh.getArea();
    if (std::expected<void, Error> opened = tracer.open(target, getMaxPixels(dataset), traceBudget.continuous, dataset.background); !opened)
        return opened;
    if (std::expected<void, Error> opened = optimizer.open(target, {}); !opened)
        return opened;
    if (std::expected<void, Error> opened = adam.open(target, {.epsilon = 1e-8f}); !opened)
        return opened;
    const std::vector<float> environment(std::size_t{environmentWidth} * environmentHeight * 3, environmentStart);
    if (std::expected<void, Error> set = tracer.setEnvironment(environmentWidth, environmentHeight, environment); !set)
        return set;
    if (std::expected<void, Error> restarted = restartMoments(environmentFirst, environmentSecond, environment.size()); !restarted)
        return restarted;
    environmentStep = 0;
    return setMesh();
}

std::expected<void, Error> PathTracedMesh::setMesh() {
    if (std::expected<void, Error> uploaded = tracer.upload(mesh); !uploaded)
        return uploaded;
    if (std::expected<void, Error> set = optimizer.setMesh(mesh); !set)
        return set;
    materialStep = 0;
    return restartMoments(materialFirst, materialSecond, tracer.getMaterialValueCount());
}

std::expected<void, Error> PathTracedMesh::restartMoments(Buffer<float>& first, Buffer<float>& second, const std::size_t count) {
    const std::vector<float> zeros(count, 0.0f);
    for (std::expected<void, Error> step : {first.open(*device, count), second.open(*device, count), first.upload(zeros), second.upload(zeros)})
        if (!step)
            return step;
    return {};
}

float PathTracedMesh::getSchedule() const {
    const int lastRemesh = static_cast<int>(remeshEnd * static_cast<float>(settings.iterations));
    const bool textured = textureStart >= 0;
    const int start = textured ? textureStart : 0;
    const int warmup = textured ? textureWarmup : 0;
    const int length = std::max(1, (textured ? settings.iterations : lastRemesh) - start - warmup);
    const int passIteration = iteration - start;
    if (passIteration < warmup)
        return static_cast<float>(passIteration) / static_cast<float>(warmup);
    return std::pow(finalDecay, static_cast<float>(passIteration - warmup) / static_cast<float>(length));
}

float PathTracedMesh::getTargetLength() const {
    const float progress = std::min(1.0f, static_cast<float>(iteration) / (refineEnd * static_cast<float>(settings.iterations)));
    const float scheduled = startLength * std::pow(finestFraction, progress);
    const float budget = std::sqrt(area / (maxTriangles * std::sqrt(3.0f) / 4.0f));
    return std::max(scheduled, budget);
}

std::uint32_t PathTracedMesh::getSeed() const {
    return static_cast<std::uint32_t>(settings.seed * 0x9e3779b9u) + static_cast<std::uint32_t>(iteration);
}

std::expected<void, Error> PathTracedMesh::remesh() {
    if (std::expected<void, Error> downloaded = tracer.download(mesh); !downloaded)
        return downloaded;
    area = mesh.getArea();
    Remesher(mesh).remesh(getTargetLength(), remeshPasses);
    return setMesh();
}

std::expected<void, Error> PathTracedMesh::startTexture() {
    std::expected<TextureAtlas, std::string> unwrapped = unwrapMesh(mesh, textureResolution);
    if (!unwrapped)
        return fail(ErrorCode::InvalidState, std::move(unwrapped.error()));
    atlas = std::move(*unwrapped);
    const std::vector<float> colors = bakeVertexValues(mesh, atlas, mesh.colors);
    const std::vector<float> shapes = bakeVertexValues(mesh, atlas, mesh.materials);
    std::vector<float> texels(atlas.getTexelCount() * ProjectiveTracing::materialChannels);
    for (std::size_t texel = 0; texel < atlas.getTexelCount(); ++texel) {
        float* value = texels.data() + texel * ProjectiveTracing::materialChannels;
        std::copy_n(colors.begin() + static_cast<std::ptrdiff_t>(texel * 3), 3, value);
        std::copy_n(shapes.begin() + static_cast<std::ptrdiff_t>(texel * 3), 3, value + 3);
    }
    if (std::expected<void, Error> set = tracer.setTexture(atlas, texels); !set)
        return set;
    textureStart = iteration;
    materialStep = 0;
    environmentStep = 0;
    if (std::expected<void, Error> restarted = restartMoments(environmentFirst, environmentSecond, tracer.getEnvironmentValueCount()); !restarted)
        return restarted;
    return restartMoments(materialFirst, materialSecond, texels.size());
}

std::expected<double, Error> PathTracedMesh::step(const Target& target, Training::Loss& loss) {
    const Scenes::Camera& camera = target.view->camera;
    const std::uint32_t seed = getSeed();
    TraceBudget budget = traceBudget;
    budget.boundary = settings.boundaryTerm;
    if (budget.boundary)
        if (std::expected<void, Error> prepared = tracer.prepareGuiding(camera, seed); !prepared)
            return std::unexpected(std::move(prepared.error()));
    CommandList list(*device);
    if (std::expected<void, Error> recorded = tracer.recordForward(list, camera, seed, budget.continuous); !recorded)
        return std::unexpected(std::move(recorded.error()));
    loss.record(list, tracer.getImage(), target.image, tracer.getImageGradient(), camera.width, camera.height);
    tracer.recordBackward(list, budget);
    const float rate = materialRates[textureStart >= 0 ? 1 : 0] * getSchedule() * settings.learningRateScale;
    adam.record(list,
                {tracer.getMaterials(), tracer.getMaterialGradient(), materialFirst.getPtr(), materialSecond.getPtr(), tracer.getMaterialValueCount(), rate},
                ++materialStep);
    adam.record(list,
                {tracer.getEnvironment(), tracer.getEnvironmentGradient(), environmentFirst.getPtr(), environmentSecond.getPtr(),
                 tracer.getEnvironmentValueCount(), rate},
                ++environmentStep);
    tracer.recordClamp(list);
    optimizer.record(list, tracer.getPositions(), tracer.getPositionGradient(), positionRate * getSchedule() * getTargetLength() * settings.learningRateScale);
    loss.recordReadback(list);
    if (std::expected<void, Error> submitted = submit(*device, std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::expected<double, Error> value = loss.read();
    if (!value)
        return value;
    ++iteration;
    if (std::expected<void, Error> updated = tracer.updateScene(iteration % rebuildInterval == 0); !updated)
        return std::unexpected(std::move(updated.error()));
    const int lastRemesh = static_cast<int>(remeshEnd * static_cast<float>(settings.iterations));
    const int interval = std::max(1, lastRemesh / remeshCount);
    if (iteration % interval != 0 || iteration > lastRemesh)
        return value;
    atlas = {};
    if (std::expected<void, Error> remeshed = remesh(); !remeshed)
        return std::unexpected(std::move(remeshed.error()));
    if (iteration + interval <= lastRemesh)
        return value;
    if (std::expected<void, Error> textured = startTexture(); !textured)
        return std::unexpected(std::move(textured.error()));
    return value;
}

std::expected<void, Error> PathTracedMesh::render(const Scenes::Camera& camera, Core::Image& image) {
    return tracer.render(camera, traceBudget.continuous, image);
}

Statistics PathTracedMesh::getStatistics() const {
    const std::size_t triangles = tracer.getTriangleCount();
    const std::size_t bytes = (std::size_t{tracer.getVertexCount()} * 3 + tracer.getMaterialValueCount() + tracer.getEnvironmentValueCount()) * sizeof(float)
                              + triangles * 3 * sizeof(std::uint32_t) + atlas.uvs.size() * sizeof(float2) + atlas.uvTriangles.size() * sizeof(std::uint32_t);
    return {triangles, bytes};
}

void PathTracedMesh::close() {
    if (device && tracer.getVertexCount() > 0)
        if (std::expected<void, Error> downloaded = download(mesh, texture); !downloaded)
            std::println(stderr, "the trained mesh does not download: {}", downloaded.error().message);
    tracer.close();
    optimizer.close();
    adam = {};
    materialFirst = {};
    materialSecond = {};
    environmentFirst = {};
    environmentSecond = {};
    device = nullptr;
}

std::expected<void, Error> PathTracedMesh::download(SurfaceMesh& trained, std::vector<float>& texels) const {
    if (std::expected<void, Error> downloaded = tracer.download(trained); !downloaded)
        return downloaded;
    texels.clear();
    if (textureStart < 0)
        return {};
    std::vector<float> values(tracer.getMaterialValueCount());
    if (std::expected<void, Error> downloaded = tracer.downloadTexture(values); !downloaded)
        return downloaded;
    texels.reserve(atlas.getTexelCount() * texelValues);
    for (std::size_t texel = 0; texel < atlas.getTexelCount(); ++texel) {
        const float* value = values.data() + texel * ProjectiveTracing::materialChannels;
        texels.insert(texels.end(), value, value + ProjectiveTracing::materialChannels);
        texels.insert(texels.end(), {0.0f, 0.0f, 1.0f});
    }
    return {};
}

std::expected<std::optional<TrainedMesh>, Error> PathTracedMesh::readMesh() {
    if (!device || tracer.getVertexCount() == 0)
        return std::nullopt;
    SurfaceMesh trained;
    std::vector<float> texels;
    if (std::expected<void, Error> downloaded = download(trained, texels); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    TrainedMesh result{.shading = MeshShading::TransmissionRoughnessMetallic};
    result.positions.reserve(trained.getVertexCount() * 3);
    for (const Vector3 position : trained.positions)
        result.positions.insert(result.positions.end(), {position.x, position.y, position.z});
    result.triangles = std::move(trained.triangles);
    if (texels.empty()) {
        result.vertexMaterials.reserve(trained.getVertexCount() * ProjectiveTracing::materialChannels);
        for (std::size_t vertex = 0; vertex < trained.getVertexCount(); ++vertex) {
            const Vector3 color = trained.colors[vertex];
            const Vector3 shape = trained.materials[vertex];
            result.vertexMaterials.insert(result.vertexMaterials.end(), {color.x, color.y, color.z, shape.x, shape.y, shape.z});
        }
        return result;
    }
    result.uvs.reserve(atlas.uvs.size() * 2);
    for (const float2 uv : atlas.uvs)
        result.uvs.insert(result.uvs.end(), {uv.x, uv.y});
    result.uvTriangles = atlas.uvTriangles;
    result.textureWidth = atlas.width;
    result.textureHeight = atlas.height;
    result.texels = std::move(texels);
    return result;
}

std::expected<void, std::string> PathTracedMesh::writeMesh(const std::filesystem::path& path) const {
    SurfaceMesh trained = mesh;
    std::vector<float> texels = texture;
    if (device)
        if (std::expected<void, Error> downloaded = download(trained, texels); !downloaded)
            return std::unexpected(std::move(downloaded.error().message));
    if (texels.empty())
        return std::unexpected("the mesh has no trained texture to write");
    return saveTexturedObj(trained, atlas, texels, {}, path);
}

}
