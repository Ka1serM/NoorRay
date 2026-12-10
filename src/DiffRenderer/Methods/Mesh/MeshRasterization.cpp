#include "DiffRenderer/Methods/Mesh/MeshRasterization.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <print>
#include <random>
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
//! nvdiffrec gives each pass the same iterations; the second keeps the topology.
constexpr float remeshEnd = 0.5f;
constexpr float refineEnd = 0.4f;
constexpr float finestFraction = 1.0f / 12.0f;
constexpr float maxTriangles = 400'000.0f;
constexpr float positionRate = 1.0f;
constexpr int textureWarmup = 100;
constexpr std::uint32_t lightSize = 512;
constexpr float smoothWeight = 0.03f;
//! The kd smoothness and the occlusion terms reach their weights after this many iterations of a pass.
constexpr int regularizerRamp = 500;
constexpr float occlusionWeight = 0.001f;
constexpr std::uint32_t materialSeed = 1;
constexpr std::uint32_t textureResolution = 2048;
constexpr float nearFraction = 0.01f;
constexpr float farFraction = 100.0f;

constexpr Description description{
    .id = "mesh",
    .name = "Mesh + PBR (nvdiffrec)",
    .representation = "triangle mesh with PBR materials on each vertex, then mipmapped kd (with alpha), ks and normal textures; a learned environment light",
    .renderer = "hardware rasterizer with depth peeling and analytic antialiasing (nvdiffrast), split-sum image based lighting (nvdiffrec)",
    .discontinuities = "analytic antialiasing of the silhouette edges",
    .reference = "Laine et al. 2020; Nicolet et al. 2021; Munkberg et al. 2022",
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

//! The random start of the materials of nvdiffrec: kd and the roughness and metallic values uniform in their ranges, the occlusion below 0.01.
void randomizeMaterials(SurfaceMesh& mesh, const float minimumRoughness) {
    std::mt19937 random(materialSeed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (std::size_t vertex = 0; vertex < mesh.getVertexCount(); ++vertex) {
        mesh.colors[vertex] = {unit(random), unit(random), unit(random)};
        const float occlusion = 0.01f * unit(random);
        const float roughness = minimumRoughness + (1.0f - minimumRoughness) * unit(random);
        mesh.materials[vertex] = {occlusion, roughness, unit(random)};
    }
}

//! The nine values kd, ks and normal of each texel that TrainedMesh and the OBJ maps hold, and the kd alpha apart.
void splitTexels(const std::span<const float> texels, std::vector<float>& materials, std::vector<float>& alphas) {
    constexpr std::size_t channels = MeshRasterizing::texelChannels;
    const std::size_t count = texels.size() / channels;
    materials.resize(count * 9);
    alphas.resize(count);
    for (std::size_t texel = 0; texel < count; ++texel) {
        const float* value = texels.data() + texel * channels;
        std::copy_n(value + MeshRasterizing::kdOffset, 3, materials.begin() + static_cast<std::ptrdiff_t>(texel * 9));
        std::copy_n(value + MeshRasterizing::ksOffset, 3, materials.begin() + static_cast<std::ptrdiff_t>(texel * 9 + 3));
        std::copy_n(value + MeshRasterizing::normalOffset, 3, materials.begin() + static_cast<std::ptrdiff_t>(texel * 9 + 6));
        alphas[texel] = value[MeshRasterizing::kdOffset + 3];
    }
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

//! The kd alpha that nvdiffrec draws uniformly for each texel when it peels more than one layer.
void randomizeAlpha(std::vector<float>& texels) {
    std::mt19937 random(materialSeed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (std::size_t texel = 0; texel < texels.size() / MeshRasterizing::texelChannels; ++texel)
        texels[texel * MeshRasterizing::texelChannels + MeshRasterizing::kdOffset + 3] = unit(random);
}

}

MeshRasterization::SceneConfig MeshRasterization::findSceneConfig(const std::string_view datasetId) {
    constexpr float nerfLaplace = 3000.0f;
    if (datasetId == "nerf-chair")
        return {.laplaceScale = nerfLaplace};
    if (datasetId == "nerf-drums")
        return {.minimumRoughness = 0.1f, .layers = 4, .laplaceScale = nerfLaplace};
    if (datasetId == "nerf-ficus")
        return {.minimumRoughness = 0.25f, .layers = 8, .laplaceScale = nerfLaplace};
    if (datasetId == "nerf-hotdog")
        return {.minimumRoughness = 0.25f, .laplaceScale = nerfLaplace, .lockLight = true};
    if (datasetId == "nerf-lego")
        return {.minimumRoughness = 0.25f, .laplaceScale = nerfLaplace};
    if (datasetId == "nerf-materials")
        return {.secondRate = 0.003f, .minimumRoughness = 0.1f, .laplaceScale = nerfLaplace, .relativeLaplace = false, .lockLight = true};
    if (datasetId == "nerf-mic")
        return {.minimumRoughness = 0.25f, .layers = 4, .laplaceScale = nerfLaplace};
    if (datasetId == "nerf-ship")
        return {.minimumRoughness = 0.1f, .layers = 4, .laplaceScale = nerfLaplace};
    return {};
}

const Description& MeshRasterization::getDescription() const {
    return description;
}

std::expected<void, Error> MeshRasterization::open(Device& target, const Scenes::Dataset& dataset, const Settings& chosen) {
    device = &target;
    settings = chosen;
    config = findSceneConfig(dataset.id);
    background = dataset.background;
    random.seed(static_cast<std::mt19937::result_type>(settings.seed));
    iteration = 0;
    textureStart = -1;
    lightBuilt = false;
    atlas = {};
    texture.clear();
    std::optional<SurfaceMesh> hull = carveVisualHull(dataset, hullResolution);
    mesh = hull ? std::move(*hull) : makeStartSphere(dataset);
    startLength = getDiagonal(mesh) / startEdgesAcross;
    Remesher(mesh).remesh(startLength, startPasses);
    randomizeMaterials(mesh, config.minimumRoughness);
    area = mesh.getArea();
    std::size_t maxPixels = 0;
    for (const std::vector<Scenes::View>* views : {&dataset.train, &dataset.validation, &dataset.test})
        for (const Scenes::View& view : *views)
            maxPixels = std::max(maxPixels, std::size_t{view.camera.width} * view.camera.height);
    if (std::expected<void, Error> opened =
            rasterizer.open(target, maxPixels, dataset.background, settings.boundaryTerm, nearFraction * dataset.extent, farFraction * dataset.extent);
        !opened)
        return opened;
    if (std::expected<void, Error> opened = optimizer.open(target, {}); !opened)
        return opened;
    if (std::expected<void, Error> opened = materialAdam.open(target, {.epsilon = 1e-8f}); !opened)
        return opened;
    if (std::expected<void, Error> opened = light.open(target, lightSize); !opened)
        return opened;
    rasterizer.setLight(light.getLight());
    rasterizer.setMinimumRoughness(config.minimumRoughness);
    rasterizer.setRelativeLaplacian(config.relativeLaplace);
    return setMesh();
}

std::expected<void, Error> MeshRasterization::setMesh() {
    if (std::expected<void, Error> uploaded = rasterizer.upload(mesh); !uploaded)
        return uploaded;
    if (std::expected<void, Error> set = optimizer.setMesh(mesh); !set)
        return set;
    return restartMaterialMoments(mesh.getVertexCount() * MeshRasterizing::vertexChannels);
}

std::expected<void, Error> MeshRasterization::restartPositionMoments() {
    const std::size_t count = mesh.getVertexCount() * 3;
    for (std::expected<void, Error> step :
         {positionFirst.open(*device, count), positionSecond.open(*device, count), positionFirst.clear(), positionSecond.clear()})
        if (!step)
            return step;
    positionStep = 0;
    return {};
}

std::expected<void, Error> MeshRasterization::restartMaterialMoments(const std::size_t count) {
    const std::vector<float> zeros(count, 0.0f);
    for (std::expected<void, Error> step :
         {materialFirst.open(*device, count), materialSecond.open(*device, count), materialFirst.upload(zeros), materialSecond.upload(zeros)})
        if (!step)
            return step;
    materialStep = 0;
    return {};
}

int MeshRasterization::getPassIteration() const {
    return iteration - (textureStart >= 0 ? textureStart : 0);
}

int MeshRasterization::getPassLength() const {
    const int lastRemesh = static_cast<int>(remeshEnd * static_cast<float>(settings.iterations));
    return std::max(1, textureStart >= 0 ? settings.iterations - textureStart : lastRemesh);
}

float MeshRasterization::getSchedule() const {
    const int warmup = textureStart >= 0 ? textureWarmup : 0;
    const int passIteration = getPassIteration();
    if (passIteration < warmup)
        return static_cast<float>(passIteration) / static_cast<float>(warmup);
    return std::pow(10.0f, -static_cast<float>(passIteration - warmup) / static_cast<float>(getPassLength()));
}

MeshRasterizing::Weights MeshRasterization::getWeights(const Target& target) const {
    const Scenes::Camera& camera = target.view->camera;
    const auto pixels = static_cast<float>(std::size_t{camera.width} * camera.height);
    const float ramp = std::min(1.0f, static_cast<float>(getPassIteration()) / static_cast<float>(regularizerRamp));
    MeshRasterizing::Weights weights{.smooth = smoothWeight * ramp / pixels, .occlusion = occlusionWeight * ramp / pixels};
    if (!target.view->alpha.empty())
        weights.alpha = 1.0f / pixels;
    if (textureStart < 0)
        return weights;
    const float progress = static_cast<float>(getPassIteration()) / static_cast<float>(getPassLength());
    weights.laplace = config.laplaceScale * std::max(0.0f, 1.0f - progress) / (3.0f * static_cast<float>(rasterizer.getVertexCount()));
    return weights;
}

float MeshRasterization::getTargetLength() const {
    const float progress = std::min(1.0f, static_cast<float>(iteration) / (refineEnd * static_cast<float>(settings.iterations)));
    const float scheduled = startLength * std::pow(finestFraction, progress);
    const float budget = std::sqrt(area / (maxTriangles * std::sqrt(3.0f) / 4.0f));
    return std::max(scheduled, budget);
}

std::expected<void, Error> MeshRasterization::remesh() {
    if (std::expected<void, Error> downloaded = rasterizer.download(mesh); !downloaded)
        return downloaded;
    area = mesh.getArea();
    Remesher(mesh).remesh(getTargetLength(), remeshPasses);
    return setMesh();
}

std::expected<void, Error> MeshRasterization::startTexture() {
    std::expected<TextureAtlas, std::string> unwrapped = unwrapMesh(mesh, textureResolution);
    if (!unwrapped)
        return fail(ErrorCode::InvalidState, std::move(unwrapped.error()));
    atlas = std::move(*unwrapped);
    const std::vector<float> kd = bakeVertexValues(mesh, atlas, mesh.colors);
    const std::vector<float> ks = bakeVertexValues(mesh, atlas, mesh.materials);
    std::vector<float> texels(atlas.getTexelCount() * MeshRasterizing::texelChannels);
    for (std::size_t texel = 0; texel < atlas.getTexelCount(); ++texel) {
        float* value = texels.data() + texel * MeshRasterizing::texelChannels;
        std::copy_n(kd.begin() + static_cast<std::ptrdiff_t>(texel * 3), 3, value + MeshRasterizing::kdOffset);
        value[MeshRasterizing::kdOffset + 3] = 1.0f;
        std::copy_n(ks.begin() + static_cast<std::ptrdiff_t>(texel * 3), 3, value + MeshRasterizing::ksOffset);
        std::ranges::copy(std::array{0.0f, 0.0f, 1.0f}, value + MeshRasterizing::normalOffset);
    }
    if (config.layers > 1)
        randomizeAlpha(texels);
    for (std::expected<void, Error> step :
         {rasterizer.setTexture(atlas, texels), rasterizer.setLayers(config.layers), light.restartMoments(), restartPositionMoments()})
        if (!step)
            return step;
    textureStart = iteration;
    return restartMaterialMoments(texels.size());
}

std::expected<double, Error> MeshRasterization::step(const Target& target, Training::Loss& loss) {
    const Scenes::Camera& camera = target.view->camera;
    const bool textured = textureStart >= 0;
    const bool lightTrained = !(textured && config.lockLight);
    float3 viewBackground = background;
    //! nvdiffrec trains on a random background behind the views with alpha.
    if (!target.view->alpha.empty()) {
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        viewBackground = {unit(random), unit(random), unit(random)};
    }
    rasterizer.setBackground(viewBackground);
    rasterizer.setTarget(target.image);
    rasterizer.setRegularizers(static_cast<std::uint32_t>(iteration), getWeights(target));
    CommandList list(*device);
    light.recordBuild(list);
    light.recordClearGradients(list);
    if (std::expected<void, Error> recorded = rasterizer.recordForward(list, camera); !recorded)
        return std::unexpected(std::move(recorded.error()));
    const float3 shift{viewBackground.x - background.x, viewBackground.y - background.y, viewBackground.z - background.z};
    loss.record(list, rasterizer.getImage(), target.image, rasterizer.getImageGradient(), camera.width, camera.height, shift);
    rasterizer.recordBackward(list);
    if (lightTrained)
        light.recordBackward(list);
    const float schedule = getSchedule();
    const float rate = (textured ? config.secondRate : config.firstRate) * schedule * settings.learningRateScale;
    materialAdam.record(list,
                        {textured ? rasterizer.getTexels() : rasterizer.getVertexMaterials(),
                         textured ? rasterizer.getTexelGradient() : rasterizer.getVertexMaterialGradient(), materialFirst.getPtr(), materialSecond.getPtr(),
                         textured ? rasterizer.getTexelValueCount() : rasterizer.getVertexCount() * MeshRasterizing::vertexChannels, rate},
                        ++materialStep);
    rasterizer.recordClamp(list);
    if (lightTrained)
        light.recordStep(list, materialAdam, rate);
    lightBuilt = false;
    if (textured)
        materialAdam.record(list,
                            {rasterizer.getPositions(), rasterizer.getPositionGradient(), positionFirst.getPtr(), positionSecond.getPtr(),
                             rasterizer.getVertexCount() * 3, rate},
                            ++positionStep);
    else
        optimizer.record(list, rasterizer.getPositions(), rasterizer.getPositionGradient(),
                         positionRate * schedule * getTargetLength() * settings.learningRateScale);
    loss.recordReadback(list);
    if (std::expected<void, Error> submitted = submit(*device, std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::expected<double, Error> value = loss.read();
    if (!value)
        return value;
    ++iteration;
    const int lastRemesh = static_cast<int>(remeshEnd * static_cast<float>(settings.iterations));
    const int interval = std::max(1, lastRemesh / remeshCount);
    if (textured || iteration % interval != 0 || iteration > lastRemesh)
        return value;
    atlas = {};
    if (std::expected<void, Error> remeshed = remesh(); !remeshed)
        return std::unexpected(std::move(remeshed.error()));
    if (iteration + interval <= lastRemesh)
        return value;
    if (std::expected<void, Error> started = startTexture(); !started)
        return std::unexpected(std::move(started.error()));
    return value;
}

std::expected<void, Error> MeshRasterization::render(const Scenes::Camera& camera, Core::Image& image) {
    if (!lightBuilt) {
        CommandList list(*device);
        light.recordBuild(list);
        if (std::expected<void, Error> submitted = submit(*device, std::move(list)); !submitted)
            return submitted;
        lightBuilt = true;
    }
    rasterizer.setBackground(background);
    return rasterizer.render(camera, image);
}

Statistics MeshRasterization::getStatistics() const {
    const std::size_t vertices = rasterizer.getVertexCount();
    const std::size_t triangles = rasterizer.getTriangleCount();
    const std::size_t textureBytes =
        std::size_t{rasterizer.getTexelValueCount()} * sizeof(float) + atlas.uvs.size() * sizeof(float2) + atlas.uvTriangles.size() * sizeof(std::uint32_t);
    const std::size_t vertexBytes = vertices * (3 + (rasterizer.getTexelValueCount() > 0 ? 0 : MeshRasterizing::vertexChannels)) * sizeof(float);
    return {triangles, vertexBytes + triangles * 6 * sizeof(std::uint32_t) + textureBytes + light.getByteCount()};
}

void MeshRasterization::close() {
    if (device && rasterizer.getVertexCount() > 0)
        if (std::expected<void, Error> downloaded = download(mesh, texture); !downloaded)
            std::println(stderr, "the trained mesh does not download: {}", downloaded.error().message);
    rasterizer.close();
    optimizer.close();
    light.close();
    materialAdam = {};
    materialFirst = {};
    materialSecond = {};
    positionFirst = {};
    positionSecond = {};
    device = nullptr;
}

std::expected<std::optional<TrainedMesh>, Error> MeshRasterization::readMesh() {
    if (!device || rasterizer.getVertexCount() == 0)
        return std::nullopt;
    SurfaceMesh trained;
    std::vector<float> texels;
    if (std::expected<void, Error> downloaded = download(trained, texels); !downloaded)
        return std::unexpected(std::move(downloaded.error()));
    TrainedMesh result;
    result.positions.reserve(trained.getVertexCount() * 3);
    for (const Vector3 position : trained.positions)
        result.positions.insert(result.positions.end(), {position.x, position.y, position.z});
    result.triangles = std::move(trained.triangles);
    if (texels.empty()) {
        result.vertexMaterials.reserve(trained.getVertexCount() * MeshRasterizing::vertexChannels);
        for (std::size_t vertex = 0; vertex < trained.getVertexCount(); ++vertex) {
            const Vector3 kd = trained.colors[vertex];
            const Vector3 ks = trained.materials[vertex];
            result.vertexMaterials.insert(result.vertexMaterials.end(), {kd.x, kd.y, kd.z, ks.x, ks.y, ks.z});
        }
        return result;
    }
    result.uvs.reserve(atlas.uvs.size() * 2);
    for (const float2 uv : atlas.uvs)
        result.uvs.insert(result.uvs.end(), {uv.x, uv.y});
    result.uvTriangles = atlas.uvTriangles;
    result.textureWidth = atlas.width;
    result.textureHeight = atlas.height;
    splitTexels(texels, result.texels, result.texelAlphas);
    if (rasterizer.getLayerCount() <= 1)
        result.texelAlphas.clear();
    return result;
}

std::expected<void, Error> MeshRasterization::download(SurfaceMesh& trained, std::vector<float>& texels) const {
    if (std::expected<void, Error> downloaded = rasterizer.download(trained); !downloaded)
        return downloaded;
    texels.resize(atlas.getTexelCount() * MeshRasterizing::texelChannels);
    if (texels.empty())
        return {};
    return rasterizer.downloadTexture(texels);
}

std::expected<void, std::string> MeshRasterization::writeMesh(const std::filesystem::path& path) const {
    if (!device)
        return writeTrainedMesh(mesh, texture, path);
    SurfaceMesh trained = mesh;
    std::vector<float> texels;
    if (std::expected<void, Error> downloaded = download(trained, texels); !downloaded)
        return std::unexpected(std::move(downloaded.error().message));
    return writeTrainedMesh(trained, texels, path);
}

std::expected<void, std::string> MeshRasterization::writeTrainedMesh(const SurfaceMesh& trained, const std::span<const float> texels,
                                                                     const std::filesystem::path& path) const {
    if (texels.empty())
        return std::unexpected("the mesh has no trained texture to write");
    std::vector<float> materials;
    std::vector<float> alphas;
    splitTexels(texels, materials, alphas);
    if (config.layers <= 1)
        alphas.clear();
    return saveTexturedObj(trained, atlas, materials, alphas, path);
}

}
