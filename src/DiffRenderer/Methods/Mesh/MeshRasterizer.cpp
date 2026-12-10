#include "DiffRenderer/Methods/Mesh/MeshRasterizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <utility>
#include <vector>

#include "MeshRasterizing.slang.h"

namespace DiffRenderer::Methods {

using namespace NoorRHI;

namespace {

std::span<const float> asFloats(const std::span<const Vector3> vectors) {
    return {reinterpret_cast<const float*>(vectors.data()), vectors.size() * 3};
}

std::span<float> asWritableFloats(const std::span<Vector3> vectors) {
    return {reinterpret_cast<float*>(vectors.data()), vectors.size() * 3};
}

constexpr std::uint32_t splitSumSamples = 1024;

//! The radical inverse in base 2, the second coordinate of the Hammersley set.
double getRadicalInverse(std::uint32_t bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return static_cast<double>(bits) / 4294967296.0;
}

//! The F0 scale and bias of the GGX split sum with the height correlated Smith term and alpha = roughness^2, as bsdf_256_256.bin of nvdiffrec.
float2 integrateSplitSum(const double cosine, const double roughness) {
    const double alpha = roughness * roughness;
    const double alphaSquared = alpha * alpha;
    const double sine = std::sqrt(1.0 - cosine * cosine);
    double scale = 0.0;
    double bias = 0.0;
    for (std::uint32_t sample = 0; sample < splitSumSamples; ++sample) {
        const double u = static_cast<double>(sample) / splitSumSamples;
        const double v = getRadicalInverse(sample);
        const double phi = 2.0 * std::numbers::pi * u;
        const double hz = std::sqrt((1.0 - v) / (1.0 + (alphaSquared - 1.0) * v));
        const double hr = std::sqrt(1.0 - hz * hz);
        const double hx = hr * std::cos(phi);
        const double viewHalf = sine * hx + cosine * hz;
        const double lightZ = 2.0 * viewHalf * hz - cosine;
        if (lightZ <= 0.0)
            continue;
        const double visibleView = lightZ * std::sqrt(cosine * cosine * (1.0 - alphaSquared) + alphaSquared);
        const double visibleLight = cosine * std::sqrt(lightZ * lightZ * (1.0 - alphaSquared) + alphaSquared);
        const double shadowing = 2.0 * cosine * lightZ / (visibleView + visibleLight);
        const double weight = shadowing * std::max(viewHalf, 0.0) / (hz * cosine);
        const double fresnel = std::pow(1.0 - std::max(viewHalf, 0.0), 5.0);
        scale += (1.0 - fresnel) * weight;
        bias += fresnel * weight;
    }
    return {static_cast<float>(scale / splitSumSamples), static_cast<float>(bias / splitSumSamples)};
}

std::vector<float2> makeSplitSum() {
    constexpr std::uint32_t size = MeshRasterizing::splitSumSize;
    std::vector<float2> table(std::size_t{size} * size);
    for (std::uint32_t row = 0; row < size; ++row)
        for (std::uint32_t column = 0; column < size; ++column)
            table[std::size_t{row} * size + column] = integrateSplitSum((column + 0.5) / size, (row + 0.5) / size);
    return table;
}

std::vector<float> interleave(const SurfaceMesh& mesh) {
    std::vector<float> values(mesh.getVertexCount() * MeshRasterizing::vertexChannels);
    for (std::size_t vertex = 0; vertex < mesh.getVertexCount(); ++vertex) {
        const Vector3 kd = mesh.colors[vertex];
        const Vector3 ks = mesh.materials[vertex];
        std::ranges::copy(std::array{kd.x, kd.y, kd.z, ks.x, ks.y, ks.z},
                          values.begin() + static_cast<std::ptrdiff_t>(vertex * MeshRasterizing::vertexChannels));
    }
    return values;
}

float linearFromSrgb(const float value) {
    return value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
}

//! The uniform weight of laplace_regularizer_const of nvdiffrec: twice the incident triangle count, at least one.
std::vector<float> countLaplaceNorms(const SurfaceMesh& mesh) {
    std::vector<float> norms(mesh.getVertexCount(), 0.0f);
    for (const std::uint32_t vertex : mesh.triangles)
        norms[vertex] += 2.0f;
    for (float& norm : norms)
        norm = std::max(norm, 1.0f);
    return norms;
}

//! The mip chain of texture2d_mip of nvdiffrec: each level halves the one before it while both sides are above one texel.
std::vector<uint4> makeMipLevels(const std::uint32_t width, const std::uint32_t height) {
    std::vector<uint4> levels{{width, height, 0, 0}};
    while (levels.back().x > 1 && levels.back().y > 1) {
        const uint4 last = levels.back();
        levels.push_back({last.x / 2, last.y / 2, last.z + last.x * last.y, 0});
    }
    return levels;
}

std::expected<void, Error> submit(Device& device, CommandList&& list) {
    std::expected<Token, Error> token = device.submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device.wait(*token);
}

}

std::expected<void, Error> MeshRasterizer::open(Device& target, const std::size_t pixels, const float3 background, const bool antialiasing,
                                                const float nearDistance, const float farDistance) {
    device = &target;
    maxPixels = pixels;
    nearPlane = nearDistance;
    farPlane = farDistance;
    for (auto [pipeline, shader] :
         std::array<std::pair<ComputePipeline*, const Shader*>, 23>{{{&clear, &MeshRasterizing::clear},
                                                                     {&project, &MeshRasterizing::projectVertices},
                                                                     {&accumulateNormals, &MeshRasterizing::accumulateNormals},
                                                                     {&finishNormals, &MeshRasterizing::finishNormals},
                                                                     {&buildMips, &MeshRasterizing::buildMips},
                                                                     {&resolve, &MeshRasterizing::resolve},
                                                                     {&shade, &MeshRasterizing::shadePixels},
                                                                     {&composite, &MeshRasterizing::composite},
                                                                     {&antialias, &MeshRasterizing::antialias},
                                                                     {&finish, &MeshRasterizing::finish},
                                                                     {&startBackward, &MeshRasterizing::startBackward},
                                                                     {&antialiasBackward, &MeshRasterizing::antialiasBackward},
                                                                     {&compositeBackward, &MeshRasterizing::compositeBackward},
                                                                     {&shadeBackward, &MeshRasterizing::shadeBackward},
                                                                     {&tangentBackward, &MeshRasterizing::tangentBackward},
                                                                     {&normalBackward, &MeshRasterizing::normalBackward},
                                                                     {&faceBackward, &MeshRasterizing::faceBackward},
                                                                     {&spreadMips, &MeshRasterizing::spreadMips},
                                                                     {&accumulateLaplacian, &MeshRasterizing::accumulateLaplacian},
                                                                     {&laplacianBackward, &MeshRasterizing::laplacianBackward},
                                                                     {&clampMaterials, &MeshRasterizing::clampMaterials},
                                                                     {&gatherGradients, &MeshRasterizing::gatherGradients},
                                                                     {&gatherTexelGradients, &MeshRasterizing::gatherTexelGradients}}})
        if (std::expected<void, Error> opened = pipeline->open(target, *shader); !opened)
            return opened;
    const GraphicsPipelineDesc rasterDesc{.vertex = MeshRasterizing::rasterVertex,
                                          .fragment = MeshRasterizing::rasterFragment,
                                          .state = {.cull = CullMode::None, .depthCompare = CompareOp::Less, .depthTest = true, .depthWrite = true},
                                          .colorFormat = ImageFormat::Rg32Float,
                                          .depthFormat = ImageFormat::D32Float};
    if (std::expected<void, Error> opened = raster.open(target, rasterDesc); !opened)
        return opened;
    for (std::expected<void, Error> step : {peelDepth.open(target, maxPixels), image.open(target, maxPixels * 3), imageGradient.open(target, maxPixels * 3),
                                            splitSum.open(target, std::size_t{MeshRasterizing::splitSumSize} * MeshRasterizing::splitSumSize)})
        if (!step)
            return step;
    if (std::expected<void, Error> uploaded = splitSum.upload(makeSplitSum()); !uploaded)
        return uploaded;
    arguments = {};
    setBackground(background);
    arguments.peelDepth = peelDepth.getPtr();
    arguments.image = image.getPtr();
    arguments.imageGradient = imageGradient.getPtr();
    arguments.splitSum = splitSum.getPtr();
    arguments.antialiasing = antialiasing ? 1u : 0u;
    arguments.minimumRoughness = EnvironmentLight::minimumRoughness;
    arguments.relativeLaplace = 1;
    return setLayers(1);
}

void MeshRasterizer::setBackground(const float3 background) {
    arguments.background = {linearFromSrgb(background.x), linearFromSrgb(background.y), linearFromSrgb(background.z), 0.0f};
}

void MeshRasterizer::setRegularizers(const std::uint32_t seed, const MeshRasterizing::Weights& weights) {
    arguments.seed = seed;
    arguments.weights = weights;
}

std::expected<void, Error> MeshRasterizer::setLayers(const std::uint32_t count) {
    const std::uint32_t layers = std::clamp(count, 1u, MeshRasterizing::maxLayers);
    if (layers == arguments.layerCount)
        return {};
    const std::size_t values = maxPixels * layers;
    for (std::expected<void, Error> step :
         {rasterBuffer.open(*device, values), surface.open(*device, values), regularizers.open(*device, values), blended.open(*device, values),
          compositeBuffer.open(*device, values), compositeGradient.open(*device, values), blendedGradient.open(*device, values),
          surfaceGradient.open(*device, values), regularizerGradient.open(*device, values)})
        if (!step)
            return step;
    arguments.raster = rasterBuffer.getPtr();
    arguments.surface = surface.getPtr();
    arguments.regularizers = regularizers.getPtr();
    arguments.blended = blended.getPtr();
    arguments.composite = compositeBuffer.getPtr();
    arguments.compositeGradient = compositeGradient.getPtr();
    arguments.blendedGradient = blendedGradient.getPtr();
    arguments.surfaceGradient = surfaceGradient.getPtr();
    arguments.regularizerGradient = regularizerGradient.getPtr();
    arguments.layerCount = layers;
    arguments.translucent = layers > 1 ? 1u : 0u;
    return {};
}

void MeshRasterizer::close() {
    *this = MeshRasterizer();
}

std::expected<void, Error> MeshRasterizer::upload(const SurfaceMesh& mesh) {
    const std::size_t vertices = mesh.getVertexCount();
    const std::vector<std::int32_t> oppositeVertices = mesh.findOppositeVertices();
    const std::size_t materialValues = vertices * MeshRasterizing::vertexChannels;
    for (std::expected<void, Error> step : {positions.open(*device, vertices * 3),
                                            vertexMaterials.open(*device, materialValues),
                                            triangles.open(*device, mesh.triangles.size()),
                                            opposites.open(*device, oppositeVertices.size()),
                                            clip.open(*device, vertices),
                                            clipGradient.open(*device, vertices * 4),
                                            vertexMaterialAccumulator.open(*device, materialValues),
                                            positionGradient.open(*device, vertices * 3),
                                            vertexMaterialGradient.open(*device, materialValues),
                                            normalSums.open(*device, vertices * 3),
                                            tangentSums.open(*device, vertices * 3),
                                            normals.open(*device, vertices * 3),
                                            tangents.open(*device, vertices * 3),
                                            normalGradient.open(*device, vertices * 3),
                                            tangentGradient.open(*device, vertices * 3),
                                            normalSumGradient.open(*device, vertices * 3),
                                            tangentSumGradient.open(*device, vertices * 3),
                                            shadingPositionGradient.open(*device, vertices * 3),
                                            anchors.open(*device, vertices * 3),
                                            laplaceNorms.open(*device, vertices),
                                            laplaceTerms.open(*device, vertices * 3)})
        if (!step)
            return step;
    for (std::expected<void, Error> step :
         {positions.upload(asFloats(mesh.positions)), anchors.upload(asFloats(mesh.positions)), vertexMaterials.upload(interleave(mesh)),
          triangles.upload(mesh.triangles), opposites.upload(oppositeVertices), laplaceNorms.upload(countLaplaceNorms(mesh))})
        if (!step)
            return step;
    arguments.positions = positions.getPtr();
    arguments.vertexMaterials = vertexMaterials.getPtr();
    arguments.normalSums = normalSums.getPtr();
    arguments.tangentSums = tangentSums.getPtr();
    arguments.normals = normals.getPtr();
    arguments.tangents = tangents.getPtr();
    arguments.normalGradient = normalGradient.getPtr();
    arguments.tangentGradient = tangentGradient.getPtr();
    arguments.normalSumGradient = normalSumGradient.getPtr();
    arguments.tangentSumGradient = tangentSumGradient.getPtr();
    arguments.shadingPositionGradient = shadingPositionGradient.getPtr();
    arguments.anchors = anchors.getPtr();
    arguments.laplaceNorms = laplaceNorms.getPtr();
    arguments.laplaceTerms = laplaceTerms.getPtr();
    arguments.triangles = triangles.getPtr();
    arguments.opposites = opposites.getPtr();
    arguments.clip = clip.getPtr();
    arguments.clipGradient = clipGradient.getPtr();
    arguments.vertexMaterialAccumulator = vertexMaterialAccumulator.getPtr();
    arguments.positionGradient = positionGradient.getPtr();
    arguments.vertexMaterialGradient = vertexMaterialGradient.getPtr();
    arguments.vertexCount = static_cast<uint>(vertices);
    arguments.triangleCount = static_cast<uint>(mesh.getTriangleCount());
    arguments.textureWidth = 0;
    arguments.textureHeight = 0;
    arguments.mipLevelCount = 0;
    arguments.texelCount = 0;
    mipLevelCount = 0;
    return {};
}

std::expected<void, Error> MeshRasterizer::setTexture(const TextureAtlas& atlas, const std::span<const float> values) {
    if (values.size() != atlas.getTexelCount() * MeshRasterizing::texelChannels)
        return fail(ErrorCode::InvalidArgument, "the texture values do not fit the atlas");
    const std::vector<uint4> levels = makeMipLevels(atlas.width, atlas.height);
    const std::size_t total = std::size_t{levels.back().z} + std::size_t{levels.back().x} * levels.back().y;
    const std::size_t totalValues = total * MeshRasterizing::texelChannels;
    for (std::expected<void, Error> step :
         {uvs.open(*device, atlas.uvs.size()), uvTriangles.open(*device, atlas.uvTriangles.size()), texels.open(*device, totalValues),
          texelAccumulator.open(*device, totalValues), texelGradient.open(*device, values.size()), mipLevels.open(*device, levels.size()),
          uvs.upload(atlas.uvs), uvTriangles.upload(atlas.uvTriangles), texels.upload(values), mipLevels.upload(levels)})
        if (!step)
            return step;
    arguments.uvs = uvs.getPtr();
    arguments.uvTriangles = uvTriangles.getPtr();
    arguments.texels = texels.getPtr();
    arguments.texelAccumulator = texelAccumulator.getPtr();
    arguments.texelGradient = texelGradient.getPtr();
    arguments.mipLevels = mipLevels.getPtr();
    arguments.textureWidth = atlas.width;
    arguments.textureHeight = atlas.height;
    arguments.texelCount = static_cast<uint>(total);
    mipLevelCount = static_cast<std::uint32_t>(levels.size());
    arguments.mipLevelCount = mipLevelCount;
    return {};
}

std::expected<void, Error> MeshRasterizer::downloadTexture(const std::span<float> values) const {
    return texels.download(values);
}

std::expected<void, Error> MeshRasterizer::uploadParameters(const std::span<const float> values, const std::span<const float> materials) {
    if (std::expected<void, Error> uploaded = positions.upload(values); !uploaded)
        return uploaded;
    return arguments.textureWidth > 0 ? texels.upload(materials) : vertexMaterials.upload(materials);
}

std::expected<void, Error> MeshRasterizer::downloadGradients(const std::span<float> values, const std::span<float> materials) const {
    if (std::expected<void, Error> downloaded = positionGradient.download(values); !downloaded)
        return downloaded;
    return arguments.textureWidth > 0 ? texelGradient.download(materials) : vertexMaterialGradient.download(materials);
}

std::expected<void, Error> MeshRasterizer::downloadComposite(const std::span<float4> values) const {
    return compositeBuffer.download(values);
}

std::expected<void, Error> MeshRasterizer::setImageGradient(const std::span<const float> values) {
    return imageGradient.upload(values);
}

std::expected<void, Error> MeshRasterizer::download(SurfaceMesh& mesh) const {
    mesh.positions.resize(arguments.vertexCount);
    mesh.colors.resize(arguments.vertexCount);
    mesh.materials.resize(arguments.vertexCount);
    std::vector<float> values(vertexMaterials.getSize());
    for (std::expected<void, Error> step : {positions.download(asWritableFloats(mesh.positions)), vertexMaterials.download(values)})
        if (!step)
            return step;
    for (std::size_t vertex = 0; vertex < arguments.vertexCount; ++vertex) {
        const float* value = values.data() + vertex * MeshRasterizing::vertexChannels;
        mesh.colors[vertex] = {value[0], value[1], value[2]};
        mesh.materials[vertex] = {value[3], value[4], value[5]};
    }
    return {};
}

std::expected<void, Error> MeshRasterizer::openTargets(const std::uint32_t width, const std::uint32_t height) {
    if (ids && ids.getWidth() == width && ids.getHeight() == height)
        return {};
    if (std::size_t{width} * height > maxPixels)
        return fail(ErrorCode::InvalidArgument, "the view has more pixels than the rasterizer was opened for");
    if (std::expected<void, Error> opened = ids.open(*device, {.width = width,
                                                               .height = height,
                                                               .format = ImageFormat::Rg32Float,
                                                               .usage = ImageUsage::ColorAttachment | ImageUsage::Sampled | ImageUsage::Bindless});
        !opened)
        return opened;
    return depth.open(*device, {.width = width, .height = height, .format = ImageFormat::D32Float, .usage = ImageUsage::DepthAttachment});
}

MeshRasterizing::Projection MeshRasterizer::makeProjection(const Scenes::Camera& camera) const {
    const auto width = static_cast<float>(camera.width);
    const auto height = static_cast<float>(camera.height);
    const float depthScale = farPlane / (farPlane - nearPlane);
    return {camera.worldToCamera[0],
            camera.worldToCamera[1],
            camera.worldToCamera[2],
            {2.0f * camera.intrinsics.x / width, 2.0f * camera.intrinsics.y / height, 2.0f * camera.intrinsics.z / width - 1.0f,
             2.0f * camera.intrinsics.w / height - 1.0f},
            {depthScale, -depthScale * nearPlane},
            camera.width,
            camera.height};
}

MeshRasterizing::Arguments MeshRasterizer::getLayerArguments(const std::uint32_t layer) const {
    MeshRasterizing::Arguments result = arguments;
    result.layer = layer;
    return result;
}

MeshRasterizing::Arguments MeshRasterizer::getLevelArguments(const std::uint32_t level) const {
    MeshRasterizing::Arguments result = arguments;
    result.mipLevel = level;
    return result;
}

std::expected<void, Error> MeshRasterizer::recordForward(CommandList& list, const Scenes::Camera& camera) {
    if (std::expected<void, Error> opened = openTargets(camera.width, camera.height); !opened)
        return opened;
    arguments.projection = makeProjection(camera);
    arguments.ids = ids.getSampledHandle();
    const float3 position = camera.getPosition();
    arguments.cameraPosition = {position.x, position.y, position.z, 0.0f};
    const DispatchSize pixels{camera.width, camera.height};
    list.dispatch(clear, {std::max(arguments.vertexCount * MeshRasterizing::vertexChannels, arguments.texelCount * MeshRasterizing::texelChannels)}, arguments);
    list.dispatch(project, {arguments.vertexCount}, arguments);
    list.dispatch(accumulateNormals, {arguments.triangleCount}, arguments);
    list.dispatch(finishNormals, {arguments.vertexCount}, arguments);
    for (std::uint32_t level = 1; level < mipLevelCount; ++level) {
        const std::uint32_t texelCount = (arguments.textureWidth >> level) * (arguments.textureHeight >> level);
        list.dispatch(buildMips, {texelCount * MeshRasterizing::texelChannels}, getLevelArguments(level));
    }
    for (std::uint32_t layer = 0; layer < arguments.layerCount; ++layer) {
        const MeshRasterizing::Arguments layerArguments = getLayerArguments(layer);
        list.beginRender({.color = &ids, .depth = &depth, .clearColor = {0.0f, 0.0f, 0.0f, 0.0f}});
        list.draw(raster, arguments.triangleCount * 3, 1, layerArguments);
        list.endRender();
        list.dispatch(resolve, pixels, layerArguments);
        list.dispatch(shade, pixels, layerArguments);
    }
    for (std::uint32_t layer = arguments.layerCount; layer-- > 0;) {
        const MeshRasterizing::Arguments layerArguments = getLayerArguments(layer);
        list.dispatch(composite, pixels, layerArguments);
        list.dispatch(antialias, pixels, layerArguments);
    }
    list.dispatch(finish, pixels, arguments);
    return {};
}

void MeshRasterizer::recordBackward(CommandList& list) const {
    const DispatchSize pixels{arguments.projection.width, arguments.projection.height};
    const bool textured = arguments.textureWidth > 0;
    list.dispatch(startBackward, pixels, arguments);
    for (std::uint32_t layer = 0; layer < arguments.layerCount; ++layer) {
        const MeshRasterizing::Arguments layerArguments = getLayerArguments(layer);
        list.dispatch(antialiasBackward, pixels, layerArguments);
        list.dispatch(compositeBackward, pixels, layerArguments);
        list.dispatch(shadeBackward, pixels, layerArguments);
    }
    if (textured)
        list.dispatch(tangentBackward, {arguments.vertexCount}, arguments);
    list.dispatch(normalBackward, {arguments.vertexCount}, arguments);
    list.dispatch(faceBackward, {arguments.triangleCount}, arguments);
    if (arguments.weights.laplace > 0.0f) {
        list.dispatch(accumulateLaplacian, {arguments.triangleCount}, arguments);
        list.dispatch(laplacianBackward, {arguments.triangleCount}, arguments);
    }
    for (std::uint32_t level = mipLevelCount; level-- > 1;) {
        const std::uint32_t finerTexels = (arguments.textureWidth >> (level - 1)) * (arguments.textureHeight >> (level - 1));
        list.dispatch(spreadMips, {finerTexels * MeshRasterizing::texelChannels}, getLevelArguments(level));
    }
    list.dispatch(gatherGradients, {arguments.vertexCount * MeshRasterizing::vertexChannels}, arguments);
    if (textured)
        list.dispatch(gatherTexelGradients, {getTexelValueCount()}, arguments);
}

void MeshRasterizer::recordClamp(CommandList& list) const {
    list.dispatch(clampMaterials, {arguments.textureWidth > 0 ? arguments.textureWidth * arguments.textureHeight : arguments.vertexCount}, arguments);
}

std::expected<void, Error> MeshRasterizer::render(const Scenes::Camera& camera, Core::Image& result) {
    const std::size_t values = std::size_t{camera.width} * camera.height * 3;
    if (imageReadback.getSize() != values)
        if (std::expected<void, Error> opened = imageReadback.open(*device, values); !opened)
            return opened;
    CommandList list(*device);
    if (std::expected<void, Error> recorded = recordForward(list, camera); !recorded)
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

}
