#pragma once

#include <cstdint>
#include <expected>
#include <span>

#include "DiffRenderer/Core/Image.h"
#include "DiffRenderer/Methods/Mesh/Shaders/MeshRasterizing.h"
#include "DiffRenderer/Methods/Mesh/SurfaceMesh.h"
#include "DiffRenderer/Methods/Mesh/TextureAtlas.h"
#include "DiffRenderer/Scenes/Dataset.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Methods {

//! nvdiffrast with nvdiffrec split-sum shading: hardware depth peeling, then compute passes that shade, composite, antialias and back-propagate.
class MeshRasterizer {
public:
    //! The background is in the encoding of the dataset (sRGB); the rasterizer composites in linear space, as nvdiffrec does.
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, std::size_t maxPixels, NoorRHI::float3 background, bool antialiasing,
                                                           float nearPlane, float farPlane);
    void close();
    //! Takes the mesh with its vertex materials; the positions become the anchors of the relative Laplacian.
    [[nodiscard]] std::expected<void, NoorRHI::Error> upload(const SurfaceMesh& mesh);
    [[nodiscard]] std::expected<void, NoorRHI::Error> download(SurfaceMesh& mesh) const;
    void setLight(const EnvironmentLight::Light& light) { arguments.light = light; }
    void setBackground(NoorRHI::float3 background);
    //! The seed of the uv jitter and the weights of the loss terms of the next steps.
    void setRegularizers(std::uint32_t seed, const MeshRasterizing::Weights& weights);
    //! The RGBA8 target whose alpha the coverage term reads.
    void setTarget(NoorRHI::Ptr<NoorRHI::uint> target) { arguments.target = target; }
    void setMinimumRoughness(float roughness) { arguments.minimumRoughness = roughness; }
    void setRelativeLaplacian(bool relative) { arguments.relativeLaplace = relative ? 1u : 0u; }
    //! The depth peeling layers; more than one layer composites them with the kd alpha.
    [[nodiscard]] std::expected<void, NoorRHI::Error> setLayers(std::uint32_t count);
    //! Shades with the mipmapped texture from now on, until the next upload of a mesh; the values are the finest level.
    [[nodiscard]] std::expected<void, NoorRHI::Error> setTexture(const TextureAtlas& atlas, std::span<const float> values);
    //! Downloads the finest level of the texture.
    [[nodiscard]] std::expected<void, NoorRHI::Error> downloadTexture(std::span<float> values) const;
    //! Replaces the positions and the trained materials: the vertex materials, or the finest texture level once a texture is set.
    [[nodiscard]] std::expected<void, NoorRHI::Error> uploadParameters(std::span<const float> positions, std::span<const float> materials);
    //! The gradients of the latest backward pass for the positions and the trained materials.
    [[nodiscard]] std::expected<void, NoorRHI::Error> downloadGradients(std::span<float> positions, std::span<float> materials) const;
    //! The linear RGB and the alpha of the front composite of the latest forward pass.
    [[nodiscard]] std::expected<void, NoorRHI::Error> downloadComposite(std::span<NoorRHI::float4> values) const;
    [[nodiscard]] std::expected<void, NoorRHI::Error> setImageGradient(std::span<const float> values);
    [[nodiscard]] std::expected<void, NoorRHI::Error> recordForward(NoorRHI::CommandList& list, const Scenes::Camera& camera);
    void recordBackward(NoorRHI::CommandList& list) const;
    void recordClamp(NoorRHI::CommandList& list) const;
    [[nodiscard]] std::expected<void, NoorRHI::Error> render(const Scenes::Camera& camera, Core::Image& image);

    NoorRHI::Ptr<float> getImage() const { return image.getPtr(); }
    NoorRHI::Ptr<float> getImageGradient() const { return imageGradient.getPtr(); }
    NoorRHI::Ptr<float> getPositions() const { return positions.getPtr(); }
    NoorRHI::Ptr<float> getPositionGradient() const { return positionGradient.getPtr(); }
    NoorRHI::Ptr<float> getVertexMaterials() const { return vertexMaterials.getPtr(); }
    NoorRHI::Ptr<float> getVertexMaterialGradient() const { return vertexMaterialGradient.getPtr(); }
    NoorRHI::Ptr<float> getTexels() const { return texels.getPtr(); }
    NoorRHI::Ptr<float> getTexelGradient() const { return texelGradient.getPtr(); }
    //! The values of the finest level, which the optimizer trains; the coarser levels follow from it.
    std::uint32_t getTexelValueCount() const { return arguments.textureWidth * arguments.textureHeight * MeshRasterizing::texelChannels; }
    std::uint32_t getVertexCount() const { return arguments.vertexCount; }
    std::uint32_t getTriangleCount() const { return arguments.triangleCount; }
    std::uint32_t getLayerCount() const { return arguments.layerCount; }

private:
    [[nodiscard]] std::expected<void, NoorRHI::Error> openTargets(std::uint32_t width, std::uint32_t height);
    MeshRasterizing::Projection makeProjection(const Scenes::Camera& camera) const;
    MeshRasterizing::Arguments getLayerArguments(std::uint32_t layer) const;
    MeshRasterizing::Arguments getLevelArguments(std::uint32_t level) const;

    NoorRHI::Device* device = nullptr;
    std::size_t maxPixels = 0;
    float nearPlane = 0.0f;
    float farPlane = 0.0f;
    std::uint32_t mipLevelCount = 0;
    NoorRHI::ComputePipeline clear;
    NoorRHI::ComputePipeline project;
    NoorRHI::ComputePipeline accumulateNormals;
    NoorRHI::ComputePipeline finishNormals;
    NoorRHI::ComputePipeline buildMips;
    NoorRHI::GraphicsPipeline raster;
    NoorRHI::ComputePipeline resolve;
    NoorRHI::ComputePipeline shade;
    NoorRHI::ComputePipeline composite;
    NoorRHI::ComputePipeline antialias;
    NoorRHI::ComputePipeline finish;
    NoorRHI::ComputePipeline startBackward;
    NoorRHI::ComputePipeline antialiasBackward;
    NoorRHI::ComputePipeline compositeBackward;
    NoorRHI::ComputePipeline shadeBackward;
    NoorRHI::ComputePipeline tangentBackward;
    NoorRHI::ComputePipeline normalBackward;
    NoorRHI::ComputePipeline faceBackward;
    NoorRHI::ComputePipeline spreadMips;
    NoorRHI::ComputePipeline accumulateLaplacian;
    NoorRHI::ComputePipeline laplacianBackward;
    NoorRHI::ComputePipeline clampMaterials;
    NoorRHI::ComputePipeline gatherGradients;
    NoorRHI::ComputePipeline gatherTexelGradients;
    NoorRHI::Image ids;
    NoorRHI::Image depth;
    NoorRHI::Buffer<float> positions;
    NoorRHI::Buffer<float> vertexMaterials;
    NoorRHI::Buffer<NoorRHI::uint> triangles;
    NoorRHI::Buffer<int> opposites;
    NoorRHI::Buffer<NoorRHI::float4> clip;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> clipGradient;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> vertexMaterialAccumulator;
    NoorRHI::Buffer<float> positionGradient;
    NoorRHI::Buffer<float> vertexMaterialGradient;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> normalSums;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> tangentSums;
    NoorRHI::Buffer<float> normals;
    NoorRHI::Buffer<float> tangents;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> normalGradient;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> tangentGradient;
    NoorRHI::Buffer<float> normalSumGradient;
    NoorRHI::Buffer<float> tangentSumGradient;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> shadingPositionGradient;
    NoorRHI::Buffer<float> anchors;
    NoorRHI::Buffer<float> laplaceNorms;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> laplaceTerms;
    NoorRHI::Buffer<NoorRHI::float2> splitSum;
    NoorRHI::Buffer<NoorRHI::float2> uvs;
    NoorRHI::Buffer<NoorRHI::uint> uvTriangles;
    NoorRHI::Buffer<float> texels;
    NoorRHI::Buffer<NoorRHI::Atomic<float>> texelAccumulator;
    NoorRHI::Buffer<float> texelGradient;
    NoorRHI::Buffer<NoorRHI::uint4> mipLevels;
    NoorRHI::Buffer<NoorRHI::float4> rasterBuffer;
    NoorRHI::Buffer<float> peelDepth;
    NoorRHI::Buffer<NoorRHI::float4> surface;
    NoorRHI::Buffer<NoorRHI::float2> regularizers;
    NoorRHI::Buffer<NoorRHI::float4> blended;
    NoorRHI::Buffer<NoorRHI::float4> compositeBuffer;
    NoorRHI::Buffer<NoorRHI::float4> compositeGradient;
    NoorRHI::Buffer<NoorRHI::float4> blendedGradient;
    NoorRHI::Buffer<NoorRHI::float4> surfaceGradient;
    NoorRHI::Buffer<NoorRHI::float2> regularizerGradient;
    NoorRHI::Buffer<float> image;
    NoorRHI::Buffer<float> imageGradient;
    NoorRHI::Readback<float> imageReadback;
    MeshRasterizing::Arguments arguments{};
};

}
