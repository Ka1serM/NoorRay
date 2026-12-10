#pragma once

#include "EnvironmentLight.h"
#include "NoorRHI/Shaders/ShaderTypes.h"

namespace MeshRasterizing {

using namespace NoorRHI;

//! kd in rgb, then ks as occlusion, roughness and metallic, as the materials of nvdiffrec.
static const uint vertexChannels = 6;
//! kd with its alpha, ks and the tangent space normal of the normal map.
static const uint texelChannels = 10;
static const uint kdOffset = 0;
static const uint ksOffset = 4;
static const uint normalOffset = 7;
static const uint splitSumSize = 256;
//! The most depth peeling layers of the nvdiffrec configurations (ficus).
static const uint maxLayers = 8;

//! Maps OpenCV camera space to Vulkan clip space with y down and the depth in [0, 1].
struct Projection {
    float4 row0;
    float4 row1;
    float4 row2;
    //! The x and y scales and offsets of the clip coordinates relative to the camera depth.
    float4 lens;
    //! The scale and offset of the clip depth.
    float2 depth;
    uint width;
    uint height;
};

//! The per-step weights of the loss terms, already divided by the pixel count.
struct Weights {
    //! The kd smoothness and the occlusion terms of nvdiffrec.
    float smooth;
    float occlusion;
    //! The mean squared error of the coverage against the target alpha.
    float alpha;
    //! The mesh Laplacian of the second pass, already divided by three times the vertex count.
    float laplace;
};

struct Arguments {
    Projection projection;
    //! The linear background with a zero alpha, as nvdiffrec composites the layers on it.
    float4 background;
    float4 cameraPosition;
    Weights weights;
    EnvironmentLight::Light light;
    Ptr<float> positions;
    Ptr<float> vertexMaterials;
    Ptr<uint> triangles;
    Ptr<int> opposites;
    Ptr<float4> clip;
    TextureHandle ids;
    //! Barycentrics, depth and triangle id + 1 of each layer.
    Ptr<float4> raster;
    //! The window depth of the latest layer, which the next layer peels away.
    Ptr<float> peelDepth;
    //! Linear colour and kd alpha of each layer.
    Ptr<float4> surface;
    //! The kd gradient and the occlusion of each layer, for the regularizers.
    Ptr<float2> regularizers;
    //! The layer over the composite behind it, before and after the antialiasing.
    Ptr<float4> blended;
    Ptr<float4> composite;
    Ptr<float4> compositeGradient;
    Ptr<float4> blendedGradient;
    Ptr<float4> surfaceGradient;
    Ptr<float2> regularizerGradient;
    //! The sRGB colour of the front composite, three values per pixel.
    Ptr<float> image;
    Ptr<float> imageGradient;
    //! The RGBA8 target whose alpha byte the coverage loss reads.
    Ptr<uint> target;
    AtomicPtr<float> clipGradient;
    AtomicPtr<float> vertexMaterialAccumulator;
    Ptr<float> positionGradient;
    Ptr<float> vertexMaterialGradient;
    //! The sums of the face normals and of the face tangents of each vertex, and the normalized results.
    AtomicPtr<float> normalSums;
    AtomicPtr<float> tangentSums;
    Ptr<float> normals;
    Ptr<float> tangents;
    AtomicPtr<float> normalGradient;
    AtomicPtr<float> tangentGradient;
    //! The gradients of the sums of the face normals and tangents.
    Ptr<float> normalSumGradient;
    Ptr<float> tangentSumGradient;
    //! The position gradient that does not pass through the clip coordinates.
    AtomicPtr<float> shadingPositionGradient;
    //! The positions that the relative Laplacian measures from, and the uniform weights of each vertex.
    Ptr<float> anchors;
    Ptr<float> laplaceNorms;
    AtomicPtr<float> laplaceTerms;
    Ptr<float2> uvs;
    Ptr<uint> uvTriangles;
    //! Every mip level of the texture, level after level.
    Ptr<float> texels;
    AtomicPtr<float> texelAccumulator;
    Ptr<float> texelGradient;
    //! The width, height and first texel of each mip level.
    Ptr<uint4> mipLevels;
    //! The split-sum terms of the GGX BRDF, x for NdotV and y for the roughness: the scale and the bias of F0.
    Ptr<float2> splitSum;
    uint vertexCount;
    uint triangleCount;
    uint antialiasing;
    //! 0 shades with the vertex materials.
    uint textureWidth;
    uint textureHeight;
    uint mipLevelCount;
    //! The texels of all mip levels.
    uint texelCount;
    uint layerCount;
    //! The layer or the mip level that a per-layer or per-level pass works on.
    uint layer;
    uint mipLevel;
    uint seed;
    //! The kd alpha is trained and composited only with more than one layer, as nvdiffrec adds it then.
    uint translucent;
    //! The relative Laplacian measures from the anchors, the absolute one from the origin.
    uint relativeLaplace;
    float minimumRoughness;
    uint padding0;
    uint padding1;
    uint padding2;
};

}

#if !defined(__SLANG__)
#include <cstddef>
static_assert(sizeof(MeshRasterizing::Projection) == 80);
static_assert(sizeof(MeshRasterizing::Weights) == 16);
static_assert(offsetof(MeshRasterizing::Arguments, background) == 80);
static_assert(offsetof(MeshRasterizing::Arguments, weights) == 112);
static_assert(offsetof(MeshRasterizing::Arguments, light) == 128);
static_assert(offsetof(MeshRasterizing::Arguments, positions) == 208);
static_assert(offsetof(MeshRasterizing::Arguments, raster) == 252);
static_assert(offsetof(MeshRasterizing::Arguments, splitSum) == 532);
static_assert(offsetof(MeshRasterizing::Arguments, vertexCount) == 540);
static_assert(offsetof(MeshRasterizing::Arguments, minimumRoughness) == 592);
static_assert(sizeof(MeshRasterizing::Arguments) == 608);
#endif
