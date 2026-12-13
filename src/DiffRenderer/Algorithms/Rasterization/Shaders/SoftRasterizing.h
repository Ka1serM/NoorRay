#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace SoftRasterizing {

using namespace NoorRHI;

static const uint vertexCount = 8;
static const uint triangleCount = 12;

struct Arguments {
    float4 background;
    Ptr<float4> positions;
    Ptr<uint> triangles;
    Ptr<float2> uvs;
    Ptr<uint> uvTriangles;
    Ptr<float> texture;
    Ptr<float> image;
    Ptr<float> imageGradient;
    AtomicPtr<float> positionGradient;
    uint width;
    uint height;
    uint textureWidth;
    uint textureHeight;
    //! The sharpness of the coverage in squared NDC units.
    float sigma;
    //! The temperature of the depth softmax.
    float gamma;
    //! The normalized depth of the background in the softmax.
    float epsilon;
    float nearDepth;
    float farDepth;
};

}

#if !defined(__SLANG__)
#include <cstddef>
static_assert(offsetof(SoftRasterizing::Arguments, positions) == 16);
#endif
