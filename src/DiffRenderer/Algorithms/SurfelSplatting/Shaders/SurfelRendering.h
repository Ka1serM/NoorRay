#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace SurfelRendering {

using namespace NoorRHI;

static const uint projectedStride = 4;
static const uint gradientStride = 16;

struct Parameters {
    Ptr<float> means;
    Ptr<float> quaternions;
    Ptr<float> scales;
    Ptr<float> opacities;
    Ptr<float> colors;
};

struct Arguments {
    float4 view[3];
    float4 intrinsics;
    float4 background;
    Parameters parameters;
    Parameters gradients;
    //! Rows 0, 1 and 3 of the splat-to-screen matrix WH over (u, v, 1), then the camera-space normal; the w of the rows hold the depth, the opacity and the
    //! visibility.
    Ptr<float4> projected;
    Ptr<uint> order;
    Ptr<float> image;
    Ptr<float> transmittance;
    Ptr<uint> contributors;
    //! The sums of w z, w m and w m^2 of each pixel and its depth distortion.
    Ptr<float4> moments;
    //! The sum of w n of each pixel.
    Ptr<float4> normalSums;
    //! The normal of the depth map and whether its four neighbours are covered.
    Ptr<float4> surfaceNormals;
    Ptr<float> normalLosses;
    Ptr<float> depthGradients;
    Ptr<float> imageGradient;
    AtomicPtr<float> splatGradients;
    uint count;
    uint width;
    uint height;
    //! The weights of the depth distortion and the normal consistency over the pixel count.
    float distortionWeight;
    float normalWeight;
};

}

#if !defined(__SLANG__)
#include <cstddef>
static_assert(offsetof(SurfelRendering::Arguments, intrinsics) == 48);
static_assert(offsetof(SurfelRendering::Arguments, background) == 64);
static_assert(offsetof(SurfelRendering::Arguments, parameters) == 80);
#endif
