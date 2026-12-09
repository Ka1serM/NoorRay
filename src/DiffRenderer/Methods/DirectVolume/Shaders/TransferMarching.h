#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace TransferMarching {

using namespace NoorRHI;

static const uint entryCount = 64;

struct Arguments {
    //! The rows of the world-to-camera transform.
    float4 rows[3];
    float4 intrinsics;
    float4 origin;
    float4 background;
    Ptr<float> volume;
    Ptr<float4> transferFunction;
    AtomicPtr<float> transferFunctionGradients;
    Ptr<float> image;
    Ptr<float> imageGradients;
    uint volumeWidth;
    uint volumeHeight;
    uint volumeDepth;
    uint width;
    uint height;
    float stepSize;
};

}

#if !defined(__SLANG__)
#include <cstddef>
static_assert(sizeof(TransferMarching::Arguments) == 160);
static_assert(offsetof(TransferMarching::Arguments, volume) == 96);
static_assert(offsetof(TransferMarching::Arguments, volumeWidth) == 136);
static_assert(offsetof(TransferMarching::Arguments, stepSize) == 156);
#endif
