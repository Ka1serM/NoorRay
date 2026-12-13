#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace FoamTracing {

using namespace NoorRHI;

static const uint viewCount = 4;

struct Sites {
    Ptr<float> positions;
    //! The densities before the softplus.
    Ptr<float> densities;
    Ptr<float> colors;
};

struct Gradients {
    AtomicPtr<float> positions;
    AtomicPtr<float> densities;
    AtomicPtr<float> colors;
};

struct Arguments {
    float4 eyes[viewCount];
    float4 background;
    Sites sites;
    Gradients gradients;
    Ptr<float> image;
    Ptr<float> imageGradient;
    float tanHalfFov;
    float boxSize;
    uint count;
    //! The size of one view; the image puts the views side by side in two rows.
    uint viewSize;
};

}

#if !defined(__SLANG__)
#include <cstddef>
static_assert(offsetof(FoamTracing::Arguments, background) == 64);
static_assert(offsetof(FoamTracing::Arguments, sites) == 80);
#endif
