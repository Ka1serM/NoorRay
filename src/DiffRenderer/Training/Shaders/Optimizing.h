#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace Optimizing {

using namespace NoorRHI;

struct AdamArguments {
    Ptr<float> parameters;
    Ptr<float> gradients;
    Ptr<float> first;
    Ptr<float> second;
    uint count;
    uint threads;
    float stepSize;
    float beta1;
    float beta2;
    float epsilon;
    //! One over the square root of the bias correction of the second moment.
    float secondCorrection;
};

//! Adam on moments stored as one word per entry, the first moment in the low bfloat16 half and the second in the high one.
struct PackedAdamArguments {
    Ptr<float> parameters;
    Ptr<float> gradients;
    Ptr<uint> moments;
    //! The trained entries: active of every stride floats, as the SH bands up to the degree that trains.
    uint count;
    uint threads;
    uint stride;
    uint active;
    float stepSize;
    float beta1;
    float beta2;
    float epsilon;
    float secondCorrection;
    uint seed;
};

struct GatherArguments {
    Ptr<uint> source;
    Ptr<uint> destination;
    Ptr<uint> indices;
    uint count;
    uint threads;
    uint stride;
};

}
