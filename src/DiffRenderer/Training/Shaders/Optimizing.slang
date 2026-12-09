#include "Optimizing.h"

static const uint noSource = 0xffffffff;

[shader("compute")]
[numthreads(256, 1, 1)]
void adam(uint3 id : SV_DispatchThreadID) {
    const Optimizing::AdamArguments arguments = rootArguments<Optimizing::AdamArguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        const float gradient = arguments.gradients[index];
        const float first = arguments.beta1 * arguments.first[index] + (1.0 - arguments.beta1) * gradient;
        const float second = arguments.beta2 * arguments.second[index] + (1.0 - arguments.beta2) * gradient * gradient;
        arguments.first[index] = first;
        arguments.second[index] = second;
        arguments.parameters[index] = arguments.parameters[index] - arguments.stepSize * first / (sqrt(second) * arguments.secondCorrection + arguments.epsilon);
    }
}

//! PCG hash, 32 fresh bits per call.
uint nextNoise(inout uint state) {
    state = state * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

//! Stochastic rounding to bfloat16: round to nearest would freeze the second moment, whose change per step is below half a bfloat16 step.
uint packMoments(float first, float second, inout uint state) {
    const uint noise = nextNoise(state);
    return ((asuint(first) + (noise & 0xffffu)) >> 16u) | ((asuint(second) + (noise >> 16u)) & 0xffff0000u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void adamPacked(uint3 id : SV_DispatchThreadID) {
    const Optimizing::PackedAdamArguments arguments = rootArguments<Optimizing::PackedAdamArguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        const uint entry = index / arguments.active;
        const uint element = entry * arguments.stride + index - entry * arguments.active;
        uint state = (element * 0x9e3779b9u) ^ (arguments.seed * 0x85ebca6bu);
        const float gradient = arguments.gradients[element];
        const uint packed = arguments.moments[element];
        const float first = arguments.beta1 * asfloat(packed << 16u) + (1.0 - arguments.beta1) * gradient;
        const float second = arguments.beta2 * asfloat(packed & 0xffff0000u) + (1.0 - arguments.beta2) * gradient * gradient;
        arguments.moments[element] = packMoments(first, second, state);
        arguments.parameters[element] = arguments.parameters[element] - arguments.stepSize * first / (sqrt(second) * arguments.secondCorrection + arguments.epsilon);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gather(uint3 id : SV_DispatchThreadID) {
    const Optimizing::GatherArguments arguments = rootArguments<Optimizing::GatherArguments>();
    for (uint index = id.x; index < arguments.count * arguments.stride; index += arguments.threads) {
        const uint entry = index / arguments.stride;
        const uint source = arguments.indices[entry];
        arguments.destination[index] = source == noSource ? 0u : arguments.source[source * arguments.stride + index - entry * arguments.stride];
    }
}
