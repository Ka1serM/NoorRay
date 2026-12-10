#include "TileSplatting.h"
import GaussianProjection;

export static const bool refined = false;
export static const bool faster = false;

typealias DensifyArguments = TileSplatting::DensifyArguments;

static const uint noSource = 0xffffffff;
static const uint keep = 1;
static const uint clone = 2;
static const uint split = 4;
static const float splitDivisor = 1.6;

float getMaxScale(DensifyArguments arguments, uint index) {
    const Ptr<float> scales = arguments.parameters.scales;
    return exp(max(scales[index * 3], max(scales[index * 3 + 1], scales[index * 3 + 2])));
}

uint classify(DensifyArguments arguments, uint index) {
    const float count = arguments.gradientCounts[index];
    const float gradient = count > 0.0 ? arguments.gradientSums[index] / count : 0.0;
    const float scale = getMaxScale(arguments, index);
    const float opacity = 1.0 / (1.0 + exp(-arguments.parameters.opacities[index]));
    const bool selected = gradient >= arguments.gradientThreshold;
    const bool large = scale > arguments.splitScale;
    const bool transparent = opacity < arguments.pruneOpacity;
    const bool pruned = transparent || scale > arguments.pruneScale;
    const bool childPruned = transparent || scale / splitDivisor > arguments.pruneScale;
    uint kinds = 0;
    if (!(selected && large) && !pruned)
        kinds |= keep;
    if (selected && !large && !pruned)
        kinds |= clone;
    if (selected && large && !childPruned)
        kinds |= split;
    return kinds;
}

uint getOutputCount(uint kinds) {
    return ((kinds & keep) != 0 ? 1 : 0) + ((kinds & clone) != 0 ? 1 : 0) + ((kinds & split) != 0 ? 2 : 0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void countOutputs(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads)
        arguments.outputs[index] = getOutputCount(classify(arguments, index));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void totalOutputs() {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    const uint last = arguments.count - 1;
    arguments.newCount[0] = arguments.offsets[last] + arguments.outputs[last];
}

void writeSource(DensifyArguments arguments, inout uint offset, uint index, bool child, bool fresh) {
    arguments.parameterSources[offset] = index;
    arguments.momentSources[offset] = fresh ? noSource : index;
    arguments.children[offset] = child ? 1 : 0;
    ++offset;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void writeSources(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        const uint kinds = classify(arguments, index);
        uint offset = arguments.offsets[index];
        if ((kinds & keep) != 0)
            writeSource(arguments, offset, index, false, false);
        if ((kinds & clone) != 0)
            writeSource(arguments, offset, index, false, true);
        if ((kinds & split) == 0)
            continue;
        writeSource(arguments, offset, index, true, true);
        writeSource(arguments, offset, index, true, true);
    }
}

uint hash(uint value) {
    value ^= value >> 16;
    value *= 0x7feb352d;
    value ^= value >> 15;
    value *= 0x846ca68b;
    value ^= value >> 16;
    return value;
}

float getUniform(uint seed, uint index, uint draw) {
    const uint bits = hash(seed ^ hash(index * 8 + draw));
    return (float(bits >> 8) + 0.5) / 16777216.0;
}

float getNormal(uint seed, uint index, uint axis) {
    const float radius = sqrt(-2.0 * log(getUniform(seed, index, axis * 2)));
    return radius * cos(6.283185307179586 * getUniform(seed, index, axis * 2 + 1));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void splitChildren(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    const TileSplatting::Parameters parameters = arguments.parameters;
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        if (arguments.children[index] == 0)
            continue;
        const float3 scale = exp(float3(parameters.scales[index * 3], parameters.scales[index * 3 + 1], parameters.scales[index * 3 + 2]));
        const float3 sample = scale * float3(getNormal(arguments.seed, index, 0), getNormal(arguments.seed, index, 1), getNormal(arguments.seed, index, 2));
        const float4 quaternion = float4(parameters.rotations[index * 4], parameters.rotations[index * 4 + 1], parameters.rotations[index * 4 + 2],
                                         parameters.rotations[index * 4 + 3]);
        const float3 offset = mul(getRotationMatrix(quaternion), sample);
        const float3 childScale = log(scale / splitDivisor);
        [ForceUnroll]
        for (uint axis = 0; axis < 3; ++axis) {
            parameters.means[index * 3 + axis] += offset[axis];
            parameters.scales[index * 3 + axis] = childScale[axis];
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clearFloats(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads)
        arguments.destination[index] = 0.0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void resetOpacity(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        arguments.parameters.opacities[index] = min(arguments.parameters.opacities[index], arguments.resetOpacity);
        arguments.moments[index] = 0u;
    }
}

static const float noiseSharpness = 100.0;
static const float noiseOpacity = 0.005;
static const float rankOffset = 0.99999;
static const float minShare = 1e-30;
static const float minQuaternionNorm = 1e-8;
static const float filterNear = 0.2;
static const float largestFloat = 3.402823466e+38;
static const uint restCount = shCount - 1;

[shader("compute")]
[numthreads(256, 1, 1)]
void injectNoise(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    const TileSplatting::Parameters parameters = arguments.parameters;
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        const float opacity = 1.0 / (1.0 + exp(-parameters.opacities[index]));
        const float weight = 1.0 / (1.0 + exp(-noiseSharpness * (noiseOpacity - opacity)));
        const float3 scale = exp(float3(parameters.scales[index * 3], parameters.scales[index * 3 + 1], parameters.scales[index * 3 + 2]));
        const float4 quaternion = float4(parameters.rotations[index * 4], parameters.rotations[index * 4 + 1], parameters.rotations[index * 4 + 2],
                                         parameters.rotations[index * 4 + 3]);
        if (dot(quaternion, quaternion) < minQuaternionNorm)
            continue;
        const float3x3 rotation = getRotationMatrix(quaternion);
        const float3 sample = float3(getNormal(arguments.seed, index, 0), getNormal(arguments.seed, index, 1), getNormal(arguments.seed, index, 2));
        const float3 noise = mul(rotation, scale * scale * mul(transpose(rotation), sample));
        [ForceUnroll]
        for (uint axis = 0; axis < 3; ++axis)
            parameters.means[index * 3 + axis] += arguments.noiseScale * weight * noise[axis];
    }
}

struct RegularizedGaussian : IDifferentiable {
    float3 logScale;
    float logitOpacity;
    float3 shRest[restCount];
}

//! The effective rank penalty of Hyung et al. 2024 as LichtFeld Studio computes it: it grows as a Gaussian turns into a needle.
[Differentiable]
float getEffectiveRankPenalty(float3 logScale) {
    const float peak = detach(max(logScale.x, max(logScale.y, logScale.z)));
    const float3 weights = exp(2.0 * (logScale - peak));
    const float3 shares = max(weights / (weights.x + weights.y + weights.z), float3(minShare));
    const float entropy = -dot(shares, log(shares));
    return max(-log(exp(entropy) - rankOffset), 0.0);
}

[Differentiable]
float getRegularization(RegularizedGaussian gaussian, no_diff DensifyArguments arguments, no_diff uint activeRest) {
    const float3 scale = exp(gaussian.logScale);
    float loss = arguments.opacityWeight / (1.0 + exp(-gaussian.logitOpacity)) + arguments.scaleWeight * (scale.x + scale.y + scale.z)
                 + arguments.effectiveRankWeight * getEffectiveRankPenalty(gaussian.logScale);
    [ForceUnroll]
    for (uint coefficient = 0; coefficient < restCount; ++coefficient)
        if (coefficient < activeRest)
            loss += arguments.shRestWeight * dot(gaussian.shRest[coefficient], gaussian.shRest[coefficient]);
    return loss;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void addRegularization(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    const TileSplatting::Parameters parameters = arguments.parameters;
    const TileSplatting::Parameters gradients = arguments.gradients;
    const uint activeRest = (arguments.shDegree + 1) * (arguments.shDegree + 1) - 1;
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        RegularizedGaussian gaussian;
        gaussian.logScale = float3(parameters.scales[index * 3], parameters.scales[index * 3 + 1], parameters.scales[index * 3 + 2]);
        gaussian.logitOpacity = parameters.opacities[index];
        [ForceUnroll]
        for (uint coefficient = 0; coefficient < restCount; ++coefficient) {
            const uint offset = (index * restCount + coefficient) * 3;
            gaussian.shRest[coefficient] = float3(parameters.featuresRest[offset], parameters.featuresRest[offset + 1], parameters.featuresRest[offset + 2]);
        }
        var pair = diffPair(gaussian);
        bwd_diff(getRegularization)(pair, arguments, activeRest, 1.0);
        [ForceUnroll]
        for (uint axis = 0; axis < 3; ++axis)
            gradients.scales[index * 3 + axis] += pair.d.logScale[axis];
        gradients.opacities[index] += pair.d.logitOpacity;
        [ForceUnroll]
        for (uint coefficient = 0; coefficient < restCount; ++coefficient) {
            if (coefficient >= activeRest)
                continue;
            const uint offset = (index * restCount + coefficient) * 3;
            [ForceUnroll]
            for (uint channel = 0; channel < 3; ++channel)
                gradients.featuresRest[offset + channel] += pair.d.shRest[coefficient][channel];
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clampScales(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    for (uint index = id.x; index < arguments.count * 3; index += arguments.threads)
        arguments.parameters.scales[index] = max(arguments.parameters.scales[index], arguments.filters[index / 3]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void beginFilters() {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    atomicStore(arguments.filterMaximum, 0u);
}

//! The 3D filter of Mip-Splatting (Yu et al. 2024): the smallest depth at which a train camera sees the mean, times the filter scale.
[shader("compute")]
[numthreads(256, 1, 1)]
void measureFilters(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    const Ptr<float> means = arguments.parameters.means;
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        const float4 mean = float4(means[index * 3], means[index * 3 + 1], means[index * 3 + 2], 1.0);
        float filter = largestFloat;
        for (uint camera = 0; camera < arguments.filterCameraCount; ++camera) {
            const TileSplatting::FilterCamera view = arguments.filterCameras[camera];
            const float3 point = float3(dot(view.worldToCamera[0], mean), dot(view.worldToCamera[1], mean), dot(view.worldToCamera[2], mean));
            if (point.z < filterNear)
                continue;
            const float2 slope = point.xy / point.z;
            if (any(slope < view.bounds.xz) || any(slope > view.bounds.yw))
                continue;
            filter = min(filter, arguments.filterScale * point.z);
        }
        arguments.filters[index] = filter;
        if (filter < largestFloat)
            atomicMax(arguments.filterMaximum, asuint(filter));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void finishFilters(uint3 id : SV_DispatchThreadID) {
    const DensifyArguments arguments = rootArguments<DensifyArguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        const float filter = arguments.filters[index];
        arguments.filters[index] = log(filter < largestFloat ? filter : asfloat(atomicLoad(arguments.filterMaximum)));
    }
}
