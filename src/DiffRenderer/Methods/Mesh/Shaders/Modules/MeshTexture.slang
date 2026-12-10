#include "MeshRasterizing.h"

typealias Arguments = MeshRasterizing::Arguments;

static const uint texelChannels = MeshRasterizing::texelChannels;

struct MipLevel {
    uint width;
    uint height;
    uint first;

    float2 getSize() { return float2(width, height); }
};

MipLevel loadMipLevel(Arguments arguments, uint level) {
    const uint4 value = arguments.mipLevels[level];
    MipLevel result;
    result.width = value.x;
    result.height = value.y;
    result.first = value.z;
    return result;
}

int wrapIndex(int index, int size) {
    const int wrapped = index % size;
    return wrapped < 0 ? wrapped + size : wrapped;
}

//! The four taps of a bilinear lookup with boundary_mode wrap, the default of dr.texture.
struct TexelQuad {
    uint4 texels;
    float2 fraction;

    float4 getWeights() {
        return float4((1.0 - fraction.x) * (1.0 - fraction.y), fraction.x * (1.0 - fraction.y), (1.0 - fraction.x) * fraction.y, fraction.x * fraction.y);
    }
};

TexelQuad findTexelQuad(MipLevel level, float2 uv) {
    const float2 position = uv * level.getSize() - 0.5;
    const float2 base = floor(position);
    const int x0 = wrapIndex(int(base.x), int(level.width));
    const int x1 = wrapIndex(int(base.x) + 1, int(level.width));
    const int y0 = wrapIndex(int(base.y), int(level.height));
    const int y1 = wrapIndex(int(base.y) + 1, int(level.height));
    TexelQuad quad;
    quad.texels = level.first + uint4(y0 * level.width + x0, y0 * level.width + x1, y1 * level.width + x0, y1 * level.width + x1);
    quad.fraction = position - base;
    return quad;
}

float4 loadTexel(Arguments arguments, uint texel, uint offset, uint count) {
    float4 value = float4(0.0);
    for (uint channel = 0; channel < count; ++channel)
        value[channel] = arguments.texels[texel * texelChannels + offset + channel];
    return value;
}

struct QuadValues {
    float4 v00;
    float4 v10;
    float4 v01;
    float4 v11;

    float4 blend(float2 f) { return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y); }
    float4 alongX(float2 f) { return (1.0 - f.y) * (v10 - v00) + f.y * (v11 - v01); }
    float4 alongY(float2 f) { return (1.0 - f.x) * (v01 - v00) + f.x * (v11 - v10); }
};

QuadValues loadQuad(Arguments arguments, TexelQuad quad, uint offset, uint count) {
    QuadValues values;
    values.v00 = loadTexel(arguments, quad.texels.x, offset, count);
    values.v10 = loadTexel(arguments, quad.texels.y, offset, count);
    values.v01 = loadTexel(arguments, quad.texels.z, offset, count);
    values.v11 = loadTexel(arguments, quad.texels.w, offset, count);
    return values;
}

void scatterQuad(Arguments arguments, TexelQuad quad, uint offset, uint count, float4 gradient) {
    const float4 weights = quad.getWeights();
    [ForceUnroll] for (uint tap = 0; tap < 4; ++tap) for (uint channel = 0; channel < count; ++channel)
        atomicAdd(arguments.texelAccumulator + quad.texels[tap] * texelChannels + offset + channel, weights[tap] * gradient[channel]);
}

//! calculateMipLevel of nvdiffrast: the level of the major axis of the pixel footprint, clamped, and its gradient along the uv derivatives.
struct MipChoice {
    uint level0;
    uint level1;
    float fraction;
    float4 levelGradient;
}

bool isFinite(float4 value) {
    return all(abs(value) < 3.402823466e+38);
}

MipChoice chooseMip(Arguments arguments, float4 uvDerivatives) {
    const float uScale = float(arguments.textureWidth);
    const float vScale = float(arguments.textureHeight);
    const float dsdx = uvDerivatives.x * uScale;
    const float dsdy = uvDerivatives.y * uScale;
    const float dtdx = uvDerivatives.z * vScale;
    const float dtdy = uvDerivatives.w * vScale;
    const float a = dsdx * dsdx + dtdx * dtdx;
    const float b = dsdy * dsdy + dtdy * dtdy;
    const float c = dsdx * dsdy + dtdx * dtdy;
    const float l2b = 0.5 * (a + b);
    const float l2n = 0.25 * (a - b) * (a - b) + c * c;
    const float l2a = sqrt(l2n);
    const float lenMajorSqr = l2b + l2a;
    const float dw = 0.72134752 / (l2n + l2a * l2b);
    const float ab = dw * 0.5 * (a - b);
    const float cw = dw * c;
    const float l2aw = dw * l2a;
    const float4 gradient = float4(uScale * (dsdx * (l2aw + ab) + dsdy * cw), uScale * (dsdy * (l2aw - ab) + dsdx * cw),
                                   vScale * (dtdx * (l2aw + ab) + dtdy * cw), vScale * (dtdy * (l2aw - ab) + dtdx * cw));
    MipChoice choice;
    choice.levelGradient = isFinite(gradient) ? gradient : float4(0.0);
    const float maxLevel = float(arguments.mipLevelCount - 1);
    float level = 0.5 * log2(lenMajorSqr);
    level = level > 0.0 ? min(level, maxLevel) : 0.0;
    choice.level0 = uint(floor(level));
    choice.level1 = level > 0.0 ? min(choice.level0 + 1, arguments.mipLevelCount - 1) : choice.level0;
    choice.fraction = level > 0.0 ? level - float(choice.level0) : 0.0;
    return choice;
}

float4 lookupMipmapped(Arguments arguments, uint offset, uint count, float2 uv, float4 uvDerivatives) {
    const MipChoice choice = chooseMip(arguments, uvDerivatives);
    const MipLevel level0 = loadMipLevel(arguments, choice.level0);
    const TexelQuad quad0 = findTexelQuad(level0, uv);
    const float4 value0 = loadQuad(arguments, quad0, offset, count).blend(quad0.fraction);
    if (choice.fraction == 0.0)
        return value0;
    const MipLevel level1 = loadMipLevel(arguments, choice.level1);
    const TexelQuad quad1 = findTexelQuad(level1, uv);
    return lerp(value0, loadQuad(arguments, quad1, offset, count).blend(quad1.fraction), choice.fraction);
}

//! dr.texture with filter_mode linear-mipmap-linear on the mip chain: the uv and the uv pixel derivatives get the gradients of nvdiffrast.
[Differentiable][BackwardDerivative(sampleMipmappedBackward)] float4 sampleMipmapped(no_diff Arguments arguments, no_diff uint offset, no_diff uint count,
                                                                                     float2 uv, float4 uvDerivatives) {
    return no_diff lookupMipmapped(arguments, offset, count, uv, uvDerivatives);
}

void sampleMipmappedBackward(Arguments arguments, uint offset, uint count, inout DifferentialPair<float2> uv, inout DifferentialPair<float4> uvDerivatives,
                             float4 gradient) {
    const MipChoice choice = chooseMip(arguments, uvDerivatives.p);
    const MipLevel level0 = loadMipLevel(arguments, choice.level0);
    const TexelQuad quad0 = findTexelQuad(level0, uv.p);
    const QuadValues values0 = loadQuad(arguments, quad0, offset, count);
    scatterQuad(arguments, quad0, offset, count, (1.0 - choice.fraction) * gradient);
    float2 uvGradient =
        (1.0 - choice.fraction) * level0.getSize() * float2(dot(gradient, values0.alongX(quad0.fraction)), dot(gradient, values0.alongY(quad0.fraction)));
    float4 derivativeGradient = float4(0.0);
    if (choice.fraction > 0.0) {
        const MipLevel level1 = loadMipLevel(arguments, choice.level1);
        const TexelQuad quad1 = findTexelQuad(level1, uv.p);
        const QuadValues values1 = loadQuad(arguments, quad1, offset, count);
        scatterQuad(arguments, quad1, offset, count, choice.fraction * gradient);
        uvGradient += choice.fraction * level1.getSize() * float2(dot(gradient, values1.alongX(quad1.fraction)), dot(gradient, values1.alongY(quad1.fraction)));
        derivativeGradient = dot(gradient, values1.blend(quad1.fraction) - values0.blend(quad0.fraction)) * choice.levelGradient;
    }
    uv = diffPair(uv.p, uvGradient);
    uvDerivatives = diffPair(uvDerivatives.p, derivativeGradient);
}

//! texture2d_mip of nvdiffrec: a 2 x 2 average for the next level of the chain.
void buildMipTexel(Arguments arguments, uint index) {
    const MipLevel level = loadMipLevel(arguments, arguments.mipLevel);
    if (index >= level.width * level.height * texelChannels)
        return;
    const MipLevel finer = loadMipLevel(arguments, arguments.mipLevel - 1);
    const uint channel = index % texelChannels;
    const uint texel = index / texelChannels;
    const uint2 position = uint2(texel % level.width, texel / level.width) * 2;
    const uint first = finer.first + position.y * finer.width + position.x;
    const float sum = arguments.texels[first * texelChannels + channel] + arguments.texels[(first + 1) * texelChannels + channel]
                      + arguments.texels[(first + finer.width) * texelChannels + channel]
                      + arguments.texels[(first + finer.width + 1) * texelChannels + channel];
    arguments.texels[(level.first + texel) * texelChannels + channel] = 0.25 * sum;
}

float loadAccumulated(Arguments arguments, MipLevel level, int2 texel, uint channel) {
    const int2 clamped = clamp(texel, int2(0), int2(level.width, level.height) - 1);
    return atomicLoad(arguments.texelAccumulator + (level.first + uint(clamped.y) * level.width + uint(clamped.x)) * texelChannels + channel);
}

//! The backward pass of texture2d_mip: the gradient of the coarser level, bilinearly upsampled with clamped taps and scaled by 0.25, onto the finer level.
void spreadMipGradient(Arguments arguments, uint index) {
    const MipLevel finer = loadMipLevel(arguments, arguments.mipLevel - 1);
    if (index >= finer.width * finer.height * texelChannels)
        return;
    const MipLevel level = loadMipLevel(arguments, arguments.mipLevel);
    const uint channel = index % texelChannels;
    const uint texel = index / texelChannels;
    const float2 position = (float2(texel % finer.width, texel / finer.width) + 0.5) * 0.5 - 0.5;
    const float2 base = floor(position);
    const float2 f = position - base;
    const int2 corner = int2(base);
    const float upsampled =
        lerp(lerp(loadAccumulated(arguments, level, corner, channel), loadAccumulated(arguments, level, corner + int2(1, 0), channel), f.x),
             lerp(loadAccumulated(arguments, level, corner + int2(0, 1), channel), loadAccumulated(arguments, level, corner + int2(1, 1), channel), f.x), f.y);
    atomicAdd(arguments.texelAccumulator + (finer.first + texel) * texelChannels + channel, 0.25 * upsampled);
}
