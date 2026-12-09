import NoorRHI;
#include "NoorRay/Shaders/Materials/TextureRecords.h"

float4 unpackTexel(uint packed) {
    return float4(float(packed & 0xFFu), float((packed >> 8u) & 0xFFu), float((packed >> 16u) & 0xFFu), float(packed >> 24u)) / 255.0;
}

uint packTexel(float4 value) {
    const uint4 bytes = uint4(round(saturate(value) * 255.0));
    return bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u);
}

uint wordsOf(uint layout) {
    if (layout == texelLayoutRgba8)
        return 1u;
    return layout == texelLayoutRgba32Float ? 4u : 2u;
}

float4 readTexel(Ptr<uint> texels, uint index, uint layout) {
    const uint at = index * wordsOf(layout);
    if (layout == texelLayoutRgba8)
        return unpackTexel(texels[at]);
    if (layout == texelLayoutRgba32Float)
        return float4(asfloat(texels[at]), asfloat(texels[at + 1u]), asfloat(texels[at + 2u]), asfloat(texels[at + 3u]));
    const uint2 words = uint2(texels[at], texels[at + 1u]);
    const uint4 halves = uint4(words.x & 0xFFFFu, words.x >> 16u, words.y & 0xFFFFu, words.y >> 16u);
    if (layout == texelLayoutRgba16Unorm)
        return float4(halves) / 65535.0;
    return f16tof32(halves);
}

void writeTexel(Ptr<uint> texels, uint index, uint layout, float4 value) {
    const uint at = index * wordsOf(layout);
    if (layout == texelLayoutRgba8) {
        texels[at] = packTexel(value);
        return;
    }
    if (layout == texelLayoutRgba32Float) {
        texels[at] = asuint(value.x);
        texels[at + 1u] = asuint(value.y);
        texels[at + 2u] = asuint(value.z);
        texels[at + 3u] = asuint(value.w);
        return;
    }
    const uint4 halves = layout == texelLayoutRgba16Unorm ? uint4(round(saturate(value) * 65535.0)) : f32tof16(value);
    texels[at] = halves.x | (halves.y << 16u);
    texels[at + 1u] = halves.z | (halves.w << 16u);
}

float3 decodeSrgb(float3 value) { return select(value <= 0.04045, value / 12.92, pow((value + 0.055) / 1.055, 2.4)); }

float3 encodeSrgb(float3 value) { return select(value <= 0.0031308, value * 12.92, 1.055 * pow(max(value, 0.0), 1.0 / 2.4) - 0.055); }

//! The curve of a channel at a stored value, between its entries; outside [0, 1] it continues the line of its end entries, which a linear space keeps.
float readCurve(Ptr<float> conversion, uint channel, float value) {
    const float at = value * float(texelCurveSize - 1u);
    const uint below = uint(clamp(floor(at), 0.0, float(texelCurveSize - 2u)));
    const Ptr<float> curve = conversion + texelMatrixSize + channel * texelCurveSize;
    return lerp(curve[below], curve[below + 1u], at - float(below));
}

float3 convert(Ptr<float> conversion, float3 value) {
    const float3 curved = float3(readCurve(conversion, 0u, value.x), readCurve(conversion, 1u, value.y), readCurve(conversion, 2u, value.z));
    float3 result;
    for (uint row = 0; row < 3u; ++row)
        result[row] = dot(float3(conversion[row * 4u], conversion[row * 4u + 1u], conversion[row * 4u + 2u]), curved) + conversion[row * 4u + 3u];
    return result;
}

[shader("compute")]
[numthreads(texelGroupSide, texelGroupSide, 1)]
void prepareTexels(uint3 id : SV_DispatchThreadID) {
    const TexelPrepareArguments arguments = rootArguments<TexelPrepareArguments>();
    if (id.x >= arguments.width || id.y >= arguments.height)
        return;
    const uint index = id.y * arguments.stride + id.x;
    //! The base level: the stored values, sRGB-encoded or not, times alpha, as Cycles multiplies the bytes of a straight image, then in scene linear.
    if (arguments.level == 0) {
        float4 texel = readTexel(arguments.source, id.y * arguments.sourceStride + id.x, arguments.sourceLayout);
        if (arguments.change == texelChangeOpaque)
            texel.w = 1.0;
        else if (arguments.change == texelChangeMultiply)
            texel.xyz *= texel.w;
        //! Cycles converts the colours without alpha and multiplies them by it again.
        if (arguments.converts != 0) {
            const bool partial = texel.w > 0.0 && texel.w < 1.0;
            texel.xyz = convert(arguments.conversion, partial ? texel.xyz / texel.w : texel.xyz) * (partial ? texel.w : 1.0);
        }
        writeTexel(arguments.destination, index, arguments.layout, texel);
        return;
    }
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    for (uint corner = 0; corner < 4; ++corner) {
        const uint2 at = min(id.xy * 2u + uint2(corner & 1u, corner >> 1u), uint2(arguments.sourceWidth - 1, arguments.sourceHeight - 1));
        float4 texel = readTexel(arguments.source, at.y * arguments.sourceStride + at.x, arguments.layout);
        if (arguments.srgb != 0)
            texel.xyz = decodeSrgb(texel.xyz);
        sum += texel;
    }
    float4 average = sum * 0.25;
    if (arguments.srgb != 0)
        average.xyz = encodeSrgb(average.xyz);
    writeTexel(arguments.destination, index, arguments.layout, average);
}
