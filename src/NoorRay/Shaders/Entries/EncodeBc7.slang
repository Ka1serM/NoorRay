import NoorRHI;
#include "NoorRay/Shaders/Materials/TextureRecords.h"

static const uint bc7Weights[16] = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };

float3 encodeSrgb(float3 value) {
    const float3 low = value * 12.92;
    const float3 high = 1.055 * pow(max(value, 0.0), 1.0 / 2.4) - 0.055;
    return select(value <= 0.0031308, low, high);
}

//! A texel as the bytes that the block stores, from 0 to 255.
float4 loadTexel(Bc7EncodeArguments arguments, uint2 texel) {
    const int2 at = int2(min(texel, uint2(arguments.width - 1, arguments.height - 1)));
    float4 value = saturate(arguments.source.Load(at, int(arguments.level)));
    if (arguments.srgb != 0)
        value.xyz = saturate(encodeSrgb(value.xyz));
    return round(value * 255.0);
}

//! Mode 6 stores 7 bits per channel and one shared low bit per endpoint; the low bit of the smaller error wins.
uint4 quantize(float4 endpoint, out uint lowBit) {
    uint4 best = uint4(0, 0, 0, 0);
    float bestError = 1e30;
    lowBit = 0;
    for (uint bit = 0; bit < 2; ++bit) {
        const float4 levels = clamp(round((endpoint - float(bit)) * 0.5), 0.0, 127.0);
        const float4 difference = levels * 2.0 + float(bit) - endpoint;
        const float error = dot(difference, difference);
        if (error < bestError) {
            bestError = error;
            best = uint4(levels);
            lowBit = bit;
        }
    }
    return best;
}

float4 expand(uint4 levels, uint lowBit) { return float4(levels * 2u + lowBit); }

float4 interpolate(float4 first, float4 second, uint index) {
    const float weight = float(bc7Weights[index]);
    return floor((first * (64.0 - weight) + second * weight + 32.0) / 64.0);
}

//! The indices of the closest palette entries, and the summed squared error of the block.
float chooseIndices(float4 texels[16], float4 first, float4 second, out uint indices[16]) {
    float total = 0.0;
    for (uint texel = 0; texel < 16; ++texel) {
        float bestError = 1e30;
        uint bestIndex = 0;
        for (uint index = 0; index < 16; ++index) {
            const float4 difference = interpolate(first, second, index) - texels[texel];
            const float error = dot(difference, difference);
            if (error < bestError) {
                bestError = error;
                bestIndex = index;
            }
        }
        indices[texel] = bestIndex;
        total += bestError;
    }
    return total;
}

struct Bc7Fit {
    uint4 first;
    uint4 second;
    uint firstBit;
    uint secondBit;
    uint indices[16];
    float error;
};

Bc7Fit fitEndpoints(float4 texels[16], float4 first, float4 second) {
    Bc7Fit fit;
    fit.first = quantize(clamp(first, 0.0, 255.0), fit.firstBit);
    fit.second = quantize(clamp(second, 0.0, 255.0), fit.secondBit);
    fit.error = chooseIndices(texels, expand(fit.first, fit.firstBit), expand(fit.second, fit.secondBit), fit.indices);
    return fit;
}

void writeBits(inout uint words[4], inout uint position, uint value, uint count) {
    const uint word = position >> 5u;
    const uint shift = position & 31u;
    words[word] |= value << shift;
    if (shift + count > 32u)
        words[word + 1] |= value >> (32u - shift);
    position += count;
}

//! One thread encodes one 4x4 block in BC7 mode 6: endpoints on the principal axis, refined once by least squares.
[shader("compute")]
[numthreads(bc7GroupSide, bc7GroupSide, 1)]
void encodeBc7(uint3 id : SV_DispatchThreadID) {
    const Bc7EncodeArguments arguments = rootArguments<Bc7EncodeArguments>();
    const uint2 blocks = (uint2(arguments.width, arguments.height) + 3u) / 4u;
    if (id.x >= blocks.x || id.y >= blocks.y)
        return;
    float4 texels[16];
    float4 mean = float4(0.0, 0.0, 0.0, 0.0);
    float4 low = float4(255.0, 255.0, 255.0, 255.0);
    float4 high = float4(0.0, 0.0, 0.0, 0.0);
    for (uint texel = 0; texel < 16; ++texel) {
        texels[texel] = loadTexel(arguments, id.xy * 4u + uint2(texel & 3u, texel >> 2u));
        mean += texels[texel];
        low = min(low, texels[texel]);
        high = max(high, texels[texel]);
    }
    mean /= 16.0;
    float4x4 covariance = float4x4(0.0);
    for (uint texel = 0; texel < 16; ++texel) {
        const float4 offset = texels[texel] - mean;
        covariance += float4x4(offset * offset.x, offset * offset.y, offset * offset.z, offset * offset.w);
    }
    float4 axis = high - low;
    for (uint step = 0; step < 8; ++step) {
        axis = mul(covariance, axis);
        const float length = max(max(abs(axis.x), abs(axis.y)), max(abs(axis.z), abs(axis.w)));
        axis = length > 0.0 ? axis / length : float4(0.0, 0.0, 0.0, 0.0);
    }
    float smallest = 0.0;
    float largest = 0.0;
    const float axisLength = dot(axis, axis);
    if (axisLength > 0.0) {
        axis /= sqrt(axisLength);
        smallest = 1e30;
        largest = -1e30;
        for (uint texel = 0; texel < 16; ++texel) {
            const float projection = dot(texels[texel] - mean, axis);
            smallest = min(smallest, projection);
            largest = max(largest, projection);
        }
    }
    Bc7Fit fit = fitEndpoints(texels, mean + axis * smallest, mean + axis * largest);

    //! Least squares for the endpoints that the chosen indices interpolate.
    float a = 0.0, b = 0.0, c = 0.0;
    float4 towardFirst = float4(0.0, 0.0, 0.0, 0.0);
    float4 towardSecond = float4(0.0, 0.0, 0.0, 0.0);
    for (uint texel = 0; texel < 16; ++texel) {
        const float weight = float(bc7Weights[fit.indices[texel]]) / 64.0;
        a += (1.0 - weight) * (1.0 - weight);
        b += (1.0 - weight) * weight;
        c += weight * weight;
        towardFirst += (1.0 - weight) * texels[texel];
        towardSecond += weight * texels[texel];
    }
    const float determinant = a * c - b * b;
    if (abs(determinant) > 1e-6) {
        const Bc7Fit refined = fitEndpoints(texels, (c * towardFirst - b * towardSecond) / determinant, (a * towardSecond - b * towardFirst) / determinant);
        if (refined.error < fit.error)
            fit = refined;
    }

    //! The first index has an implied high bit of zero, so a block whose first index is high swaps its endpoints.
    if (fit.indices[0] >= 8u) {
        const uint4 first = fit.first;
        fit.first = fit.second;
        fit.second = first;
        const uint firstBit = fit.firstBit;
        fit.firstBit = fit.secondBit;
        fit.secondBit = firstBit;
        for (uint texel = 0; texel < 16; ++texel)
            fit.indices[texel] = 15u - fit.indices[texel];
    }
    uint words[4] = { 0u, 0u, 0u, 0u };
    uint position = 0u;
    writeBits(words, position, 1u << 6u, 7u);
    for (uint channel = 0; channel < 4; ++channel) {
        writeBits(words, position, fit.first[channel], 7u);
        writeBits(words, position, fit.second[channel], 7u);
    }
    writeBits(words, position, fit.firstBit, 1u);
    writeBits(words, position, fit.secondBit, 1u);
    writeBits(words, position, fit.indices[0], 3u);
    for (uint texel = 1; texel < 16; ++texel)
        writeBits(words, position, fit.indices[texel], 4u);
    arguments.blocks[id.y * arguments.rowBlocks + id.x] = uint4(words[0], words[1], words[2], words[3]);
}
