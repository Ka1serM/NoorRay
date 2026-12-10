#pragma once

#include "SurfaceGrid.slang"

static const float3 luminanceWeights = float3(0.2126, 0.7152, 0.0722);

float getRowSine(Arguments arguments, uint row) {
    return sin(pi * (float(row) + 0.5) / float(arguments.environmentHeight));
}

//! The sampling weight of a texel is its luminance times the sine of its row, so that the density is proportional to the luminance per solid angle.
void accumulateEnvironmentRow(Arguments arguments, uint row) {
    const float sine = getRowSine(arguments, row);
    float sum = 0.0;
    for (uint column = 0; column < arguments.environmentWidth; ++column) {
        const uint texel = row * arguments.environmentWidth + column;
        sum += max(dot(loadEnvironment(arguments, texel * 3), luminanceWeights), 0.0) * sine;
        arguments.environmentRows[texel] = sum;
    }
}

void accumulateEnvironmentMarginal(Arguments arguments) {
    float sum = 0.0;
    for (uint row = 0; row < arguments.environmentHeight; ++row) {
        sum += arguments.environmentRows[(row + 1) * arguments.environmentWidth - 1];
        arguments.environmentMarginal[row] = sum;
    }
}

uint findInterval(Ptr<float> sums, uint count, float value) {
    uint low = 0;
    uint high = count - 1;
    while (low < high) {
        const uint middle = (low + high) / 2;
        if (sums[middle] <= value)
            low = middle + 1;
        else
            high = middle;
    }
    return low;
}

float getEnvironmentTotal(Arguments arguments) {
    return arguments.environmentMarginal[arguments.environmentHeight - 1];
}

float getTexelWeight(Arguments arguments, uint2 texel) {
    const uint index = texel.y * arguments.environmentWidth + texel.x;
    return arguments.environmentRows[index] - (texel.x > 0 ? arguments.environmentRows[index - 1] : 0.0);
}

float3 getEnvironmentDirection(float2 unit) {
    const float phi = (unit.x - 0.5) * 2.0 * pi;
    const float theta = unit.y * pi;
    return float3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
}

float2 getEnvironmentUnit(float3 direction) {
    return float2(atan2(direction.y, direction.x) / (2.0 * pi) + 0.5, acos(clamp(direction.z, -1.0, 1.0)) / pi);
}

//! The solid angle density of the piecewise constant distribution over the texels.
float getEnvironmentPdf(Arguments arguments, float3 direction) {
    const float total = getEnvironmentTotal(arguments);
    const float sine = sqrt(max(0.0, 1.0 - direction.z * direction.z));
    if (total <= 0.0 || sine <= 0.0)
        return 0.0;
    const float2 unit = getEnvironmentUnit(direction);
    const uint2 size = uint2(arguments.environmentWidth, arguments.environmentHeight);
    const uint2 texel = min(uint2(unit * float2(size)), size - 1);
    return getTexelWeight(arguments, texel) * float(size.x * size.y) / (total * 2.0 * pi * pi * sine);
}

//! Picks a row by the marginal sums, a texel in it by its row sums and a uniform point in the texel.
bool sampleEnvironment(Arguments arguments, float4 random, out float3 direction) {
    direction = float3(0.0, 0.0, 1.0);
    const float total = getEnvironmentTotal(arguments);
    if (total <= 0.0)
        return false;
    const uint row = findInterval(arguments.environmentMarginal, arguments.environmentHeight, random.x * total);
    const Ptr<float> rowSums = arguments.environmentRows + row * arguments.environmentWidth;
    const uint column = findInterval(rowSums, arguments.environmentWidth, random.y * rowSums[arguments.environmentWidth - 1]);
    const float2 unit = (float2(column, row) + random.zw) / float2(arguments.environmentWidth, arguments.environmentHeight);
    direction = getEnvironmentDirection(unit);
    return true;
}
