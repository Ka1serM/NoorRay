import NoorRHI;
import SceneRecords;
import Common.Math;
#include "NoorRay/Shaders/Scene/VolumeBricks.h"

//! The value at one entry of the values of a grid: its float, or its three for a vector grid.
float3 sourceEntry(BrickSource source, uint index) {
    if ((uint(source.origin.w) & brickSourceVector) == 0u)
        return float3(source.values[index], 0.0, 0.0);
    return float3(source.values[3u * index], source.values[3u * index + 1u], source.values[3u * index + 2u]);
}

//! The value of a grid at one of its voxels; 0 outside its leaves and tiles.
float3 sourceVoxel(BrickSource source, int3 voxel) {
    const float3 zero = float3(0.0, 0.0, 0.0);
    if ((uint(source.origin.w) & brickSourceDense) != 0u) {
        const int3 at = voxel - source.origin.xyz;
        if (any(at < int3(0, 0, 0)) || any(at >= int3(source.size.xyz)))
            return zero;
        return sourceEntry(source, (uint(at.z) * source.size.y + uint(at.y)) * source.size.x + uint(at.x));
    }
    const int3 leaf = (voxel >> 3) - source.origin.xyz;
    if (any(leaf < int3(0, 0, 0)))
        return zero;
    const uint3 node = uint3(leaf) >> 3;
    if (any(node >= source.size.xyz))
        return zero;
    const uint slot = source.nodes[(node.z * source.size.y + node.y) * source.size.x + node.x];
    if (slot == invalidIndex)
        return zero;
    const uint3 inNode = uint3(leaf) & 7u;
    const uint entry = source.entries[slot * 512u + ((inNode.x << 6) | (inNode.y << 3) | inNode.z)];
    if (entry == invalidIndex)
        return zero;
    if ((entry & brickSourceTile) != 0)
        return source.tiles[entry & ~brickSourceTile].xyz;
    const uint3 inLeaf = uint3(voxel & 7);
    return sourceEntry(source, entry * 512u + ((inLeaf.x << 6) | (inLeaf.y << 3) | inLeaf.z));
}

//! The value of a grid at a voxel of the volume: the voxel itself when the grid has the index space of the volume, else trilinear between its voxels.
float3 sourceValue(BrickSource source, int3 voxel) {
    if (source.size.w == 1u)
        return sourceVoxel(source, voxel);
    const float4 point = float4(float3(voxel), 1.0);
    const float3 p = float3(dot(source.toSource[0], point), dot(source.toSource[1], point), dot(source.toSource[2], point));
    const float3 base = floor(p);
    const float3 f = p - base;
    const int3 corner = int3(base);
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint index = 0; index < 8u; ++index) {
        const uint3 offset = uint3(index & 1u, (index >> 1) & 1u, index >> 2);
        const float3 weight = lerp(1.0 - f, f, float3(offset));
        const float share = weight.x * weight.y * weight.z;
        if (share > 0.0)
            sum += share * sourceVoxel(source, corner + int3(offset));
    }
    return sum;
}

float3 rampValue(BrickBuildArguments arguments, BrickField field, float value) {
    const float position = clamp(value * field.inverseMaximum, 0.0, 1.0) * float(field.count - 1u);
    const uint below = min(uint(position), field.count - 1u);
    const uint above = min(below + 1u, field.count - 1u);
    return lerp(arguments.fieldValues[field.first + below].xyz, arguments.fieldValues[field.first + above].xyz, position - float(below));
}

float3 fieldValue(BrickBuildArguments arguments, BrickField field, int3 voxel) {
    if (field.count == 0u)
        return field.value.xyz;
    const float3 value = sourceValue(arguments.sources[field.grid], voxel);
    if (field.weights.w == 0.0)
        return rampValue(arguments, field, dot(value, field.weights.xyz));
    return float3(rampValue(arguments, field, value.x).x, rampValue(arguments, field, value.y).y, rampValue(arguments, field, value.z).z);
}

float densityAt(BrickBuildArguments arguments, int3 voxel) {
    return max(fieldValue(arguments, arguments.density, voxel).x * fieldValue(arguments, arguments.densityFactor, voxel).x, 0.0);
}

//! The emission terms of the volume reader of the host; a blackbody adds the Principled Volume of Cycles.
float3 emissionAt(BrickBuildArguments arguments, int3 voxel) {
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint index = 0; index < arguments.emissionCount; ++index) {
        const BrickEmission term = arguments.emissions[index];
        float3 value = max(fieldValue(arguments, term.color, voxel), 0.0) * max(fieldValue(arguments, term.strength, voxel).x, 0.0);
        const float intensity = term.blackbody.x;
        if (intensity >= 0.0) {
            const float sigma = 5.670373e-8 * 1e-6 / pi;
            const float kelvin = max(fieldValue(arguments, term.temperature, voxel).x * fieldValue(arguments, term.temperatureGrid, voxel).x, 0.0);
            const float power = sigma * (1.0 + intensity * (kelvin * kelvin * kelvin * kelvin - 1.0));
            const uint entry = uint(clamp((kelvin - 800.0) / 20.0 + 0.5, 0.0, float(brickBlackbodyEntries - 1u)));
            value *= arguments.blackbody[entry].xyz * max(power, 0.0);
        }
        sum += value;
    }
    return sum;
}

//! A half at or below value, and one at or above it, so the halves of a cell bound its densities.
uint halfBelow(float value) {
    uint bits = f32tof16(min(value, 65504.0));
    if (bits != 0u && f16tof32(bits) > value)
        --bits;
    return bits;
}

uint halfAbove(float value) {
    uint bits = f32tof16(min(value, 65504.0));
    if (f16tof32(bits) < value && bits < 0x7bffu)
        ++bits;
    return bits;
}

//! The unsigned 11- and 10-bit floats of B10G11R11: the half without its sign and the low bits of its mantissa.
uint packB10g11r11(float3 value) {
    const float3 clamped = clamp(value, 0.0, 65000.0);
    const uint3 halves = f32tof16(clamped);
    return ((halves.x >> 4) & 0x7ffu) | (((halves.y >> 4) & 0x7ffu) << 11) | (((halves.z >> 5) & 0x3ffu) << 22);
}

int3 brickVoxel(BrickBuildArguments arguments, int4 cell, uint3 sample) {
    return arguments.origin.xyz + cell.xyz * int(volumeBrickSize) + int3(sample);
}

void markCell(BrickBuildArguments arguments, uint index) {
    const int4 cell = arguments.cells[index];
    float low = floatMax;
    float high = 0.0;
    float emits = 0.0;
    for (uint z = 0; z < volumeBrickSamples; ++z)
        for (uint y = 0; y < volumeBrickSamples; ++y)
            for (uint x = 0; x < volumeBrickSamples; ++x) {
                const int3 voxel = brickVoxel(arguments, cell, uint3(x, y, z));
                const float density = densityAt(arguments, voxel);
                low = min(low, density);
                high = max(high, density);
                if (arguments.emissionCount != 0u)
                    emits = max(emits, maxComponent(emissionAt(arguments, voxel)));
            }
    atomicMax(arguments.maximum, asuint(high));
    uint2 record;
    if (emits <= 0.0 && high <= arguments.clipping)
        record = uint2(brickNone, 0u);
    else if (emits <= 0.0 && arguments.hasAlbedo == 0u && high - low <= 1e-3 * high) {
        const uint middle = f32tof16(min(0.5 * (low + high), 65504.0));
        record = uint2(brickNone, middle | (middle << 16));
    } else
        record = uint2((index + 1u) | (emits > 0.0 ? brickEmits : 0u), halfBelow(low) | (halfAbove(high) << 16));
    arguments.records[cell.w] = record;
}

//! The cell of the brick of an atlas texel and the sample in it; false for a texel past the bricks or of a cell without one.
bool atlasTexel(BrickBuildArguments arguments, uint3 texel, out int4 cell, out uint2 record, out uint3 sample) {
    const uint3 brick = texel / volumeBrickSamples;
    sample = texel - brick * volumeBrickSamples;
    cell = int4(0, 0, 0, 0);
    record = uint2(brickNone, 0u);
    if (any(brick >= arguments.atlas.xyz))
        return false;
    const uint index = (brick.z * arguments.atlas.y + brick.y) * arguments.atlas.x + brick.x;
    if (index >= arguments.atlas.w)
        return false;
    cell = arguments.cells[index];
    record = arguments.records[cell.w];
    return record.x != brickNone;
}

void writeDensity(BrickBuildArguments arguments, uint word) {
    const uint rowWords = arguments.pitch.x / 4u;
    const uint row = word / rowWords;
    const uint3 size = arguments.atlas.xyz * volumeBrickSamples;
    const uint3 first = uint3((word - row * rowWords) * 4u / arguments.pitch.z, row % size.y, row / size.y);
    const uint texels = 4u / arguments.pitch.z;
    const float levels = arguments.pitch.z == 1u ? 255.0 : 65535.0;
    uint packed = 0u;
    for (uint part = 0; part < texels; ++part) {
        const uint3 texel = uint3(first.x + part, first.y, first.z);
        int4 cell;
        uint2 record;
        uint3 sample;
        if (texel.x >= size.x || !atlasTexel(arguments, texel, cell, record, sample))
            continue;
        const float low = f16tof32(record.y & 0xffffu);
        const float high = f16tof32(record.y >> 16);
        const float density = densityAt(arguments, brickVoxel(arguments, cell, sample));
        const float share = high > low ? saturate((density - low) / (high - low)) : 0.0;
        packed |= uint(round(share * levels)) << (part * 32u / texels);
    }
    arguments.densityWords[word] = packed;
}

void writeEmission(BrickBuildArguments arguments, uint word) {
    const uint rowWords = arguments.pitch.y / 4u;
    const uint row = word / rowWords;
    const uint3 size = arguments.atlas.xyz * volumeBrickSamples;
    const uint3 texel = uint3(word - row * rowWords, row % size.y, row / size.y);
    int4 cell;
    uint2 record;
    uint3 sample;
    float3 emission = float3(0.0, 0.0, 0.0);
    if (texel.x < size.x && atlasTexel(arguments, texel, cell, record, sample) && (record.x & brickEmits) != 0u)
        emission = emissionAt(arguments, brickVoxel(arguments, cell, sample));
    arguments.emissionWords[word] = packB10g11r11(emission);
}

//! The colour of every cell with a brick, in the rows of the emission atlas.
void writeAlbedo(BrickBuildArguments arguments, uint word) {
    const uint rowWords = arguments.pitch.y / 4u;
    const uint row = word / rowWords;
    const uint3 size = arguments.atlas.xyz * volumeBrickSamples;
    const uint3 texel = uint3(word - row * rowWords, row % size.y, row / size.y);
    int4 cell;
    uint2 record;
    uint3 sample;
    float3 albedo = float3(0.0, 0.0, 0.0);
    if (texel.x < size.x && atlasTexel(arguments, texel, cell, record, sample))
        albedo = max(fieldValue(arguments, arguments.albedo, brickVoxel(arguments, cell, sample)), 0.0);
    arguments.albedoWords[word] = packB10g11r11(albedo);
}

//! The passes that build the bricks of a volume from its grids: mark each cell, then fill the words of the density and the emission atlas.
[shader("compute")]
[numthreads(brickGroupSize, 1, 1)]
void buildBricks(uint3 id : SV_DispatchThreadID) {
    const BrickBuildArguments arguments = rootArguments<BrickBuildArguments>();
    const uint index = id.y * brickDispatchWidth + id.x;
    if (index >= arguments.threads)
        return;
    if (arguments.pass == 0u)
        markCell(arguments, index);
    else if (arguments.pass == 1u)
        writeDensity(arguments, index);
    else if (arguments.pass == 2u)
        writeEmission(arguments, index);
    else
        writeAlbedo(arguments, index);
}
