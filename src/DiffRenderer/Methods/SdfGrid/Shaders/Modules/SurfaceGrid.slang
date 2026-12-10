#pragma once

#include "SurfaceRendering.h"

typealias Arguments = SurfaceRendering::Arguments;
typealias Grid = SurfaceRendering::Grid;

static const uint materialChannels = SurfaceRendering::materialChannels;
static const float pi = 3.14159265358979;

struct Random {
    uint state;

    __init(uint a, uint b) {
        state = hash(a ^ hash(b + 0x9e3779b9u));
    }

    static uint hash(uint value) {
        const uint state = value * 747796405u + 2891336453u;
        const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }

    [mutating]
    float next() {
        state = hash(state);
        return float(state >> 8) * (1.0 / 16777216.0);
    }

    [mutating]
    float2 next2() {
        const float first = next();
        return float2(first, next());
    }
}

struct Cell {
    uint base;
    uint rowStride;
    uint sliceStride;
    float3 fraction;

    uint getCorner(uint corner) {
        return base + (corner & 1) + ((corner >> 1) & 1) * rowStride + (corner >> 2) * sliceStride;
    }

    float getWeight(uint corner) {
        return getCornerWeight(corner, fraction);
    }
}

[Differentiable]
float getCornerWeight(no_diff uint corner, float3 fraction) {
    const float3 bits = float3(float(corner & 1), float((corner >> 1) & 1), float(corner >> 2));
    const float3 weights = bits * fraction + (1.0 - bits) * (1.0 - fraction);
    return weights.x * weights.y * weights.z;
}

//! The derivatives of getCornerWeight along x, y and z, in grid units.
[Differentiable]
float3 getCornerSlope(no_diff uint corner, float3 fraction) {
    const float3 bits = float3(float(corner & 1), float((corner >> 1) & 1), float(corner >> 2));
    const float3 weights = bits * fraction + (1.0 - bits) * (1.0 - fraction);
    const float3 signs = bits * 2.0 - 1.0;
    return signs * float3(weights.y * weights.z, weights.x * weights.z, weights.x * weights.y);
}

float3 getUpperBound(Grid grid) {
    return grid.origin.xyz + float3(grid.size.xyz - 1) * grid.origin.w;
}

bool isInside(Grid grid, float3 position) {
    return all(position > grid.origin.xyz) && all(position < getUpperBound(grid));
}

Cell getCell(Grid grid, float3 position) {
    const float3 last = float3(grid.size.xyz - 1);
    const float3 local = clamp((position - grid.origin.xyz) / grid.origin.w, float3(0.0), last);
    const uint3 node = min(uint3(local), grid.size.xyz - 2);
    Cell cell;
    cell.rowStride = grid.size.x;
    cell.sliceStride = grid.size.x * grid.size.y;
    cell.base = node.x + node.y * cell.rowStride + node.z * cell.sliceStride;
    cell.fraction = local - float3(node);
    return cell;
}

int3 getNodePosition(Grid grid, uint index) {
    return int3(int(index % grid.size.x), int((index / grid.size.x) % grid.size.y), int(index / (grid.size.x * grid.size.y)));
}

uint getNodeIndex(Grid grid, int3 node) {
    return uint(node.x) + uint(node.y) * grid.size.x + uint(node.z) * grid.size.x * grid.size.y;
}

bool isNode(Grid grid, int3 node) {
    return all(node >= 0) && all(node < int3(grid.size.xyz));
}

int3 getNeighbourOffset(uint neighbour) {
    int3 offset = int3(0);
    offset[neighbour / 2] = (neighbour & 1) != 0 ? 1 : -1;
    return offset;
}

float sampleScalar(Ptr<float> values, Cell cell) {
    float value = 0.0;
    [ForceUnroll]
    for (uint corner = 0; corner < 8; ++corner)
        value += cell.getWeight(corner) * values[cell.getCorner(corner)];
    return value;
}

float3 sampleSlope(Ptr<float> values, Cell cell, float voxel) {
    float3 slope = float3(0.0);
    [ForceUnroll]
    for (uint corner = 0; corner < 8; ++corner)
        slope += getCornerSlope(corner, cell.fraction) * values[cell.getCorner(corner)];
    return slope / voxel;
}

float sampleSdf(Arguments arguments, float3 position) {
    return sampleScalar(arguments.sdf, getCell(arguments.grid, position));
}

//! The directional derivative of the SDF along the unit direction, with the gradient normalized as in the code of Wang et al. 2024.
float getDirectionalSlope(Arguments arguments, Cell cell, float3 direction) {
    return dot(normalize(sampleSlope(arguments.sdf, cell, arguments.grid.origin.w)), direction);
}

void addScalarGradient(AtomicPtr<float> gradients, Cell cell, float gradient) {
    if (gradient == 0.0 || !isfinite(gradient))
        return;
    [ForceUnroll]
    for (uint corner = 0; corner < 8; ++corner)
        atomicAdd(gradients + cell.getCorner(corner), cell.getWeight(corner) * gradient);
}

struct Material : IDifferentiable {
    float3 albedo;
    float roughness;
    float metallic;
}

//! The SDF and the material at the eight corners of one cell, as the differentiable inputs of the shading.
struct CellValues : IDifferentiable {
    float sdf[8];
    float3 albedo[8];
    float roughness[8];
    float metallic[8];
}

CellValues loadCell(Arguments arguments, Cell cell) {
    CellValues values;
    [ForceUnroll]
    for (uint corner = 0; corner < 8; ++corner) {
        const uint node = cell.getCorner(corner);
        const Ptr<float> material = arguments.material + node * materialChannels;
        values.sdf[corner] = arguments.sdf[node];
        values.albedo[corner] = float3(material[0], material[1], material[2]);
        values.roughness[corner] = material[3];
        values.metallic[corner] = material[4];
    }
    return values;
}

[Differentiable]
float interpolateSdf(CellValues values, float3 fraction) {
    float value = 0.0;
    [ForceUnroll]
    for (uint corner = 0; corner < 8; ++corner)
        value += getCornerWeight(corner, fraction) * values.sdf[corner];
    return value;
}

[Differentiable]
float3 interpolateSdfSlope(CellValues values, float3 fraction, no_diff float voxel) {
    float3 slope = float3(0.0);
    [ForceUnroll]
    for (uint corner = 0; corner < 8; ++corner)
        slope += getCornerSlope(corner, fraction) * values.sdf[corner];
    return slope / voxel;
}

[Differentiable]
Material interpolateMaterial(CellValues values, float3 fraction) {
    Material material;
    material.albedo = float3(0.0);
    material.roughness = 0.0;
    material.metallic = 0.0;
    [ForceUnroll]
    for (uint corner = 0; corner < 8; ++corner) {
        const float weight = getCornerWeight(corner, fraction);
        material.albedo += weight * values.albedo[corner];
        material.roughness += weight * values.roughness[corner];
        material.metallic += weight * values.metallic[corner];
    }
    return material;
}

Material sampleMaterial(Arguments arguments, Cell cell) {
    return interpolateMaterial(loadCell(arguments, cell), cell.fraction);
}

float3 sampleNormal(Arguments arguments, Cell cell) {
    return normalize(sampleSlope(arguments.sdf, cell, arguments.grid.origin.w));
}

//! Sums the gradients of the samples of one pixel that land in the same cell, so that each cell costs one set of atomics per run of samples.
struct PendingCell {
    static const uint emptyBase = 0xffffffffu;
    Cell cell;
    CellValues.Differential gradient;

    __init() {
        cell.base = emptyBase;
        cell.rowStride = 0;
        cell.sliceStride = 0;
        cell.fraction = float3(0.0);
        gradient = CellValues.dzero();
    }

    [mutating]
    void add(Arguments arguments, Cell target, CellValues.Differential value) {
        if (target.base == cell.base) {
            gradient = CellValues.dadd(gradient, value);
            return;
        }
        flush(arguments);
        cell = target;
        gradient = value;
    }

    void flush(Arguments arguments) {
        if (cell.base == emptyBase)
            return;
        [ForceUnroll]
        for (uint corner = 0; corner < 8; ++corner) {
            const uint node = cell.getCorner(corner);
            const AtomicPtr<float> material = arguments.materialGradient + node * materialChannels;
            addFinite(arguments.sdfGradient + node, gradient.sdf[corner]);
            addFinite(material, gradient.albedo[corner].x);
            addFinite(material + 1, gradient.albedo[corner].y);
            addFinite(material + 2, gradient.albedo[corner].z);
            addFinite(material + 3, gradient.roughness[corner]);
            addFinite(material + 4, gradient.metallic[corner]);
        }
    }
}

void addFinite(AtomicPtr<float> target, float value) {
    if (value != 0.0 && isfinite(value))
        atomicAdd(target, value);
}

float2 getEnvironmentCoordinate(Arguments arguments, float3 direction) {
    const float u = (atan2(direction.y, direction.x) / (2.0 * pi) + 0.5) * float(arguments.environmentWidth) - 0.5;
    const float v = acos(clamp(direction.z, -1.0, 1.0)) / pi * float(arguments.environmentHeight) - 0.5;
    return float2(u, clamp(v, 0.0, float(arguments.environmentHeight - 1)));
}

uint getEnvironmentTexel(Arguments arguments, int2 texel) {
    const uint x = uint((texel.x % int(arguments.environmentWidth) + int(arguments.environmentWidth)) % int(arguments.environmentWidth));
    const uint y = uint(clamp(texel.y, 0, int(arguments.environmentHeight) - 1));
    return (y * arguments.environmentWidth + x) * 3;
}

float3 loadEnvironment(Arguments arguments, uint texel) {
    return float3(arguments.environment[texel], arguments.environment[texel + 1], arguments.environment[texel + 2]);
}

//! A bilinear lookup of the environment map with the texels that receive its gradient.
struct EnvironmentLookup {
    int2 base;
    float2 fraction;
    float3 radiance;

    __init(Arguments arguments, float3 direction) {
        const float2 coordinate = getEnvironmentCoordinate(arguments, direction);
        base = int2(floor(coordinate));
        fraction = coordinate - float2(base);
        radiance = float3(0.0);
        [ForceUnroll]
        for (uint corner = 0; corner < 4; ++corner)
            radiance += getWeight(corner) * loadEnvironment(arguments, getEnvironmentTexel(arguments, base + getOffset(corner)));
    }

    int2 getOffset(uint corner) {
        return int2(int(corner & 1), int(corner >> 1));
    }

    float getWeight(uint corner) {
        const float2 weights = lerp(1.0 - fraction, fraction, float2(getOffset(corner)));
        return weights.x * weights.y;
    }

    void addGradient(Arguments arguments, float3 gradient) {
        if (all(gradient == 0.0))
            return;
        [ForceUnroll]
        for (uint corner = 0; corner < 4; ++corner) {
            const uint texel = getEnvironmentTexel(arguments, base + getOffset(corner));
            const float3 value = getWeight(corner) * gradient;
            addFinite(arguments.environmentGradient + texel, value.x);
            addFinite(arguments.environmentGradient + texel + 1, value.y);
            addFinite(arguments.environmentGradient + texel + 2, value.z);
        }
    }
}

float3 getBackground(Arguments arguments, float3 direction) {
    if (arguments.background.w == 0.0)
        return arguments.background.xyz;
    return EnvironmentLookup(arguments, direction).radiance;
}

void addBackgroundGradient(Arguments arguments, float3 direction, float3 gradient) {
    if (arguments.background.w == 0.0)
        return;
    EnvironmentLookup(arguments, direction).addGradient(arguments, gradient);
}
