import NoorRHI;
import SceneRecords;
import Common.Math;
import Common.Frame;
import Materials.Graph;
#include "NoorRay/Shaders/Scene/VolumeBricks.h"

//! The bake samples the graph only at voxel centres, so the true largest density can lie a little above the baked one.
static const float graphMajorantMargin = 1.2;

uint volumeKind(VolumeRecord volume) { return volume.kind & ((1u << lightSetShift) - 1u); }

//! The parametric range of a world ray inside the volume box; false when it misses.
bool intersectVolume(VolumeRecord volume, float3 origin, float3 direction, float tMax, out float tNear, out float tFar) {
    const float3 o = transformPoint(volume.worldToObject, origin);
    const float3 d = transformVector(volume.worldToObject, direction);
    const float3 inverse = float3(d.x != 0.0 ? 1.0 / d.x : floatMax, d.y != 0.0 ? 1.0 / d.y : floatMax, d.z != 0.0 ? 1.0 / d.z : floatMax);
    const float3 t0 = (volume.boundsMin.xyz - o) * inverse;
    const float3 t1 = (volume.boundsMax.xyz - o) * inverse;
    const float3 lower = min(t0, t1);
    const float3 upper = max(t0, t1);
    tNear = max(max(lower.x, lower.y), max(lower.z, 0.0));
    tFar = min(min(upper.x, upper.y), min(upper.z, tMax));
    return tNear < tFar;
}

bool insideVolume(VolumeRecord volume, float3 worldPoint) {
    const float3 p = transformPoint(volume.worldToObject, worldPoint);
    return all(p >= volume.boundsMin.xyz) && all(p <= volume.boundsMax.xyz);
}

float gridValue(Ptr<uint> values, uint3 resolution, uint3 cell) {
    const uint index = (cell.z * resolution.y + cell.y) * resolution.x + cell.x;
    const uint word = values[index >> 1];
    return f16tof32((index & 1) != 0 ? word >> 16 : word & 0xffffu);
}

//! A point of a graph volume as Shaders/Entries/BakeGraph.slang shades a voxel: Generated over the bounds from 0 to 1, the normal the object +z.
ShadingContext volumeContext(VolumeRecord volume, float3 worldPoint, float3 local, float3 generated) {
    const float3 r0 = volume.worldToObject[0].xyz;
    const float3 r1 = volume.worldToObject[1].xyz;
    const float3 r2 = volume.worldToObject[2].xyz;
    //! The columns of the inverse 3x3 are the cross products of the rows over the determinant.
    const float inverseDeterminant = 1.0 / dot(r0, cross(r1, r2));
    const float3 column0 = cross(r1, r2) * inverseDeterminant;
    const float3 column1 = cross(r2, r0) * inverseDeterminant;
    const float3 column2 = cross(r0, r1) * inverseDeterminant;
    const float3 translation = float3(volume.worldToObject[0].w, volume.worldToObject[1].w, volume.worldToObject[2].w);
    const float3 origin = -(column0 * translation.x + column1 * translation.y + column2 * translation.z);
    const float3 normal = normalize(column2);
    ShadingContext context;
    context.position = float4(worldPoint, 1.0);
    context.normal = float4(normal, 0.0);
    context.geometricNormal = float4(normal, 0.0);
    context.tangent = float4(normalize(column0), 1.0);
    context.incoming = float4(normal, 1.0);
    context.uv01 = float4(generated.xy, generated.xy);
    context.uv23 = float4(generated.xy, generated.xy);
    context.uv45 = float4(generated.xy, generated.xy);
    context.uv67 = float4(generated.xy, generated.xy);
    context.color = float4(1.0, 1.0, 1.0, 1.0);
    context.uvGradients = float4(0.0, 0.0, 0.0, 0.0);
    context.dPdx = float4(0.0, 0.0, 0.0, 0.0);
    context.dPdy = float4(0.0, 0.0, 0.0, 0.0);
    context.objectPosition = float4(local, 0.0);
    context.generated = float4(generated, 0.0);
    context.objectLocation = float4(origin, 0.0);
    context.objectDx = float4(0.0, 0.0, 0.0, 0.0);
    context.objectDy = float4(0.0, 0.0, 0.0, 0.0);
    context.generatedScale = float4(1.0, 1.0, 1.0, 0.0);
    context.worldToObject0 = volume.worldToObject[0];
    context.worldToObject1 = volume.worldToObject[1];
    context.worldToObject2 = volume.worldToObject[2];
    context.objectToWorld0 = float4(column0.x, column1.x, column2.x, origin.x);
    context.objectToWorld1 = float4(column0.y, column1.y, column2.y, origin.y);
    context.objectToWorld2 = float4(column0.z, column1.z, column2.z, origin.z);
    setCameraRay(context);
    return context;
}

//! A grid of half pairs, trilinear over its cell centres.
float gridDensity(Ptr<uint> values, uint3 size, float3 uvw) {
    const uint3 resolution = max(size, uint3(1, 1, 1));
    const float3 position = uvw * float3(resolution) - 0.5;
    const float3 base = floor(position);
    const float3 f = position - base;
    const int3 cell = int3(base);
    const int3 last = int3(resolution) - 1;
    const uint3 c0 = uint3(clamp(cell, int3(0, 0, 0), last));
    const uint3 c1 = uint3(clamp(cell + 1, int3(0, 0, 0), last));
    const float d000 = gridValue(values, resolution, uint3(c0.x, c0.y, c0.z));
    const float d100 = gridValue(values, resolution, uint3(c1.x, c0.y, c0.z));
    const float d010 = gridValue(values, resolution, uint3(c0.x, c1.y, c0.z));
    const float d110 = gridValue(values, resolution, uint3(c1.x, c1.y, c0.z));
    const float d001 = gridValue(values, resolution, uint3(c0.x, c0.y, c1.z));
    const float d101 = gridValue(values, resolution, uint3(c1.x, c0.y, c1.z));
    const float d011 = gridValue(values, resolution, uint3(c0.x, c1.y, c1.z));
    const float d111 = gridValue(values, resolution, uint3(c1.x, c1.y, c1.z));
    const float d00 = lerp(d000, d100, f.x);
    const float d10 = lerp(d010, d110, f.x);
    const float d01 = lerp(d001, d101, f.x);
    const float d11 = lerp(d011, d111, f.x);
    return max(lerp(lerp(d00, d10, f.y), lerp(d01, d11, f.y), f.z), 0.0);
}

//! A 3D image of a volume over its bounds from 0 to 1, trilinear over its texel centres as gridDensity, with the sampler of the volume.
float4 volumeTexture(VolumeRecord volume, uint image, float3 uvw) {
    SamplerHandle sampler;
    sampler.value = volume.brickTextures.z;
    Texture3DHandle texture;
    texture.value = image;
    return texture.SampleLevel(sampler, uvw, 0.0);
}

//! The share of the bounds that the volume fills at a point, from its mask; 1 without one.
float volumeFilled(VolumeRecord volume, float3 uvw) {
    if (volume.maskResolution.x == 0)
        return 1.0;
    if (volume.volumeTextures.y != 0u)
        return max(volumeTexture(volume, volume.volumeTextures.y, uvw).x, 0.0);
    return gridDensity(volume.mask, volume.maskResolution.xyz, uvw);
}

//! The record of a cell of a brick volume, from the cell of the corner of node 0; an empty cell outside the nodes.
uint2 brickRecord(VolumeRecord volume, int3 cell, out bool inNode) {
    inNode = false;
    const int3 local = cell - volume.brickOrigin.xyz;
    if (any(local < int3(0, 0, 0)))
        return uint2(brickNone, 0u);
    const uint3 node = uint3(local) >> brickNodeShift;
    if (any(node >= volume.brickNodes.xyz))
        return uint2(brickNone, 0u);
    const uint slot = volume.density[(node.z * volume.brickNodes.y + node.y) * volume.brickNodes.x + node.x];
    if (slot == invalidIndex)
        return uint2(brickNone, 0u);
    inNode = true;
    const uint3 inside = uint3(local) & (brickNodeCells - 1u);
    return volume.cells[slot * brickNodeCells * brickNodeCells * brickNodeCells + (inside.z * brickNodeCells + inside.y) * brickNodeCells + inside.x];
}

//! The texel of a brick in the atlas at a position in its cell, from 0 to volumeBrickSize per axis.
float3 brickTexel(VolumeRecord volume, uint brick, float3 local) {
    const uint3 atlas = volume.brickAtlas.xyz;
    const uint3 corner = uint3(brick % atlas.x, (brick / atlas.x) % atlas.y, brick / (atlas.x * atlas.y)) * volumeBrickSamples;
    return float3(corner) + local;
}

float brickWordDensity(VolumeRecord volume, uint3 texel) {
    const uint texelBytes = uint(volume.brickOrigin.w);
    const uint rows = volume.brickAtlas.y * volumeBrickSamples;
    const uint byte = texel.x * texelBytes;
    const uint word = volume.bricks[(texel.z * rows + texel.y) * volume.brickNodes.w + (byte >> 2)];
    return texelBytes == 1u ? float((word >> ((byte & 3u) * 8u)) & 0xffu) / 255.0 : float((word >> ((byte & 3u) * 8u)) & 0xffffu) / 65535.0;
}

float3 unpackB10g11r11(uint word) {
    return f16tof32(uint3((word & 0x7ffu) << 4, ((word >> 11) & 0x7ffu) << 4, ((word >> 22) & 0x3ffu) << 5));
}

float3 brickWordColor(Ptr<uint> words, VolumeRecord volume, uint3 texel) {
    const uint rows = volume.brickAtlas.y * volumeBrickSamples;
    return unpackB10g11r11(words[(texel.z * rows + texel.y) * volume.brickAtlas.w + texel.x]);
}

//! The trilinear filter of the atlas words, for a device without 3D images.
float brickWordsDensity(VolumeRecord volume, float3 texel) {
    const uint3 base = min(uint3(texel), uint3(volume.brickAtlas.xyz * volumeBrickSamples) - 2u);
    const float3 f = saturate(texel - float3(base));
    float sum = 0.0;
    for (uint corner = 0; corner < 8u; ++corner) {
        const uint3 offset = uint3(corner & 1u, (corner >> 1) & 1u, corner >> 2);
        const float3 weight = lerp(1.0 - f, f, float3(offset));
        sum += weight.x * weight.y * weight.z * brickWordDensity(volume, base + offset);
    }
    return sum;
}

float3 brickWordsColor(Ptr<uint> words, VolumeRecord volume, float3 texel) {
    const uint3 base = min(uint3(texel), uint3(volume.brickAtlas.xyz * volumeBrickSamples) - 2u);
    const float3 f = saturate(texel - float3(base));
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint corner = 0; corner < 8u; ++corner) {
        const uint3 offset = uint3(corner & 1u, (corner >> 1) & 1u, corner >> 2);
        const float3 weight = lerp(1.0 - f, f, float3(offset));
        sum += weight.x * weight.y * weight.z * brickWordColor(words, volume, base + offset);
    }
    return sum;
}

//! The density, the emission per metre and the colour at an index space point of a brick volume: one record, then one filtered fetch of each
//! atlas.
float brickSample(VolumeRecord volume, float3 p, out float3 emission, out float3 albedo) {
    emission = float3(0.0, 0.0, 0.0);
    albedo = float3(1.0, 1.0, 1.0);
    const int3 cell = int3(floor(p / float(volumeBrickSize)));
    bool inNode;
    const uint2 record = brickRecord(volume, cell, inNode);
    const float low = f16tof32(record.y & 0xffffu);
    if (record.x == brickNone)
        return low;
    const float high = f16tof32(record.y >> 16);
    const uint brick = (record.x & ~brickEmits) - 1u;
    const float3 local = clamp(p - float3(cell * int(volumeBrickSize)), 0.0, float(volumeBrickSize));
    const float3 texel = brickTexel(volume, brick, local);
    const uint flags = volume.brickTextures.w;
    const bool emits = (record.x & brickEmits) != 0u;
    const bool colored = (volume.volumeFlags & volumeFlagAlbedo) != 0u;
    float share;
    if ((flags & brickFlagImages) != 0u) {
        SamplerHandle sampler;
        sampler.value = volume.brickTextures.z;
        const float3 size = float3(volume.brickAtlas.xyz * volumeBrickSamples);
        const float3 uvw = (texel + 0.5) / size;
        Texture3DHandle densities;
        densities.value = volume.brickTextures.x;
        share = densities.SampleLevel(sampler, uvw, 0.0).x;
        if (emits && (flags & brickFlagEmissionAtlas) != 0u) {
            Texture3DHandle emissions;
            emissions.value = volume.brickTextures.y;
            emission = emissions.SampleLevel(sampler, uvw, 0.0).xyz;
        }
        if (colored) {
            Texture3DHandle colors;
            colors.value = volume.volumeTextures.x;
            albedo = colors.SampleLevel(sampler, uvw, 0.0).xyz;
        }
    } else {
        share = brickWordsDensity(volume, texel);
        if (emits && (flags & brickFlagEmissionAtlas) != 0u)
            emission = brickWordsColor(volume.emissionGrid, volume, texel);
        if (colored)
            albedo = brickWordsColor(volume.albedoWords, volume, texel);
    }
    if (emits && (flags & brickFlagEmissionAtlas) == 0u)
        emission = volume.brickEmission.xyz;
    return low + share * (high - low);
}

//! The cell of a graph volume at a position over its bounds from 0 to 1, and the position in its cells.
uint3 sparseCell(VolumeRecord volume, float3 uvw, out float3 position) {
    const uint3 cells = max(volume.resolution.xyz, uint3(1, 1, 1));
    position = uvw * float3(cells * volumeBrickSize);
    return min(uint3(position) / volumeBrickSize, cells - 1);
}

//! One cell read, and for a cell with a brick one trilinear lookup of the 8-bit atlas, which never leaves the brick.
float sparseDensity(VolumeRecord volume, float3 uvw) {
    float3 position;
    const uint3 cell = sparseCell(volume, uvw, position);
    const uint3 cells = max(volume.resolution.xyz, uint3(1, 1, 1));
    const uint2 record = volume.cells[(cell.z * cells.y + cell.y) * cells.x + cell.x];
    const float low = f16tof32(record.x & 0xffffu);
    if (record.y == invalidIndex)
        return low;
    const float3 local = clamp(position - float3(cell * volumeBrickSize), 0.0, float(volumeBrickSize));
    const float3 texel = brickTexel(volume, record.y, local);
    float share;
    if ((volume.brickTextures.w & brickFlagImages) != 0u) {
        SamplerHandle sampler;
        sampler.value = volume.brickTextures.z;
        Texture3DHandle densities;
        densities.value = volume.brickTextures.x;
        share = densities.SampleLevel(sampler, (texel + 0.5) / float3(volume.brickAtlas.xyz * volumeBrickSamples), 0.0).x;
    } else
        share = brickWordsDensity(volume, texel);
    return low + share * (f16tof32(record.x >> 16) - low);
}

//! The exit of a ray from an index space box, which holds the ray at t.
float boxExit(float3 o, float3 d, float3 low, float3 high) {
    const float3 bound = select(d > 0.0, high, low);
    const float3 t = select(d != 0.0, (bound - o) / d, float3(floatMax, floatMax, floatMax));
    return min(t.x, min(t.y, t.z));
}

float3 volumePosition(VolumeRecord volume, float3 local) {
    const float3 extent = volume.boundsMax.xyz - volume.boundsMin.xyz;
    return saturate((local - volume.boundsMin.xyz) / max(extent, float3(1e-20, 1e-20, 1e-20)));
}

//! The density of a grid inside the bounds: a grid trilinear over cell centres, a sparse grid in its bricks, a graph volume its graph at the point.
float filledDensity(VolumeRecord volume, uint kind, float3 worldPoint, float3 local, float3 uvw) {
    if (kind == volumeKindGrid)
        return volume.volumeTextures.z != 0u ? max(volumeTexture(volume, volume.volumeTextures.z, uvw).x, 0.0)
                                             : gridDensity(volume.density, volume.resolution.xyz, uvw);
    if (kind == volumeKindSparse)
        return sparseDensity(volume, uvw);
    const MaterialGraphOutput output =
        evaluateMaterialGraph(volumeContext(volume, worldPoint, local, uvw), graphMaterial(volume.graphParameters, volume.graphTextures));
    return max(output.emission.x, 0.0);
}

//! Density at a world point times the density scale and the share that the volume fills.
float volumeDensity(VolumeRecord volume, float3 worldPoint) {
    const float scale = volume.boundsMin.w;
    const float3 p = transformPoint(volume.worldToObject, worldPoint);
    if (any(p < volume.boundsMin.xyz) || any(p > volume.boundsMax.xyz))
        return 0.0;
    const uint kind = volumeKind(volume);
    if (kind == volumeKindHomogeneous)
        return scale;
    if (kind == volumeKindBricks) {
        float3 emission;
        float3 albedo;
        return brickSample(volume, p, emission, albedo) * scale;
    }
    const float3 uvw = volumePosition(volume, p);
    const float filled = volumeFilled(volume, uvw);
    if (filled <= 0.0)
        return 0.0;
    return filled * filledDensity(volume, kind, worldPoint, p, uvw) * scale;
}

float3 gridEmission(VolumeRecord volume, float3 uvw) {
    if (volume.volumeTextures.w != 0u)
        return volumeTexture(volume, volume.volumeTextures.w, uvw).xyz;
    const uint3 resolution = max(volume.resolution.xyz, uint3(1, 1, 1));
    const float3 position = uvw * float3(resolution) - 0.5;
    const float3 base = floor(position);
    const float3 f = position - base;
    const int3 last = int3(resolution) - 1;
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint corner = 0; corner < 8; ++corner) {
        const int3 offset = int3(corner & 1u, (corner >> 1) & 1u, corner >> 2);
        const uint3 cell = uint3(clamp(int3(base) + offset, int3(0, 0, 0), last));
        const float3 weight = lerp(1.0 - f, f, float3(offset));
        sum += weight.x * weight.y * weight.z * unpackRgb9e5(volume.emissionGrid[(cell.z * resolution.y + cell.y) * resolution.x + cell.x]);
    }
    return sum;
}

//! The emission per metre at a world point that does not depend on the density.
float3 volumeEmissionRate(VolumeRecord volume, float3 worldPoint) {
    const float3 rate = float3(volume.absorption.w, volume.scattering.w, volume.emission.w);
    const float3 p = transformPoint(volume.worldToObject, worldPoint);
    if (volume.maskResolution.w == 0 || any(p < volume.boundsMin.xyz) || any(p > volume.boundsMax.xyz))
        return float3(0.0, 0.0, 0.0);
    if (volumeKind(volume) == volumeKindBricks) {
        float3 emission;
        float3 albedo;
        brickSample(volume, p, emission, albedo);
        return emission;
    }
    const float3 uvw = volumePosition(volume, p);
    const float filled = volumeFilled(volume, uvw);
    return filled * (rate + (volume.flags.x != 0 ? gridEmission(volume, uvw) : float3(0.0, 0.0, 0.0)));
}

//! An upper bound of the extinction (any wavelength) inside the volume: spectra from the RGB basis never exceed the largest RGB component.
float volumeMajorant(VolumeRecord volume) {
    const uint kind = volumeKind(volume);
    const float baked = kind == volumeKindHomogeneous ? 1.0 : asfloat(atomicLoad(volume.maximum));
    const float density = kind == volumeKindGraph ? baked * graphMajorantMargin : baked;
    return max(volume.extinctionBound * density * volume.boundsMin.w, asfloat(volume.maskResolution.w));
}

//! The density times the density scale, the emission per metre and the colour at a world point, with one lookup for a brick volume.
float volumeSample(VolumeRecord volume, float3 worldPoint, out float3 emission, out float3 albedo) {
    emission = float3(0.0, 0.0, 0.0);
    albedo = float3(1.0, 1.0, 1.0);
    if (volumeKind(volume) != volumeKindBricks) {
        if (volume.maskResolution.w != 0)
            emission = volumeEmissionRate(volume, worldPoint);
        return volumeDensity(volume, worldPoint);
    }
    const float3 p = transformPoint(volume.worldToObject, worldPoint);
    if (any(p < volume.boundsMin.xyz) || any(p > volume.boundsMax.xyz))
        return 0.0;
    return brickSample(volume, p, emission, albedo) * volume.boundsMin.w;
}

//! The RGB absorption and scattering per metre of a volume at a density and colour: with a colour atlas, scattering at colour 1 times the colour and
//! absorption at colour 0 times one minus it, as Cycles.
void volumeCoefficients(VolumeRecord volume, float density, float3 albedo, out float3 absorption, out float3 scattering) {
    absorption = density * max(volume.absorption.xyz, 0.0);
    scattering = density * max(volume.scattering.xyz, 0.0);
    if ((volume.volumeFlags & volumeFlagAlbedo) != 0u) {
        absorption *= max(1.0 - albedo, 0.0);
        scattering *= max(albedo, 0.0);
    }
}

//! The majorant of the block of cells of a graph volume at t, to the exit of the block.
float sparseSegment(VolumeRecord volume, uint kind, float3 origin, float3 direction, float t, float tFar, out float exit) {
    const float3 o = transformPoint(volume.worldToObject, origin);
    const float3 d = transformVector(volume.worldToObject, direction);
    const float3 extent = max(volume.boundsMax.xyz - volume.boundsMin.xyz, float3(1e-20, 1e-20, 1e-20));
    const uint3 cells = max(volume.resolution.xyz, uint3(1, 1, 1));
    const float3 cellSize = extent / float3(cells);
    //! A nudge along the ray of a thousandth of a cell, so a point on a face goes to the cell that the ray enters.
    const float3 p = o + d * t + select(d > 0.0, 1e-3, select(d < 0.0, -1e-3, 0.0)) * cellSize;
    const uint3 cell = uint3(clamp(floor((p - volume.boundsMin.xyz) / cellSize), 0.0, float3(cells - 1)));
    const uint3 blocks = (cells + volumeMajorantBlock - 1u) / volumeMajorantBlock;
    const uint3 block = cell / volumeMajorantBlock;
    const float3 low = volume.boundsMin.xyz + float3(block * volumeMajorantBlock) * cellSize;
    const float3 high = min(low + float(volumeMajorantBlock) * cellSize, volume.boundsMax.xyz);
    exit = min(max(boxExit(o, d, low, high), t + 1e-6 * max(abs(t), 1.0)), tFar);
    const uint count = cells.x * cells.y * cells.z;
    const uint2 record = volume.cells[count + (block.z * blocks.y + block.y) * blocks.x + block.x];
    const float largest = asfloat(record.x) * (kind == volumeKindGraph ? graphMajorantMargin : 1.0);
    return max(largest * volume.extinctionBound * volume.boundsMin.w, asfloat(volume.maskResolution.w));
}

//! The majorant of a volume from t on and the t where it may change: 0 before the volume and after it, for a brick volume that of the cell at t or
//! 0 across an empty node, else the majorant of the whole volume.
float volumeSegment(VolumeRecord volume, float3 origin, float3 direction, float t, float tMax, out float exit) {
    float tNear;
    float tFar;
    exit = floatMax;
    if (!intersectVolume(volume, origin, direction, tMax, tNear, tFar) || t >= tFar)
        return 0.0;
    if (t < tNear) {
        exit = tNear;
        return 0.0;
    }
    exit = tFar;
    const uint kind = volumeKind(volume);
    if (kind == volumeKindSparse || kind == volumeKindGraph)
        return sparseSegment(volume, kind, origin, direction, t, tFar, exit);
    if (kind != volumeKindBricks)
        return volumeMajorant(volume);
    const float3 o = transformPoint(volume.worldToObject, origin);
    const float3 d = transformVector(volume.worldToObject, direction);
    //! A nudge along the ray, so a point on a face goes to the cell that the ray enters.
    const float3 p = o + d * t + select(d > 0.0, 1e-3, select(d < 0.0, -1e-3, 0.0));
    const int3 cell = int3(floor(p / float(volumeBrickSize)));
    bool inNode;
    const uint2 record = brickRecord(volume, cell, inNode);
    float3 low;
    float3 high;
    if (inNode) {
        low = float3(cell * int(volumeBrickSize));
        high = low + float(volumeBrickSize);
    } else {
        const int nodeVoxels = int(volumeBrickSize * brickNodeCells);
        const int3 node = int3(floor(float3(cell - volume.brickOrigin.xyz) / float(brickNodeCells)));
        low = float3((volume.brickOrigin.xyz + node * int(brickNodeCells)) * int(volumeBrickSize));
        high = low + float(nodeVoxels);
    }
    exit = min(max(boxExit(o, d, low, high), t + 1e-6 * max(abs(t), 1.0)), tFar);
    const float extinction = volume.extinctionBound * volume.boundsMin.w;
    const float majorant = f16tof32(record.y >> 16) * extinction;
    return (record.x & brickEmits) != 0u && record.x != brickNone ? max(majorant, asfloat(volume.maskResolution.w)) : majorant;
}

//! cosTheta is between the propagation direction and the scattered direction; g > 0 scatters forward.
float henyeyGreenstein(float cosTheta, float g) {
    const float denominator = 1.0 + g * g - 2.0 * g * cosTheta;
    return invFourPi * (1.0 - g * g) / (denominator * safeSqrt(denominator));
}

//! The Draine phase function of Cycles; alpha 0 is Henyey-Greenstein.
float draine(float cosTheta, float g, float alpha) {
    const float denominator = 1.0 + g * g - 2.0 * g * cosTheta;
    const float shape = (1.0 + alpha * cosTheta * cosTheta) / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0);
    return invFourPi * (1.0 - g * g) * shape / (denominator * safeSqrt(denominator));
}

//! Samples the incident-to-outgoing direction about the propagation direction wo (the ray direction); pdf equals the phase value.
float3 sampleHenyeyGreenstein(float3 direction, float g, float2 u, out float pdf) {
    float cosTheta;
    if (abs(g) < 1e-3)
        cosTheta = 1.0 - 2.0 * u.x;
    else {
        const float s = (1.0 - g * g) / (1.0 + g - 2.0 * g * u.x);
        cosTheta = (1.0 + g * g - s * s) / (2.0 * g);
    }
    cosTheta = clamp(cosTheta, -1.0, 1.0);
    const float sinTheta = safeSqrt(1.0 - cosTheta * cosTheta);
    const float phi = twoPi * u.y;
    const float3 local = float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
    pdf = henyeyGreenstein(cosTheta, g);
    return makeFrame(direction).toWorld(local);
}

//! The phase function between the ray direction and a new direction.
float phaseValue(VolumeRecord volume, float3 direction, float3 next) { return draine(dot(direction, next), volume.boundsMax.w, volume.draineAlpha); }
