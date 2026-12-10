#include "SparseVoxelLayout.h"

typealias Camera = SparseVoxelLayout::Camera;
typealias Voxels = SparseVoxelLayout::Voxels;

static const uint maxLevels = 16;
static const uint shRestCount = 15;
static const float stepScale = 100.0;
static const float maxAlpha = 0.99999;
static const float minAlpha = 0.00001;
static const float stopTransmittance = 0.0001;
static const uint sampleCount = 1;
static const float shC0 = 0.28209479177387814;
static const float shC1 = 0.4886025119029199;
static const float shC2[5] = { 1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396 };
static const float shC3[7] = { -0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
                               -0.4570457994644658, 1.445305721320277, -0.5900435899266435 };

uint getPathBits(uint2 path, uint depth) {
    const uint shift = 3 * (maxLevels - depth);
    if (shift >= 32)
        return (path.y >> (shift - 32)) & 7;
    if (shift > 29)
        return ((path.x >> shift) | (path.y << (32 - shift))) & 7;
    return (path.x >> shift) & 7;
}

uint3 getCell(uint2 path, uint level) {
    uint3 cell = uint3(0);
    for (uint depth = 1; depth <= level; ++depth) {
        const uint bits = getPathBits(path, depth);
        cell = (cell << 1) | uint3(bits >> 2, (bits >> 1) & 1, bits & 1);
    }
    return cell;
}

uint3 getCornerOffset(uint corner) {
    return uint3(corner >> 2, (corner >> 1) & 1, corner & 1);
}

float getVoxelSize(Voxels voxels, uint level) {
    return voxels.scene.w * exp2(-float(level));
}

float4 getVoxelBox(Voxels voxels, uint index) {
    const uint level = voxels.levels[index];
    const float size = getVoxelSize(voxels, level);
    const float3 center = voxels.scene.xyz - 0.5 * voxels.scene.w + (float3(getCell(voxels.paths[index], level)) + 0.5) * size;
    return float4(center, size);
}

float activateDensity(float raw) {
    return raw > 1.1 ? raw : exp(0.909090909091 * raw - 0.904689820196);
}

float activateDensityDerivative(float raw) {
    return raw > 1.1 ? 1.0 : 0.909090909091 * exp(0.909090909091 * raw - 0.904689820196);
}

void getTrilinearWeights(float3 local, out float weights[8]) {
    for (uint corner = 0; corner < 8; ++corner) {
        const uint3 offset = getCornerOffset(corner);
        const float3 axis = select(offset != 0, local, 1.0 - local);
        weights[corner] = axis.x * axis.y * axis.z;
    }
}

float2 intersectBox(float4 box, float3 origin, float3 inverseDirection) {
    const float3 relative = box.xyz - origin;
    const float3 low = (relative - 0.5 * box.w) * inverseDirection;
    const float3 high = (relative + 0.5 * box.w) * inverseDirection;
    const float3 near = min(low, high);
    const float3 far = max(low, high);
    return float2(max(max(near.x, near.y), near.z), min(min(far.x, far.y), far.z));
}

float getContractedDepth(float depth) {
    return depth < 1.0 ? depth : 2.0 - 1.0 / depth;
}

void getShBasis(float3 direction, uint degree, out float basis[16]) {
    for (uint index = 0; index < 16; ++index)
        basis[index] = 0.0;
    basis[0] = shC0;
    if (degree == 0)
        return;
    const float x = direction.x;
    const float y = direction.y;
    const float z = direction.z;
    basis[1] = -shC1 * y;
    basis[2] = shC1 * z;
    basis[3] = -shC1 * x;
    if (degree == 1)
        return;
    const float xx = x * x;
    const float yy = y * y;
    const float zz = z * z;
    basis[4] = shC2[0] * x * y;
    basis[5] = shC2[1] * y * z;
    basis[6] = shC2[2] * (2.0 * zz - xx - yy);
    basis[7] = shC2[3] * x * z;
    basis[8] = shC2[4] * (xx - yy);
    if (degree == 2)
        return;
    basis[9] = shC3[0] * y * (3.0 * xx - yy);
    basis[10] = shC3[1] * x * y * z;
    basis[11] = shC3[2] * y * (4.0 * zz - xx - yy);
    basis[12] = shC3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
    basis[13] = shC3[4] * x * (4.0 * zz - xx - yy);
    basis[14] = shC3[5] * z * (xx - yy);
    basis[15] = shC3[6] * x * (xx - 3.0 * yy);
}

float3 loadColor3(Ptr<float> values, uint index) {
    return float3(values[index * 3], values[index * 3 + 1], values[index * 3 + 2]);
}

void storeColor3(Ptr<float> values, uint index, float3 value) {
    values[index * 3] = value.x;
    values[index * 3 + 1] = value.y;
    values[index * 3 + 2] = value.z;
}

float3 getViewDirection(float3 center, float3 origin) {
    return normalize(center - origin);
}

float3 evaluateColor(Voxels voxels, uint index, float3 direction) {
    float basis[16];
    getShBasis(direction, voxels.shDegree, basis);
    float3 color = basis[0] * loadColor3(voxels.sh0, index);
    const uint active = (voxels.shDegree + 1) * (voxels.shDegree + 1);
    for (uint coefficient = 1; coefficient < active; ++coefficient)
        color += basis[coefficient] * loadColor3(voxels.shRest, index * shRestCount + coefficient - 1);
    return max(color + 0.5, 0.0);
}

//! As the official SVRaster code, the backward of the colour does not mask the clamp at zero.
void evaluateColorBackward(Voxels voxels, uint index, float3 direction, float3 colorGradient, Ptr<float> sh0Gradient, Ptr<float> shRestGradient) {
    float basis[16];
    getShBasis(direction, voxels.shDegree, basis);
    storeColor3(sh0Gradient, index, basis[0] * colorGradient);
    for (uint coefficient = 1; coefficient < 16; ++coefficient)
        storeColor3(shRestGradient, index * shRestCount + coefficient - 1, basis[coefficient] * colorGradient);
}

float3 getRayDirection(Camera camera, float2 pixel) {
    const float2 film = (pixel + 0.5 - camera.intrinsics.zw) / camera.intrinsics.xy;
    const float3 world = film.x * camera.worldToCamera[0].xyz + film.y * camera.worldToCamera[1].xyz + camera.worldToCamera[2].xyz;
    return normalize(world);
}

uint getRayQuadrant(float3 direction) {
    return (direction.x < 0.0 ? 4u : 0u) | (direction.y < 0.0 ? 2u : 0u) | (direction.z < 0.0 ? 1u : 0u);
}

float3 toCamera(Camera camera, float3 world) {
    const float4 point = float4(world, 1.0);
    return float3(dot(camera.worldToCamera[0], point), dot(camera.worldToCamera[1], point), dot(camera.worldToCamera[2], point));
}

struct Footprint {
    uint2 box;
    uint quadrants;
    uint4 tiles;
    bool visible;
};

//! lrintf of the CUDA code rounds a half to the even neighbour.
uint toPixelBound(float value) {
    const float rounded = floor(value + 0.5);
    if (rounded - value == 0.5 && fmod(rounded, 2.0) != 0.0)
        return uint(rounded - 1.0);
    return uint(rounded);
}

//! The projection of the eight corners as in preprocess.cu of SVRaster: corners behind the near plane drop out, and the box is in pixels.
Footprint getFootprint(Camera camera, float4 box) {
    Footprint footprint = {};
    footprint.visible = false;
    const float3 origin = camera.origin.xyz;
    const float near = camera.origin.w;
    const float3 relative = box.xyz - origin;
    if (dot(relative, relative) < near * near)
        return footprint;
    float2 low = float2(1e9);
    float2 high = float2(-1e9);
    for (uint corner = 0; corner < 8; ++corner) {
        const float3 shift = float3(getCornerOffset(corner)) * 2.0 - 1.0;
        const float3 world = box.xyz + 0.5 * box.w * shift;
        const float3 local = toCamera(camera, world);
        if (local.z < near)
            continue;
        const float2 coordinate = local.xy / local.z;
        low = min(low, coordinate);
        high = max(high, coordinate);
        footprint.quadrants |= 1u << ((world.x < origin.x ? 4u : 0u) | (world.y < origin.y ? 2u : 0u) | (world.z < origin.z ? 1u : 0u));
    }
    const float2 offset = camera.intrinsics.zw - 0.5;
    const float2 boxLow = max(camera.intrinsics.xy * low + offset, float2(0.0));
    const float2 boxHigh = min(camera.intrinsics.xy * high + offset, float2(camera.width, camera.height));
    if (boxLow.x > boxHigh.x || boxLow.y > boxHigh.y)
        return footprint;
    footprint.box = uint2(toPixelBound(boxLow.x) << 16 | toPixelBound(boxLow.y), toPixelBound(boxHigh.x) << 16 | toPixelBound(boxHigh.y));
    footprint.tiles = getTileRect(camera, footprint.box);
    footprint.visible = true;
    return footprint;
}

uint4 getTileRect(Camera camera, uint2 box) {
    const uint2 low = uint2(box.x >> 16, box.x & 0xffff) / 16;
    const uint2 high = uint2(box.y >> 16, box.y & 0xffff) / 16;
    const uint2 last = uint2(camera.tilesX, camera.tilesY) - 1;
    return uint4(min(low, last), min(high, last));
}

bool isInBox(uint2 pixel, uint2 box) {
    return pixel.x >= (box.x >> 16) && pixel.y >= (box.x & 0xffff) && pixel.x <= (box.y >> 16) && pixel.y <= (box.y & 0xffff);
}

uint getDuplicates(Footprint footprint) {
    if (!footprint.visible)
        return 0;
    return (footprint.tiles.z - footprint.tiles.x + 1) * (footprint.tiles.w - footprint.tiles.y + 1) * countbits(footprint.quadrants);
}
