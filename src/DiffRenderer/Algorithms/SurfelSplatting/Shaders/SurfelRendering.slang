#include "SurfelRendering.h"

typealias Arguments = SurfelRendering::Arguments;

static const uint projectedStride = SurfelRendering::projectedStride;
static const uint gradientStride = SurfelRendering::gradientStride;
static const float maxAlpha = 0.99;
static const float alphaThreshold = 1.0 / 255.0;
static const float transmittanceThreshold = 1e-4;
static const float minOneMinusAlpha = 1e-6;
static const float filterInverseSquare = 2.0;
static const float nearDepth = 0.2;
static const float farDepth = 100.0;
static const float coveredWeight = 0.5;
static const float hidden = 3.402823466e+38;

struct Camera {
    float3x3 rotation;
    float3 translation;
    float4 intrinsics;
};

struct SplatRows : IDifferentiable {
    float3 row0;
    float3 row1;
    float3 row3;
};

struct SplatHit : IDifferentiable {
    float alpha;
    float depth;
};

struct Splat {
    SplatRows rows;
    float opacity;
    float3 normal;
    bool visible;
};

[Differentiable]
float3x3 getAxes(float4 quaternion) {
    const float4 q = quaternion / length(quaternion);
    const float w = q.x;
    const float x = q.y;
    const float y = q.z;
    const float z = q.w;
    return float3x3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
                    2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
                    2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
}

float3 toScreen(Camera camera, float3 cameraPoint) {
    const float4 k = camera.intrinsics;
    return float3(k.x * cameraPoint.x + k.z * cameraPoint.z, k.y * cameraPoint.y + k.w * cameraPoint.z, cameraPoint.z);
}

[Differentiable]
SplatRows project(float3 mean, float4 quaternion, float2 scale, no_diff Camera camera) {
    const float3x3 axes = getAxes(quaternion);
    const float3 tangentU = toScreen(camera, mul(camera.rotation, axes[0] * scale.x));
    const float3 tangentV = toScreen(camera, mul(camera.rotation, axes[1] * scale.y));
    const float3 center = toScreen(camera, mul(camera.rotation, mean) + camera.translation);
    SplatRows rows;
    rows.row0 = float3(tangentU.x, tangentV.x, center.x);
    rows.row1 = float3(tangentU.y, tangentV.y, center.y);
    rows.row3 = float3(tangentU.z, tangentV.z, center.z);
    return rows;
}

[Differentiable]
float3 getNormal(float4 quaternion, no_diff Camera camera, no_diff float side) {
    return side * mul(camera.rotation, getAxes(quaternion)[2]);
}

float getFacing(float3 mean, float4 quaternion, Camera camera) {
    const float3 normal = mul(camera.rotation, getAxes(quaternion)[2]);
    return dot(normal, mul(camera.rotation, mean) + camera.translation) > 0.0 ? -1.0 : 1.0;
}

float getDenominator(SplatRows rows, float2 pixel) {
    const float3 hu = pixel.x * rows.row3 - rows.row0;
    const float3 hv = pixel.y * rows.row3 - rows.row1;
    return hu.x * hv.y - hu.y * hv.x;
}

[Differentiable]
SplatHit intersect(SplatRows rows, float opacity, no_diff float2 pixel) {
    const float3 hu = pixel.x * rows.row3 - rows.row0;
    const float3 hv = pixel.y * rows.row3 - rows.row1;
    const float3 p = cross(hu, hv);
    const float2 uv = p.xy / p.z;
    const float surfaceDistance = dot(uv, uv);
    const float2 offset = pixel - float2(rows.row0.z, rows.row1.z) / rows.row3.z;
    const float screenDistance = filterInverseSquare * dot(offset, offset);
    SplatHit hit;
    hit.depth = surfaceDistance <= screenDistance ? dot(rows.row3.xy, uv) + rows.row3.z : rows.row3.z;
    hit.alpha = min(maxAlpha, opacity * exp(-0.5 * min(surfaceDistance, screenDistance)));
    return hit;
}

bool isUsable(SplatRows rows, SplatHit hit, float2 pixel) {
    return getDenominator(rows, pixel) != 0.0 && hit.depth >= nearDepth && hit.alpha >= alphaThreshold;
}

float getMappedDepth(float depth) { return farDepth / (farDepth - nearDepth) * (1.0 - nearDepth / depth); }

float getMappedSlope(float depth) { return farDepth / (farDepth - nearDepth) * nearDepth / (depth * depth); }

[Differentiable]
float3 getSurfaceNormal(float left, float right, float up, float down, no_diff float2 pixel, no_diff float4 intrinsics) {
    const float2 rayLeft = (pixel - float2(1.0, 0.0) - intrinsics.zw) / intrinsics.xy;
    const float2 rayRight = (pixel + float2(1.0, 0.0) - intrinsics.zw) / intrinsics.xy;
    const float2 rayUp = (pixel - float2(0.0, 1.0) - intrinsics.zw) / intrinsics.xy;
    const float2 rayDown = (pixel + float2(0.0, 1.0) - intrinsics.zw) / intrinsics.xy;
    const float3 alongX = right * float3(rayRight, 1.0) - left * float3(rayLeft, 1.0);
    const float3 alongY = down * float3(rayDown, 1.0) - up * float3(rayUp, 1.0);
    return normalize(cross(alongY, alongX));
}

float3 load3(Ptr<float> values, uint index) { return float3(values[index * 3], values[index * 3 + 1], values[index * 3 + 2]); }

void store3(Ptr<float> values, uint index, float3 value) {
    values[index * 3] = value.x;
    values[index * 3 + 1] = value.y;
    values[index * 3 + 2] = value.z;
}

float4 loadQuaternion(Ptr<float> values, uint index) {
    return float4(values[index * 4], values[index * 4 + 1], values[index * 4 + 2], values[index * 4 + 3]);
}

float2 loadScale(Ptr<float> values, uint index) { return float2(values[index * 2], values[index * 2 + 1]); }

Camera getCamera(Arguments arguments) {
    Camera camera;
    camera.rotation = float3x3(arguments.view[0].xyz, arguments.view[1].xyz, arguments.view[2].xyz);
    camera.translation = float3(arguments.view[0].w, arguments.view[1].w, arguments.view[2].w);
    camera.intrinsics = arguments.intrinsics;
    return camera;
}

Splat loadSplat(Arguments arguments, uint surfel) {
    const Ptr<float4> projected = arguments.projected + surfel * projectedStride;
    Splat splat;
    splat.rows.row0 = projected[0].xyz;
    splat.rows.row1 = projected[1].xyz;
    splat.rows.row3 = projected[2].xyz;
    splat.opacity = projected[1].w;
    splat.visible = projected[2].w != 0.0;
    splat.normal = projected[3].xyz;
    return splat;
}

float2 getPixel(uint2 id) { return float2(id) + 0.5; }

bool isInside(Arguments arguments, int2 pixel) { return all(pixel >= 0) && all(pixel < int2(arguments.width, arguments.height)); }

uint getIndex(Arguments arguments, int2 pixel) { return uint(pixel.y) * arguments.width + uint(pixel.x); }

float getCoverage(Arguments arguments, uint pixel) { return 1.0 - arguments.transmittance[pixel]; }

float getDepth(Arguments arguments, uint pixel) { return arguments.moments[pixel].x / getCoverage(arguments, pixel); }

[shader("compute")]
[numthreads(64, 1, 1)]
void projectSurfels(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.count)
        return;
    [ForceUnroll]
    for (uint slot = 0; slot < gradientStride; ++slot)
        atomicStore(arguments.splatGradients + id.x * gradientStride + slot, 0.0);
    const Camera camera = getCamera(arguments);
    const float3 mean = load3(arguments.parameters.means, id.x);
    const float4 quaternion = loadQuaternion(arguments.parameters.quaternions, id.x);
    const SplatRows rows = project(mean, quaternion, loadScale(arguments.parameters.scales, id.x), camera);
    const float opacity = arguments.parameters.opacities[id.x];
    const bool visible = rows.row3.z >= nearDepth && opacity >= alphaThreshold;
    const Ptr<float4> projected = arguments.projected + id.x * projectedStride;
    projected[0] = float4(rows.row0, visible ? rows.row3.z : hidden);
    projected[1] = float4(rows.row1, opacity);
    projected[2] = float4(rows.row3, visible ? 1.0 : 0.0);
    projected[3] = float4(getNormal(quaternion, camera, getFacing(mean, quaternion, camera)), 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sortSurfels(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.count)
        return;
    const float depth = arguments.projected[id.x * projectedStride].w;
    uint rank = 0;
    for (uint other = 0; other < arguments.count; ++other) {
        const float otherDepth = arguments.projected[other * projectedStride].w;
        if (otherDepth < depth || (otherDepth == depth && other < id.x))
            ++rank;
    }
    arguments.order[rank] = id.x;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void composite(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (any(id.xy >= uint2(arguments.width, arguments.height)))
        return;
    const uint pixel = id.y * arguments.width + id.x;
    const float2 center = getPixel(id.xy);
    float3 color = float3(0.0);
    float transmittance = 1.0;
    uint contributors = 0;
    float4 moments = float4(0.0);
    float3 normalSum = float3(0.0);
    for (uint rank = 0; rank < arguments.count; ++rank) {
        const uint surfel = arguments.order[rank];
        const Splat splat = loadSplat(arguments, surfel);
        if (!splat.visible)
            break;
        if (getDenominator(splat.rows, center) == 0.0)
            continue;
        const SplatHit hit = intersect(splat.rows, splat.opacity, center);
        if (!isUsable(splat.rows, hit, center))
            continue;
        const float next = transmittance * (1.0 - hit.alpha);
        if (next < transmittanceThreshold)
            break;
        const float weight = hit.alpha * transmittance;
        const float mapped = getMappedDepth(hit.depth);
        moments.w += (mapped * mapped * (1.0 - transmittance) + moments.z - 2.0 * mapped * moments.y) * weight;
        moments.xyz += weight * float3(hit.depth, mapped, mapped * mapped);
        normalSum += weight * splat.normal;
        color += weight * load3(arguments.parameters.colors, surfel);
        transmittance = next;
        contributors = rank + 1;
    }
    store3(arguments.image, pixel, color + transmittance * arguments.background.xyz);
    arguments.transmittance[pixel] = transmittance;
    arguments.contributors[pixel] = contributors;
    arguments.moments[pixel] = moments;
    arguments.normalSums[pixel] = float4(normalSum, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void findSurfaceNormals(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (any(id.xy >= uint2(arguments.width, arguments.height)))
        return;
    const int2 pixel = int2(id.xy);
    const uint index = getIndex(arguments, pixel);
    const int2 neighbours[4] = {pixel - int2(1, 0), pixel + int2(1, 0), pixel - int2(0, 1), pixel + int2(0, 1)};
    float depths[4];
    bool covered = true;
    [ForceUnroll]
    for (uint side = 0; side < 4; ++side) {
        covered = covered && isInside(arguments, neighbours[side]) && getCoverage(arguments, getIndex(arguments, neighbours[side])) >= coveredWeight;
        depths[side] = covered ? getDepth(arguments, getIndex(arguments, neighbours[side])) : 0.0;
    }
    if (!covered) {
        arguments.surfaceNormals[index] = float4(0.0);
        arguments.normalLosses[index] = 0.0;
        return;
    }
    const float3 normal = getSurfaceNormal(depths[0], depths[1], depths[2], depths[3], getPixel(id.xy), arguments.intrinsics);
    arguments.surfaceNormals[index] = float4(normal, 1.0);
    arguments.normalLosses[index] = arguments.normalWeight * (getCoverage(arguments, index) - dot(arguments.normalSums[index].xyz, normal));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void findDepthGradients(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (any(id.xy >= uint2(arguments.width, arguments.height)))
        return;
    const int2 pixel = int2(id.xy);
    const int2 users[4] = {pixel + int2(1, 0), pixel - int2(1, 0), pixel + int2(0, 1), pixel - int2(0, 1)};
    float sum = 0.0;
    [ForceUnroll]
    for (uint side = 0; side < 4; ++side) {
        const int2 user = users[side];
        if (!isInside(arguments, user))
            continue;
        const uint userIndex = getIndex(arguments, user);
        if (arguments.surfaceNormals[userIndex].w == 0.0)
            continue;
        var left = diffPair(getDepth(arguments, getIndex(arguments, user - int2(1, 0))));
        var right = diffPair(getDepth(arguments, getIndex(arguments, user + int2(1, 0))));
        var up = diffPair(getDepth(arguments, getIndex(arguments, user - int2(0, 1))));
        var down = diffPair(getDepth(arguments, getIndex(arguments, user + int2(0, 1))));
        bwd_diff(getSurfaceNormal)(left, right, up, down, getPixel(uint2(user)), arguments.intrinsics,
                                   -arguments.normalWeight * arguments.normalSums[userIndex].xyz);
        const float gradients[4] = {left.d, right.d, up.d, down.d};
        sum += gradients[side];
    }
    arguments.depthGradients[getIndex(arguments, pixel)] = sum;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void compositeBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    const bool inside = all(id.xy < uint2(arguments.width, arguments.height));
    const uint pixel = inside ? id.y * arguments.width + id.x : 0;
    const float2 center = getPixel(id.xy);
    const float3 gradient = inside ? load3(arguments.imageGradient, pixel) : float3(0.0);
    const float finalTransmittance = arguments.transmittance[pixel];
    const float coverage = 1.0 - finalTransmittance;
    const float4 moments = arguments.moments[pixel];
    const float4 surfaceNormal = arguments.surfaceNormals[pixel];
    const float depthGradient = inside && coverage > 0.0 ? arguments.depthGradients[pixel] / coverage : 0.0;
    const float depth = coverage > 0.0 ? moments.x / coverage : 0.0;
    const float backgroundWeight = dot(arguments.background.xyz, gradient);
    const uint contributors = inside ? arguments.contributors[pixel] : 0;
    float transmittance = finalTransmittance;
    float behind = 0.0;
    for (uint rank = WaveActiveMax(contributors); rank > 0; --rank) {
        const uint surfel = arguments.order[rank - 1];
        const Splat splat = loadSplat(arguments, surfel);
        float values[gradientStride] = {};
        const bool counted = rank <= contributors && getDenominator(splat.rows, center) != 0.0;
        SplatHit hit = {};
        if (counted)
            hit = intersect(splat.rows, splat.opacity, center);
        if (counted && isUsable(splat.rows, hit, center)) {
            const float inverse = 1.0 / max(minOneMinusAlpha, 1.0 - hit.alpha);
            transmittance *= inverse;
            const float weight = hit.alpha * transmittance;
            const float3 color = load3(arguments.parameters.colors, surfel);
            const float mapped = getMappedDepth(hit.depth);
            const float normalTerm = surfaceNormal.w * arguments.normalWeight;
            const float weightGradient = dot(color, gradient) +
                                         arguments.distortionWeight * (mapped * mapped * coverage - 2.0 * mapped * moments.y + moments.z) +
                                         normalTerm * (1.0 - dot(splat.normal, surfaceNormal.xyz)) + depthGradient * (hit.depth - depth);
            const float mappedGradient = arguments.distortionWeight * 2.0 * weight * (mapped * coverage - moments.y);
            SplatHit.Differential hitGradient;
            hitGradient.alpha = weightGradient * transmittance - (behind + finalTransmittance * backgroundWeight) * inverse;
            hitGradient.depth = mappedGradient * getMappedSlope(hit.depth) + depthGradient * weight;
            var rows = diffPair(splat.rows);
            var opacity = diffPair(splat.opacity);
            bwd_diff(intersect)(rows, opacity, center, hitGradient);
            const float3 normalGradient = -normalTerm * weight * surfaceNormal.xyz;
            values = {rows.d.row0.x, rows.d.row0.y, rows.d.row0.z, rows.d.row1.x, rows.d.row1.y, rows.d.row1.z, rows.d.row3.x, rows.d.row3.y,
                      rows.d.row3.z, opacity.d, weight * gradient.x, weight * gradient.y, weight * gradient.z, normalGradient.x, normalGradient.y,
                      normalGradient.z};
            behind += weight * weightGradient;
        }
        [ForceUnroll]
        for (uint slot = 0; slot < gradientStride; ++slot) {
            const float sum = WaveActiveSum(values[slot]);
            if (WaveIsFirstLane() && sum != 0.0)
                atomicAdd(arguments.splatGradients + surfel * gradientStride + slot, sum);
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void projectBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.count)
        return;
    float values[gradientStride];
    [ForceUnroll]
    for (uint slot = 0; slot < gradientStride; ++slot)
        values[slot] = atomicLoad(arguments.splatGradients + id.x * gradientStride + slot);
    const Camera camera = getCamera(arguments);
    SplatRows.Differential rows;
    rows.row0 = float3(values[0], values[1], values[2]);
    rows.row1 = float3(values[3], values[4], values[5]);
    rows.row3 = float3(values[6], values[7], values[8]);
    const float3 start = load3(arguments.parameters.means, id.x);
    const float4 rotation = loadQuaternion(arguments.parameters.quaternions, id.x);
    var mean = diffPair(start);
    var quaternion = diffPair(rotation);
    var scale = diffPair(loadScale(arguments.parameters.scales, id.x));
    bwd_diff(project)(mean, quaternion, scale, camera, rows);
    var normalQuaternion = diffPair(rotation);
    bwd_diff(getNormal)(normalQuaternion, camera, getFacing(start, rotation, camera), float3(values[13], values[14], values[15]));
    const SurfelRendering::Parameters gradients = arguments.gradients;
    store3(gradients.means, id.x, mean.d);
    const float4 quaternionGradient = quaternion.d + normalQuaternion.d;
    gradients.quaternions[id.x * 4] = quaternionGradient.x;
    gradients.quaternions[id.x * 4 + 1] = quaternionGradient.y;
    gradients.quaternions[id.x * 4 + 2] = quaternionGradient.z;
    gradients.quaternions[id.x * 4 + 3] = quaternionGradient.w;
    gradients.scales[id.x * 2] = scale.d.x;
    gradients.scales[id.x * 2 + 1] = scale.d.y;
    gradients.opacities[id.x] = values[9];
    store3(gradients.colors, id.x, float3(values[10], values[11], values[12]));
}
