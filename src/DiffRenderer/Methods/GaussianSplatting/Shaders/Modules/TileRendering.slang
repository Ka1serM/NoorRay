#include "TileSplatting.h"
import GaussianProjection;

typealias Arguments = TileSplatting::Arguments;
typealias Parameters = TileSplatting::Parameters;
typealias Frame = TileSplatting::Frame;
typealias Refinement = TileSplatting::Refinement;

static const uint tileSize = 8;
static const uint groupSize = tileSize * tileSize;
static const uint colorGradients = 9;
static const uint maxGradients = 12;
static const uint bucketSize = 32;
static const uint warpCount = groupSize / bucketSize;
static const uint poseSums = 12;
static const uint restStride = (shCount - 1) * 3;
static const float nearPlane = 0.2;
static const float maxAlpha = 0.99;
static const float alphaThreshold = 1.0 / 255.0;
static const float transmittanceThreshold = 0.0001;
static const float minDeterminant = 1e-6;
static const float minQuaternionNorm = 1e-8;
static const float minRemaining = 1e-6;
static const float frustumSlack = 1.3;
static const float guardBand = 0.15;
static const float minNormalAlpha = 0.001;
static const float minPriorLength = 0.5;
static const float minNormalLength = 0.1;
static const float exposureDecay = 0.002;

groupshared uint sharedIds[groupSize];
groupshared float2 sharedMeans[groupSize];
groupshared float4 sharedConics[groupSize];
groupshared float3 sharedColors[groupSize];
groupshared float3 sharedNormals[groupSize];
groupshared uint doneCount;
groupshared uint tileContributors;

uint getGradientCount() {
    return refined ? maxGradients : colorGradients;
}

ProjectionView getView(Arguments arguments) {
    const TileSplatting::View source = arguments.view;
    const float2 size = float2(source.width, source.height);
    ProjectionView view;
    view.intrinsics = source.intrinsics;
    view.high = frustumSlack * 0.5 * size / source.intrinsics.xy;
    view.low = -view.high;
    if (!faster)
        return view;
    view.low = (-guardBand * size - source.intrinsics.zw) / source.intrinsics.xy;
    view.high = ((1.0 + guardBand) * size - source.intrinsics.zw) / source.intrinsics.xy;
    return view;
}

CameraPose makePose(float4 rows[3]) {
    CameraPose pose;
    pose.rotation = float3x3(rows[0].xyz, rows[1].xyz, rows[2].xyz);
    pose.translation = float3(rows[0].w, rows[1].w, rows[2].w);
    return pose;
}

CameraPose getPose(Arguments arguments) {
    if (refined)
        return makePose(arguments.frame[0].worldToCamera);
    return makePose(arguments.view.worldToCamera);
}

float3 getBackground(Arguments arguments) {
    return refined ? arguments.frame[0].background.xyz : arguments.view.background.xyz;
}

float3 load3(Ptr<float> values, uint index) {
    return float3(values[index * 3], values[index * 3 + 1], values[index * 3 + 2]);
}

void store3(Ptr<float> values, uint index, float3 value) {
    values[index * 3] = value.x;
    values[index * 3 + 1] = value.y;
    values[index * 3 + 2] = value.z;
}

GaussianInput loadGaussian(Parameters parameters, uint index) {
    GaussianInput gaussian;
    gaussian.mean = load3(parameters.means, index);
    gaussian.logScale = load3(parameters.scales, index);
    gaussian.rotation = float4(parameters.rotations[index * 4], parameters.rotations[index * 4 + 1], parameters.rotations[index * 4 + 2],
                               parameters.rotations[index * 4 + 3]);
    gaussian.logitOpacity = parameters.opacities[index];
    gaussian.sh[0] = load3(parameters.featuresDc, index);
    [ForceUnroll]
    for (uint coefficient = 1; coefficient < shCount; ++coefficient)
        gaussian.sh[coefficient] = load3(parameters.featuresRest, index * (shCount - 1) + coefficient - 1);
    return gaussian;
}

void storeGaussian(Parameters parameters, uint index, GaussianInput gaussian) {
    store3(parameters.means, index, gaussian.mean);
    store3(parameters.scales, index, gaussian.logScale);
    [ForceUnroll]
    for (uint component = 0; component < 4; ++component)
        parameters.rotations[index * 4 + component] = gaussian.rotation[component];
    parameters.opacities[index] = gaussian.logitOpacity;
    store3(parameters.featuresDc, index, gaussian.sh[0]);
    [ForceUnroll]
    for (uint coefficient = 1; coefficient < shCount; ++coefficient)
        store3(parameters.featuresRest, index * (shCount - 1) + coefficient - 1, gaussian.sh[coefficient]);
}

//! Faster-GS bounds the pixels of the rectangle around the mean with the pixel centres at one half and rounds them out to tiles.
uint4 getRect(float2 mean, float2 extent, uint2 tiles) {
    if (faster) {
        const float2 centre = mean + 0.5;
        const uint2 limit = tiles * tileSize;
        const uint2 low = min(limit, uint2(max(int2(floor(centre - extent)), int2(0))));
        const uint2 high = min(limit, uint2(max(int2(ceil(centre + extent)), int2(0))));
        return uint4(low / tileSize, (high + tileSize - 1) / tileSize);
    }
    const int2 low = int2((mean - extent) / float(tileSize));
    const int2 high = int2((mean + extent + float(tileSize - 1)) / float(tileSize));
    return uint4(min(tiles, uint2(max(low, int2(0)))), min(tiles, uint2(max(high, int2(0)))));
}

//! The largest power -0.5 d^T conic d at which the opacity still reaches the alpha threshold.
float getPowerLimit(float opacity) {
    return log(opacity / alphaThreshold);
}

//! The test of StopThePop (Radl et al. 2024): the point of the tile with the largest Gaussian value lies inside the opacity-aware cutoff.
bool touchesTile(float2 mean, float4 conic, uint2 tile, float powerLimit) {
    const float2 low = float2(tile * tileSize);
    const float2 high = float2((tile + 1) * tileSize - 1);
    const float2 lowDifference = low - mean;
    const float2 before = select(lowDifference >= 0.0, float2(1.0), float2(0.0));
    const float2 outside = before + select(mean > high, float2(1.0), float2(0.0));
    if (outside.x + outside.y == 0.0)
        return true;
    const float2 corner = lerp(high, low, before);
    const float2 difference = mean - corner;
    const float2 side = select(lowDifference >= 0.0, float2(tileSize - 1), -float2(tileSize - 1));
    const float2 along = float2(outside.y * saturate((side.x * conic.x * difference.x + side.x * conic.y * difference.y) / (side.x * conic.x * side.x)),
                                outside.x * saturate((side.y * conic.y * difference.x + side.y * conic.z * difference.y) / (side.y * conic.z * side.y)));
    return -getPower(mean - (corner + along * side), conic) <= powerLimit;
}

bool touchesRectTile(float2 mean, float4 conic, uint2 tile) {
    return !faster || touchesTile(mean, conic, tile, getPowerLimit(conic.w));
}

uint countTouchedTiles(float2 mean, float4 conic, uint4 rect) {
    if (!faster)
        return (rect.z - rect.x) * (rect.w - rect.y);
    uint touched = 0;
    for (uint y = rect.y; y < rect.w; ++y)
        for (uint x = rect.x; x < rect.z; ++x)
            if (touchesRectTile(mean, conic, uint2(x, y)))
                ++touched;
    return touched;
}

//! Faster-GS skips the transparent and the degenerate Gaussians before it projects them.
bool isRenderable(GaussianInput gaussian) {
    if (!faster)
        return true;
    return 1.0 / (1.0 + exp(-gaussian.logitOpacity)) >= alphaThreshold && dot(gaussian.rotation, gaussian.rotation) >= minQuaternionNorm;
}

//! The half extent of the rectangle: three standard deviations of the larger axis, or in Faster-GS the opacity-aware cutoff of each axis.
float2 getExtent(float3 covariance, float opacity) {
    if (faster)
        return max(sqrt(covariance.xz * 2.0 * getPowerLimit(opacity)) - 0.5, float2(0.0));
    const float determinant = getDeterminant(covariance);
    const float middle = 0.5 * (covariance.x + covariance.z);
    const float spread = sqrt(max(0.1, middle * middle - determinant));
    return float2(ceil(3.0 * sqrt(max(middle + spread, middle - spread))));
}

float getRemaining(float alpha) {
    return faster ? max(1.0 - alpha, minRemaining) : 1.0 - alpha;
}

float getAlpha(float opacity, float gaussianValue) {
    return faster ? opacity * gaussianValue : min(maxAlpha, opacity * gaussianValue);
}

uint2 getTiles(Arguments arguments) {
    return uint2(arguments.view.tilesX, arguments.view.tilesY);
}

[Differentiable]
Splat getFixedPoseSplat(GaussianInput gaussian, no_diff CameraPose pose, no_diff ProjectionView view, no_diff uint degree) {
    return getSplat(gaussian, pose, view, degree);
}

void preprocessGaussians(uint3 id) {
    const Arguments arguments = rootArguments<Arguments>();
    const ProjectionView view = getView(arguments);
    const CameraPose pose = getPose(arguments);
    const uint gradientCount = getGradientCount();
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        [ForceUnroll]
        for (uint slot = 0; slot < maxGradients; ++slot)
            if (slot < gradientCount)
                atomicStore(arguments.splatGradients + index * gradientCount + slot, 0.0);
        arguments.tilesTouched[index] = 0;
        arguments.projected[index] = float4(0.0);
        arguments.depthKeys[index] = 0xFFFFFFFFu;
        arguments.depthOrder[index] = index;
        const GaussianInput gaussian = loadGaussian(arguments.parameters, index);
        const float depth = dot(pose.rotation[2], gaussian.mean) + pose.translation.z;
        if (depth <= nearPlane || !isRenderable(gaussian))
            continue;
        const float3 covariance = getCovariance2d(gaussian.mean, gaussian.logScale, gaussian.rotation, pose, view);
        const float determinant = getDeterminant(covariance);
        if (faster ? determinant < minDeterminant : determinant == 0.0)
            continue;
        const float opacity = getOpacityScale(covariance) / (1.0 + exp(-gaussian.logitOpacity));
        if (faster && opacity < alphaThreshold)
            continue;
        const float2 extent = getExtent(covariance, opacity);
        const float2 mean = getMean2d(gaussian.mean, pose, view);
        const uint4 rect = getRect(mean, extent, getTiles(arguments));
        const float4 conic = float4(covariance.z, -covariance.y, covariance.x, determinant * opacity) / determinant;
        const uint area = countTouchedTiles(mean, conic, rect);
        if (area == 0)
            continue;
        const Splat splat = getSplat(gaussian, pose, view, arguments.shDegree);
        arguments.projected[index] = float4(mean, extent);
        arguments.conics[index] = float4(splat.conic, splat.opacity);
        store3(arguments.colors, index, splat.color);
        if (refined)
            store3(arguments.normals, index, splat.normal);
        arguments.tilesTouched[index] = area;
        arguments.depthKeys[index] = asuint(depth);
    }
}

void gatherSortedTiles(uint3 id) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint rank = id.x; rank < arguments.count; rank += arguments.threads)
        arguments.offsets[rank] = arguments.tilesTouched[arguments.depthOrder[rank]];
}

void countTileInstances() {
    const Arguments arguments = rootArguments<Arguments>();
    const uint last = arguments.count - 1;
    const uint total = arguments.offsets[last] + arguments.tilesTouched[arguments.depthOrder[last]];
    arguments.instanceTotal[0] = total;
    arguments.instanceCount[0] = min(total, arguments.instanceCapacity);
}

void duplicateTileKeys(uint3 id) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint rank = id.x; rank < arguments.count; rank += arguments.threads) {
        const uint index = arguments.depthOrder[rank];
        if (arguments.tilesTouched[index] == 0)
            continue;
        const float4 projected = arguments.projected[index];
        const float4 conic = arguments.conics[index];
        const uint4 rect = getRect(projected.xy, projected.zw, getTiles(arguments));
        uint offset = arguments.offsets[rank];
        for (uint y = rect.y; y < rect.w; ++y)
            for (uint x = rect.x; x < rect.z && offset < arguments.instanceCapacity; ++x) {
                if (!touchesRectTile(projected.xy, conic, uint2(x, y)))
                    continue;
                arguments.keys[offset] = y * arguments.view.tilesX + x;
                arguments.values[offset] = index;
                ++offset;
            }
    }
}

void clearTileRanges(uint3 id) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.view.tilesX * arguments.view.tilesY)
        return;
    arguments.ranges[id.x * 2] = 0;
    arguments.ranges[id.x * 2 + 1] = 0;
}

void identifyTileRanges(uint3 id) {
    const Arguments arguments = rootArguments<Arguments>();
    const uint count = arguments.instanceCount[0];
    for (uint index = id.x; index < count; index += arguments.threads) {
        const uint tile = arguments.keys[index];
        if (index == 0) {
            arguments.ranges[tile * 2] = 0;
        } else {
            const uint previous = arguments.keys[index - 1];
            if (tile != previous) {
                arguments.ranges[previous * 2 + 1] = index;
                arguments.ranges[tile * 2] = index;
            }
        }
        if (index == count - 1)
            arguments.ranges[tile * 2 + 1] = count;
    }
}

bool countDone(bool done, uint thread) {
    if (thread == 0)
        doneCount = 0;
    GroupMemoryBarrierWithGroupSync();
    if (done)
        InterlockedAdd(doneCount, 1);
    GroupMemoryBarrierWithGroupSync();
    return doneCount == groupSize;
}

float getPower(float2 delta, float4 conic) {
    return -0.5 * (conic.x * delta.x * delta.x + conic.z * delta.y * delta.y) - conic.y * delta.x * delta.y;
}

uint getBucket(uint rangeStart, uint tile) {
    return rangeStart / bucketSize + tile;
}

uint getCheckpoint(uint bucket, uint thread) {
    return (bucket * groupSize + thread) * (refined ? 2 : 1);
}

void storeCheckpoint(Arguments arguments, uint bucket, uint thread, float transmittance, float3 color, float3 normal) {
    const uint index = getCheckpoint(bucket, thread);
    arguments.checkpoints[index] = float4(transmittance, color);
    if (refined)
        arguments.checkpoints[index + 1] = float4(normal, 0.0);
}

void blendTiles(uint3 group, uint3 local, uint thread) {
    const Arguments arguments = rootArguments<Arguments>();
    const uint2 pixel = group.xy * tileSize + local.xy;
    const bool inside = all(pixel < uint2(arguments.view.width, arguments.view.height));
    const uint tile = group.y * arguments.view.tilesX + group.x;
    const uint2 range = uint2(arguments.ranges[tile * 2], arguments.ranges[tile * 2 + 1]);
    const float2 position = float2(pixel);
    const uint rounds = (range.y - range.x + groupSize - 1) / groupSize;
    int toDo = int(range.y - range.x);
    bool done = !inside;
    float transmittance = 1.0;
    uint contributor = 0;
    uint lastContributor = 0;
    float3 color = float3(0.0);
    float3 normal = float3(0.0);
    for (uint round = 0; round < rounds; ++round) {
        if (countDone(done, thread))
            break;
        const uint progress = round * groupSize + thread;
        if (range.x + progress < range.y) {
            const uint gaussian = arguments.values[range.x + progress];
            sharedIds[thread] = gaussian;
            sharedMeans[thread] = arguments.projected[gaussian].xy;
            sharedConics[thread] = arguments.conics[gaussian];
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint entry = 0; !done && entry < uint(min(int(groupSize), toDo)); ++entry) {
            if (contributor % bucketSize == 0)
                storeCheckpoint(arguments, getBucket(range.x, tile) + contributor / bucketSize, thread, transmittance, color, normal);
            ++contributor;
            const float4 conic = sharedConics[entry];
            const float power = getPower(sharedMeans[entry] - position, conic);
            if (power > 0.0)
                continue;
            const float alpha = getAlpha(conic.w, exp(power));
            if (alpha < alphaThreshold)
                continue;
            const float next = transmittance * (1.0 - alpha);
            //! The CUDA rasterizer of 3DGS stops before the Gaussian that drops the transmittance below the threshold, Faster-GS after it.
            if (!faster && next < transmittanceThreshold) {
                done = true;
                continue;
            }
            color += load3(arguments.colors, sharedIds[entry]) * alpha * transmittance;
            if (refined)
                normal += load3(arguments.normals, sharedIds[entry]) * alpha * transmittance;
            transmittance = next;
            lastContributor = contributor;
            done = next < transmittanceThreshold;
        }
        toDo -= int(groupSize);
    }
    if (!inside)
        return;
    const uint index = pixel.y * arguments.view.width + pixel.x;
    arguments.finalTransmittance[index] = transmittance;
    arguments.lastContributors[index] = lastContributor;
    store3(arguments.image, index, color + transmittance * getBackground(arguments));
    if (refined)
        store3(arguments.normalImage, index, normal);
}

//! One wave per bucket of 32 Gaussians, a lane per Gaussian, over the pixels of the tile: the transmittance and the colour in front of each lane are
//! a prefix product and sum over the wave from the checkpoint of the bucket, so each Gaussian sums its gradient alone and adds it once per tile.
void blendTilesBackward(uint3 group, uint3 local, uint thread) {
    const Arguments arguments = rootArguments<Arguments>();
    const uint2 pixel = group.xy * tileSize + local.xy;
    const bool inside = all(pixel < uint2(arguments.view.width, arguments.view.height));
    const uint index = inside ? pixel.y * arguments.view.width + pixel.x : 0;
    const uint tile = group.y * arguments.view.tilesX + group.x;
    const uint gradientCount = getGradientCount();
    const float3 background = getBackground(arguments);
    const float3 gain = refined ? arguments.frame[0].gain.xyz : float3(1.0);
    const float finalTransmittance = inside ? arguments.finalTransmittance[index] : 0.0;
    const uint lastContributor = inside ? arguments.lastContributors[index] : 0;
    const float3 pixelGradient = inside ? load3(arguments.imageGradient, index) : float3(0.0);
    const float3 normalPixelGradient = refined && inside ? load3(arguments.normalGradient, index) : float3(0.0);
    const float3 splatColor = inside ? load3(arguments.image, index) / gain - finalTransmittance * background : float3(0.0);
    const float3 splatNormal = refined && inside ? load3(arguments.normalImage, index) : float3(0.0);
    if (thread == 0)
        tileContributors = 0;
    GroupMemoryBarrierWithGroupSync();
    sharedIds[thread] = lastContributor;
    sharedColors[thread] = pixelGradient;
    sharedNormals[thread] = normalPixelGradient;
    sharedMeans[thread] = float2(dot(splatColor, pixelGradient) + dot(splatNormal, normalPixelGradient),
                                 finalTransmittance * dot(background, pixelGradient));
    const uint waveContributors = WaveActiveMax(lastContributor);
    if (WaveIsFirstLane())
        InterlockedMax(tileContributors, waveContributors);
    GroupMemoryBarrierWithGroupSync();
    const uint rangeStart = arguments.ranges[tile * 2];
    const uint buckets = (tileContributors + bucketSize - 1) / bucketSize;
    const uint lane = thread % bucketSize;
    const int2 tileOrigin = int2(group.xy * tileSize);
    for (uint bucket = thread / bucketSize; bucket < buckets; bucket += warpCount) {
        const uint entry = bucket * bucketSize + lane;
        const bool valid = entry < tileContributors;
        const uint gaussian = valid ? arguments.values[rangeStart + entry] : 0;
        const float2 mean = valid ? arguments.projected[gaussian].xy : float2(0.0);
        const float4 conic = valid ? arguments.conics[gaussian] : float4(0.0);
        const float3 color = valid ? load3(arguments.colors, gaussian) : float3(0.0);
        const float3 normal = refined && valid ? load3(arguments.normals, gaussian) : float3(0.0);
        const uint first = getBucket(rangeStart, tile) + bucket;
        float gradients[maxGradients] = {};
        for (uint target = 0; target < groupSize; ++target) {
            const uint last = sharedIds[target];
            if (bucket * bucketSize >= last)
                continue;
            const float3 gradient = sharedColors[target];
            const float3 normalGradient = sharedNormals[target];
            const uint checkpoint = getCheckpoint(first, target);
            const float4 front = arguments.checkpoints[checkpoint];
            const float frontNormal = refined ? dot(arguments.checkpoints[checkpoint + 1].xyz, normalGradient) : 0.0;
            const float frontWeight = dot(front.yzw, gradient) + frontNormal;
            const float2 delta = mean - float2(tileOrigin + int2(target % tileSize, target / tileSize));
            const float power = getPower(delta, conic);
            const float gaussianValue = exp(power);
            const float alpha = getAlpha(conic.w, gaussianValue);
            const bool contributes = valid && entry < last && power <= 0.0 && alpha >= alphaThreshold;
            const float weight = dot(color, gradient) + (refined ? dot(normal, normalGradient) : 0.0);
            const float step = contributes ? 1.0 - alpha : 1.0;
            const float blended = contributes ? alpha * weight : 0.0;
            const float before = WavePrefixProduct(step);
            const float ahead = WavePrefixSum(blended * before);
            if (!contributes)
                continue;
            const float transmittance = front.x * before;
            const float through = frontWeight + front.x * (ahead + blended * before);
            const float2 totals = sharedMeans[target];
            const float alphaGradient = transmittance * weight - (totals.x - through + totals.y) / getRemaining(alpha);
            const float valueGradient = conic.w * alphaGradient;
            const float gx = gaussianValue * delta.x;
            const float gy = gaussianValue * delta.y;
            gradients[0] += valueGradient * (-gx * conic.x - gy * conic.y);
            gradients[1] += valueGradient * (-gy * conic.z - gx * conic.y);
            gradients[2] += -0.5 * gx * delta.x * valueGradient;
            gradients[3] += -gx * delta.y * valueGradient;
            gradients[4] += -0.5 * gy * delta.y * valueGradient;
            gradients[5] += gaussianValue * alphaGradient;
            const float3 colorGradient = alpha * transmittance * gradient;
            gradients[6] += colorGradient.x;
            gradients[7] += colorGradient.y;
            gradients[8] += colorGradient.z;
            if (refined) {
                const float3 normalWeight = alpha * transmittance * normalGradient;
                gradients[9] += normalWeight.x;
                gradients[10] += normalWeight.y;
                gradients[11] += normalWeight.z;
            }
        }
        if (!valid)
            continue;
        [ForceUnroll]
        for (uint slot = 0; slot < maxGradients; ++slot)
            if (slot < gradientCount && gradients[slot] != 0.0)
                atomicAdd(arguments.splatGradients + gaussian * gradientCount + slot, gradients[slot]);
    }
}

void addPoseGradient(inout float sums[poseSums], CameraPose.Differential gradient) {
    [ForceUnroll]
    for (uint row = 0; row < 3; ++row) {
        [ForceUnroll]
        for (uint column = 0; column < 3; ++column)
            sums[row * 3 + column] += gradient.rotation[row][column];
        sums[9 + row] += gradient.translation[row];
    }
}

void preprocessGaussiansBackward(uint3 id) {
    const Arguments arguments = rootArguments<Arguments>();
    const ProjectionView view = getView(arguments);
    const CameraPose pose = getPose(arguments);
    const float2 ndcScale = 0.5 * float2(arguments.view.width, arguments.view.height);
    const uint gradientCount = getGradientCount();
    float poseGradient[poseSums] = {};
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        if (arguments.tilesTouched[index] == 0) {
            storeGaussian(arguments.gradients, index, (GaussianInput)0);
            continue;
        }
        float values[maxGradients] = {};
        [ForceUnroll]
        for (uint slot = 0; slot < maxGradients; ++slot)
            if (slot < gradientCount)
                values[slot] = atomicLoad(arguments.splatGradients + index * gradientCount + slot);
        Splat.Differential splatGradient;
        splatGradient.mean = float2(values[0], values[1]);
        splatGradient.conic = float3(values[2], values[3], values[4]);
        splatGradient.opacity = values[5];
        splatGradient.color = float3(values[6], values[7], values[8]);
        splatGradient.normal = float3(values[9], values[10], values[11]);
        var gaussian = diffPair(loadGaussian(arguments.parameters, index));
        if (refined) {
            var posePair = diffPair(pose);
            bwd_diff(getSplat)(gaussian, posePair, view, arguments.shDegree, splatGradient);
            addPoseGradient(poseGradient, posePair.d);
        } else {
            bwd_diff(getFixedPoseSplat)(gaussian, pose, view, arguments.shDegree, splatGradient);
        }
        GaussianInput gradient;
        gradient.mean = gaussian.d.mean;
        gradient.logScale = gaussian.d.logScale;
        gradient.rotation = gaussian.d.rotation;
        gradient.logitOpacity = gaussian.d.logitOpacity;
        gradient.sh = gaussian.d.sh;
        storeGaussian(arguments.gradients, index, gradient);
        if (arguments.accumulate == 0)
            continue;
        arguments.gradientSums[index] += length(splatGradient.mean * ndcScale);
        arguments.gradientCounts[index] += 1.0;
    }
    if (!refined)
        return;
    [ForceUnroll]
    for (uint slot = 0; slot < poseSums; ++slot) {
        const float sum = WaveActiveSum(poseGradient[slot]);
        if (WaveIsFirstLane())
            atomicAdd(arguments.refinement.sums + slot, sum);
    }
}

PoseDelta loadDelta(Refinement refinement) {
    PoseDelta delta;
    delta.rotation = load3(refinement.poseDelta, 0);
    delta.translation = load3(refinement.poseDelta, 1);
    return delta;
}

void beginFrame() {
    const Arguments arguments = rootArguments<Arguments>();
    const Refinement refinement = arguments.refinement;
    const CameraPose base = makePose(arguments.view.worldToCamera);
    const bool trained = refinement.trained != 0;
    const PoseDelta delta = trained ? loadDelta(refinement) : (PoseDelta)0;
    const CameraPose pose = applyDelta(delta, base);
    const float3 gain = exp(trained ? load3(refinement.exposure, 0) : float3(0.0));
    Frame frame;
    [ForceUnroll]
    for (uint row = 0; row < 3; ++row)
        frame.worldToCamera[row] = float4(pose.rotation[row], pose.translation[row]);
    frame.background = float4(arguments.view.background.xyz / gain, 0.0);
    frame.gain = float4(gain, 0.0);
    arguments.frame[0] = frame;
    [ForceUnroll]
    for (uint slot = 0; slot < poseSums + 3; ++slot)
        atomicStore(refinement.sums + slot, 0.0);
}

void applyExposure(uint3 id) {
    const Arguments arguments = rootArguments<Arguments>();
    if (any(id.xy >= uint2(arguments.view.width, arguments.view.height)))
        return;
    const uint index = id.y * arguments.view.width + id.x;
    store3(arguments.image, index, load3(arguments.image, index) * arguments.frame[0].gain.xyz);
}

//! An alpha of zero marks a pixel without a prior.
float3 unpackNormal(uint packed) {
    if ((packed >> 24) == 0)
        return float3(0.0);
    return float3(float(packed & 0xff), float((packed >> 8) & 0xff), float((packed >> 16) & 0xff)) / 255.0 * 2.0 - 1.0;
}

//! The alpha-weighted cosine loss of LichtFeld Studio between the rendered normals and the prior, with its gradient on the rendered normals only.
float3 getNormalGradient(Refinement refinement, float3 normal, uint index) {
    if (refinement.normalScale == 0.0)
        return float3(0.0);
    const float alpha = float(refinement.target[index] >> 24) / 255.0;
    const float3 prior = unpackNormal(refinement.normalTarget[index]);
    const float priorLength = length(prior);
    const float normalLength = length(normal);
    if (alpha < minNormalAlpha || priorLength < minPriorLength || normalLength < minNormalLength)
        return float3(0.0);
    const float3 unitPrior = prior / priorLength;
    const float3 unitNormal = normal / normalLength;
    return -refinement.normalScale * alpha * (unitPrior - dot(unitNormal, unitPrior) * unitNormal) / normalLength;
}

void writeNormalGradient(uint3 id) {
    const Arguments arguments = rootArguments<Arguments>();
    if (any(id.xy >= uint2(arguments.view.width, arguments.view.height)))
        return;
    const uint index = id.y * arguments.view.width + id.x;
    store3(arguments.normalGradient, index, getNormalGradient(arguments.refinement, load3(arguments.normalImage, index), index));
}

void exposureBackward(uint3 id) {
    const Arguments arguments = rootArguments<Arguments>();
    const Frame frame = arguments.frame[0];
    float3 sum = float3(0.0);
    if (all(id.xy < uint2(arguments.view.width, arguments.view.height))) {
        const uint index = id.y * arguments.view.width + id.x;
        const float3 gradient = load3(arguments.imageGradient, index);
        const float3 background = arguments.finalTransmittance[index] * frame.background.xyz * frame.gain.xyz;
        sum = gradient * (load3(arguments.image, index) - background);
        store3(arguments.imageGradient, index, gradient * frame.gain.xyz);
    }
    [ForceUnroll]
    for (uint channel = 0; channel < 3; ++channel) {
        const float total = WaveActiveSum(sum[channel]);
        if (WaveIsFirstLane())
            atomicAdd(arguments.refinement.sums + poseSums + channel, total);
    }
}

void finishFrame() {
    const Arguments arguments = rootArguments<Arguments>();
    const Refinement refinement = arguments.refinement;
    CameraPose.Differential poseGradient;
    [ForceUnroll]
    for (uint row = 0; row < 3; ++row) {
        [ForceUnroll]
        for (uint column = 0; column < 3; ++column)
            poseGradient.rotation[row][column] = atomicLoad(refinement.sums + row * 3 + column);
        poseGradient.translation[row] = atomicLoad(refinement.sums + 9 + row);
    }
    var delta = diffPair(loadDelta(refinement));
    bwd_diff(applyDelta)(delta, makePose(arguments.view.worldToCamera), poseGradient);
    store3(refinement.poseGradient, 0, delta.d.rotation);
    store3(refinement.poseGradient, 1, delta.d.translation);
    const float3 logGain = load3(refinement.exposure, 0);
    [ForceUnroll]
    for (uint channel = 0; channel < 3; ++channel)
        refinement.exposureGradient[channel] = atomicLoad(refinement.sums + poseSums + channel) + exposureDecay * logGain[channel];
}
