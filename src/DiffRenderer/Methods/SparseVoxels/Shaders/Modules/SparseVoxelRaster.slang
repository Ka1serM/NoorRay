#include "SparseVoxelOctree.slang"

typealias RasterArguments = SparseVoxelLayout::RasterArguments;
typealias StatisticsArguments = SparseVoxelLayout::StatisticsArguments;
typealias SampleRateArguments = SparseVoxelLayout::SampleRateArguments;

static const uint tileSize = 16;
static const uint groupSize = tileSize * tileSize;
static const uint voxelBits = 29;
static const uint voxelMask = (1u << voxelBits) - 1;

groupshared uint sharedValues[groupSize];
groupshared uint2 sharedBoxes[groupSize];
groupshared float4 sharedCenters[groupSize];
groupshared float sharedGeometry[groupSize * 8];
groupshared float3 sharedColors[groupSize];
groupshared uint doneCount;

void prepareVoxels(uint3 id) {
    const RasterArguments arguments = rootArguments<RasterArguments>();
    const Voxels voxels = arguments.voxels;
    for (uint index = id.x; index < voxels.count; index += voxels.threads) {
        const float4 box = getVoxelBox(voxels, index);
        arguments.centers[index] = box;
        const Footprint footprint = getFootprint(arguments.camera, box);
        const uint duplicates = getDuplicates(footprint);
        arguments.duplicates[index] = duplicates;
        arguments.boxes[index] = footprint.box;
        arguments.quadrants[index] = footprint.quadrants;
        if (duplicates == 0)
            continue;
        for (uint corner = 0; corner < 8; ++corner)
            arguments.geometry[index * 8 + corner] = voxels.densities[voxels.corners[index * 8 + corner]];
        if (arguments.computeColors != 0)
            storeColor3(arguments.colors, index, evaluateColor(voxels, index, getViewDirection(box.xyz, arguments.camera.origin.xyz)));
    }
}

void countVoxelInstances() {
    const RasterArguments arguments = rootArguments<RasterArguments>();
    const uint last = arguments.voxels.count - 1;
    const uint total = arguments.offsets[last] + arguments.duplicates[last];
    arguments.instanceCounts[0] = min(total, arguments.instanceCapacity);
    arguments.instanceCounts[1] = total;
}

uint2 getOrderTable(uint quadrant) {
    uint2 table = uint2(0);
    for (uint group = 0; group < maxLevels; ++group) {
        const uint shift = 3 * group;
        if (shift < 32)
            table.x |= quadrant << shift;
        if (shift + 3 > 32)
            table.y |= shift >= 32 ? quadrant << (shift - 32) : quadrant >> (32 - shift);
    }
    return table;
}

void duplicateVoxels(uint3 id) {
    const RasterArguments arguments = rootArguments<RasterArguments>();
    const Voxels voxels = arguments.voxels;
    for (uint index = id.x; index < voxels.count; index += voxels.threads) {
        if (arguments.duplicates[index] == 0)
            continue;
        const uint4 tiles = getTileRect(arguments.camera, arguments.boxes[index]);
        const uint2 path = voxels.paths[index];
        const uint quadrants = arguments.quadrants[index];
        uint offset = arguments.offsets[index];
        for (uint quadrant = 0; quadrant < 8; ++quadrant) {
            if ((quadrants & (1u << quadrant)) == 0)
                continue;
            const uint2 rank = path ^ getOrderTable(quadrant);
            for (uint y = tiles.y; y <= tiles.w; ++y)
                for (uint x = tiles.x; x <= tiles.z && offset < arguments.instanceCapacity; ++x) {
                    const uint tile = y * arguments.camera.tilesX + x;
                    arguments.keys[offset] = uint2(rank.x, rank.y | tile << 16);
                    arguments.values[offset] = quadrant << voxelBits | index;
                    ++offset;
                }
        }
    }
}

void clearTileRanges(uint3 id) {
    const RasterArguments arguments = rootArguments<RasterArguments>();
    if (id.x >= arguments.camera.tilesX * arguments.camera.tilesY)
        return;
    arguments.ranges[id.x] = uint2(0);
    atomicStore(arguments.tileLast + id.x, 0);
}

void identifyTileRanges(uint3 id) {
    const RasterArguments arguments = rootArguments<RasterArguments>();
    const uint count = arguments.instanceCounts[0];
    for (uint index = id.x; index < count; index += arguments.instanceThreads) {
        const uint tile = arguments.keys[index].y >> 16;
        if (index == 0)
            arguments.ranges[tile].x = 0;
        else {
            const uint previous = arguments.keys[index - 1].y >> 16;
            if (tile != previous) {
                arguments.ranges[previous].y = index;
                arguments.ranges[tile].x = index;
            }
        }
        if (index == count - 1)
            arguments.ranges[tile].y = count;
    }
}

void addLoss(AtomicPtr<float> losses, uint slot, float value) {
    const float sum = WaveActiveSum(value);
    if (WaveIsFirstLane() && sum != 0.0)
        atomicAdd(losses + slot, sum);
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

void loadShared(RasterArguments arguments, uint instance, uint thread) {
    const uint value = arguments.values[instance];
    const uint voxel = value & voxelMask;
    sharedValues[thread] = value;
    sharedBoxes[thread] = arguments.boxes[voxel];
    sharedCenters[thread] = arguments.centers[voxel];
    for (uint corner = 0; corner < 8; ++corner)
        sharedGeometry[thread * 8 + corner] = arguments.geometry[voxel * 8 + corner];
    sharedColors[thread] = loadColor3(arguments.colors, voxel);
}

struct PixelRay {
    uint2 pixel;
    bool inside;
    float3 origin;
    float3 direction;
    float3 inverseDirection;
    uint quadrant;
}

PixelRay getPixelRay(RasterArguments arguments, uint3 group, uint3 local) {
    PixelRay ray;
    ray.pixel = group.xy * tileSize + local.xy;
    ray.inside = all(ray.pixel < uint2(arguments.camera.width, arguments.camera.height));
    ray.origin = arguments.camera.origin.xyz;
    ray.direction = getRayDirection(arguments.camera, float2(ray.pixel));
    ray.inverseDirection = 1.0 / ray.direction;
    ray.quadrant = getRayQuadrant(ray.direction);
    return ray;
}

struct Segment {
    float near;
    float far;
    float alpha;
    float integral;
    float integralGradient[8];
};

//! The quadrature of SVRaster: sampleCount midpoints between the entry and the exit, each weighted by 100 times the step.
bool integrateVoxel(PixelRay ray, uint entry, out Segment segment) {
    segment = {};
    if (!isInBox(ray.pixel, sharedBoxes[entry]) || ray.quadrant != sharedValues[entry] >> voxelBits)
        return false;
    const float4 box = sharedCenters[entry];
    const float2 range = intersectBox(box, ray.origin, ray.inverseDirection);
    if (range.x > range.y)
        return false;
    segment.near = range.x;
    segment.far = range.y;
    const float step = (range.y - range.x) / float(sampleCount);
    const float3 start = ray.origin + (range.x + 0.5 * step) * ray.direction;
    float3 local = (start - (box.xyz - 0.5 * box.w)) / box.w;
    const float3 localStep = step * ray.direction / box.w;
    for (uint sample = 0; sample < sampleCount; ++sample, local += localStep) {
        float weights[8];
        getTrilinearWeights(local, weights);
        float raw = 0.0;
        for (uint corner = 0; corner < 8; ++corner)
            raw += sharedGeometry[entry * 8 + corner] * weights[corner];
        segment.integral += stepScale * step * activateDensity(raw);
        const float derivative = stepScale * step * activateDensityDerivative(raw);
        for (uint corner = 0; corner < 8; ++corner)
            segment.integralGradient[corner] += derivative * weights[corner];
    }
    segment.alpha = min(maxAlpha, 1.0 - exp(-segment.integral));
    return true;
}

void rasterizeTiles(uint3 group, uint3 local, uint thread) {
    const RasterArguments arguments = rootArguments<RasterArguments>();
    const PixelRay ray = getPixelRay(arguments, group, local);
    const uint tile = group.y * arguments.camera.tilesX + group.x;
    const uint2 range = arguments.ranges[tile];
    const uint rounds = (range.y - range.x + groupSize - 1) / groupSize;
    int toDo = int(range.y - range.x);
    bool done = !ray.inside;
    float transmittance = 1.0;
    uint contributor = 0;
    uint lastContributor = 0;
    float3 color = float3(0.0);
    float distortion = 0.0;
    float weightSum = 0.0;
    float distortionLoss = 0.0;
    float concentrationLoss = 0.0;
    const float3 target = ray.inside && arguments.concentrationWeight > 0.0 ? loadColor3(arguments.target, ray.pixel.y * arguments.camera.width + ray.pixel.x) : float3(0.0);
    for (uint round = 0; round < rounds; ++round, toDo -= int(groupSize)) {
        if (countDone(done, thread))
            break;
        const uint progress = round * groupSize + thread;
        if (range.x + progress < range.y)
            loadShared(arguments, range.x + progress, thread);
        GroupMemoryBarrierWithGroupSync();
        const uint count = uint(min(int(groupSize), toDo));
        uint processed = 0;
        for (uint entry = 0; !done && entry < count; ++entry) {
            Segment segment;
            if (!integrateVoxel(ray, entry, segment) || segment.alpha < minAlpha)
                continue;
            processed = entry + 1;
            const float weight = transmittance * segment.alpha;
            color += weight * sharedColors[entry];
            const float near = getContractedDepth(segment.near);
            const float far = getContractedDepth(segment.far);
            const float mean = 0.5 * (near + far);
            distortionLoss += 2.0 * weight * (mean * weightSum - distortion) + weight * weight * (far - near) / 3.0;
            const float3 difference = sharedColors[entry] - target;
            concentrationLoss += weight * dot(difference, difference);
            distortion += weight * mean;
            weightSum += weight;
            transmittance *= 1.0 - segment.alpha;
            done = done || transmittance < stopTransmittance;
            lastContributor = contributor + processed;
            if (arguments.trackWeights != 0)
                atomicMax(arguments.maxWeights + (sharedValues[entry] & voxelMask), asuint(weight));
        }
        contributor += done ? processed : count;
        GroupMemoryBarrierWithGroupSync();
    }
    addLoss(arguments.losses, 0, ray.inside ? arguments.distortionWeight * distortionLoss : 0.0);
    addLoss(arguments.losses, 1, ray.inside ? arguments.concentrationWeight * concentrationLoss : 0.0);
    if (!ray.inside)
        return;
    const uint pixel = ray.pixel.y * arguments.camera.width + ray.pixel.x;
    arguments.contributors[pixel] = lastContributor;
    storeColor3(arguments.image, pixel, color + transmittance * arguments.background.xyz);
    arguments.transmittance[pixel] = transmittance;
    arguments.distortion[pixel] = distortion;
    atomicMax(arguments.tileLast + tile, range.x + lastContributor);
}

struct DistortionState {
    float prefixWeightedDepth;
    float prefixWeight;
    float suffixWeightedDepth;
    float suffixWeight;
};

//! The gradient of the distortion loss of DVGOv2 for one voxel, in the back-to-front order of the backward pass; as in SVRaster, the colour concentration loss has no gradient to the weights.
float getDistortionGradient(inout DistortionState state, Segment segment, float weight) {
    const float near = getContractedDepth(segment.near);
    const float far = getContractedDepth(segment.far);
    const float mean = 0.5 * (near + far);
    const float weightedDepth = mean * weight;
    state.prefixWeightedDepth -= weightedDepth;
    state.prefixWeight -= weight;
    const float self = 0.6666666 * weight * (far - near);
    const float pairs = 2.0 * (mean * (state.prefixWeight - state.suffixWeight) - (state.prefixWeightedDepth - state.suffixWeightedDepth));
    state.suffixWeightedDepth += weightedDepth;
    state.suffixWeight += weight;
    return self + pairs;
}

void rasterizeTilesBackward(uint3 group, uint3 local, uint thread) {
    const RasterArguments arguments = rootArguments<RasterArguments>();
    const PixelRay ray = getPixelRay(arguments, group, local);
    const uint tile = group.y * arguments.camera.tilesX + group.x;
    const uint2 range = uint2(arguments.ranges[tile].x, atomicLoad(arguments.tileLast + tile));
    const uint rounds = (range.y - range.x + groupSize - 1) / groupSize;
    int toDo = int(range.y - range.x);
    const uint pixel = ray.inside ? ray.pixel.y * arguments.camera.width + ray.pixel.x : 0;
    const float finalTransmittance = ray.inside ? arguments.transmittance[pixel] : 0.0;
    float transmittance = finalTransmittance;
    uint contributor = uint(toDo);
    const uint lastContributor = ray.inside ? arguments.contributors[pixel] : 0;
    const float3 pixelGradient = ray.inside ? loadColor3(arguments.imageGradient, pixel) : float3(0.0);
    float transmittanceGradient = ray.inside ? arguments.transmittanceGradient[pixel] + dot(arguments.background.xyz, pixelGradient) : 0.0;
    const float3 target = ray.inside && arguments.concentrationWeight > 0.0 ? loadColor3(arguments.target, pixel) : float3(0.0);
    DistortionState distortion = { ray.inside ? arguments.distortion[pixel] : 0.0, 1.0 - finalTransmittance, 0.0, 0.0 };
    for (uint round = 0; round < rounds; ++round, toDo -= int(groupSize)) {
        GroupMemoryBarrierWithGroupSync();
        const uint progress = round * groupSize + thread;
        if (range.x + progress < range.y)
            loadShared(arguments, range.y - progress - 1, thread);
        GroupMemoryBarrierWithGroupSync();
        const uint count = uint(min(int(groupSize), toDo));
        for (uint entry = 0; ray.inside && entry < count; ++entry) {
            --contributor;
            if (contributor >= lastContributor)
                continue;
            Segment segment;
            if (!integrateVoxel(ray, entry, segment) || segment.alpha < minAlpha)
                continue;
            transmittance /= 1.0 - segment.alpha;
            const float weight = segment.alpha * transmittance;
            const float3 color = sharedColors[entry];
            float weightGradient = dot(pixelGradient, color);
            if (arguments.distortionWeight > 0.0)
                weightGradient += arguments.distortionWeight * getDistortionGradient(distortion, segment, weight);
            const float alphaGradient = transmittance * (weightGradient - transmittanceGradient);
            transmittanceGradient += segment.alpha * (weightGradient - transmittanceGradient);
            const float integralGradient = alphaGradient * exp(-segment.integral);
            const uint voxel = sharedValues[entry] & voxelMask;
            for (uint corner = 0; corner < 8; ++corner)
                atomicAdd(arguments.geometryGradient + voxel * 8 + corner, integralGradient * segment.integralGradient[corner]);
            float3 colorGradient = weight * pixelGradient;
            if (arguments.concentrationWeight > 0.0)
                colorGradient += arguments.concentrationWeight * weight * 2.0 * (color - target);
            for (uint channel = 0; channel < 3; ++channel)
                atomicAdd(arguments.colorGradient + voxel * 3 + channel, colorGradient[channel]);
            atomicAdd(arguments.priorities + voxel, abs(alphaGradient * segment.alpha));
        }
    }
}

void scatterVoxelGradients(uint3 id) {
    const RasterArguments arguments = rootArguments<RasterArguments>();
    const Voxels voxels = arguments.voxels;
    for (uint index = id.x; index < voxels.count; index += voxels.threads) {
        const float3 colorGradient = float3(atomicLoad(arguments.colorGradient + index * 3), atomicLoad(arguments.colorGradient + index * 3 + 1),
                                            atomicLoad(arguments.colorGradient + index * 3 + 2));
        const float3 center = arguments.centers[index].xyz;
        evaluateColorBackward(voxels, index, getViewDirection(center, arguments.camera.origin.xyz), colorGradient, arguments.sh0Gradient,
                              arguments.shRestGradient);
        if (arguments.duplicates[index] == 0)
            continue;
        for (uint corner = 0; corner < 8; ++corner) {
            const float gradient = atomicLoad(arguments.geometryGradient + index * 8 + corner);
            if (gradient != 0.0)
                atomicAdd(arguments.densityGradient + voxels.corners[index * 8 + corner], gradient);
        }
    }
}

//! The subgradient of the density total variation of SVRaster: each corner against its three neighbours in the voxel, +1 when greater and -1 otherwise.
void addVariationGradients(uint3 id) {
    const RasterArguments arguments = rootArguments<RasterArguments>();
    const Voxels voxels = arguments.voxels;
    for (uint index = id.x; index < voxels.count; index += voxels.threads) {
        float values[8];
        for (uint corner = 0; corner < 8; ++corner)
            values[corner] = voxels.densities[voxels.corners[index * 8 + corner]];
        for (uint corner = 0; corner < 8; ++corner) {
            int sign = 0;
            for (uint axis = 1; axis < 8; axis <<= 1)
                sign += values[corner] > values[corner ^ axis] ? 1 : -1;
            atomicAdd(arguments.densityGradient + voxels.corners[index * 8 + corner], arguments.variationWeight * float(sign));
        }
    }
}

void mergeVoxelStatistics(uint3 id) {
    const StatisticsArguments arguments = rootArguments<StatisticsArguments>();
    const Voxels voxels = arguments.voxels;
    for (uint index = id.x; index < voxels.count; index += voxels.threads) {
        const uint weight = arguments.cameraWeights[index];
        if (asfloat(weight) <= 0.0)
            continue;
        arguments.maxWeights[index] = max(arguments.maxWeights[index], weight);
        const float depth = dot(arguments.centers[index].xyz - arguments.origin.xyz, arguments.axis.xyz);
        arguments.intervals[index] = min(arguments.intervals[index], depth * arguments.axis.w);
    }
}

//! mark_max_samp_rate of SVRaster: the largest voxel size over the sample interval among the cameras that see the voxel at their native size.
void measureVoxelSampleRates(uint3 id) {
    const SampleRateArguments arguments = rootArguments<SampleRateArguments>();
    const Voxels voxels = arguments.voxels;
    for (uint index = id.x; index < voxels.count; index += voxels.threads) {
        const float4 box = getVoxelBox(voxels, index);
        float rate = 0.0;
        for (uint view = 0; view < arguments.cameraCount; ++view) {
            const Camera camera = arguments.cameras[view];
            if (getDuplicates(getFootprint(camera, box)) == 0)
                continue;
            const float depth = dot(box.xyz - camera.origin.xyz, camera.worldToCamera[2].xyz);
            if (depth <= arguments.near)
                continue;
            rate = max(rate, box.w / (depth / camera.intrinsics.x));
        }
        arguments.rates[index] = rate;
    }
}
