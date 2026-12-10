#pragma once

#include "Silhouettes.slang"

static const uint invalidNode = 0xffffffffu;
static const uint seedSalt = 0x5555aaaau;
static const uint leafSalt = 0xffffffffu;
static const uint indirectSalt = 0x68e31da4u;
//! The fraction of the total leaf mass below which a leaf is never sampled, clamp_mass_thres of Mitsuba.
static const float leafMassThreshold = 1e-8;

struct Box {
    float3 lower;
    float3 upper;
}

Box loadBox(Ptr<float> values, uint index) {
    Box box;
    box.lower = loadFloat3(values, 2 * index);
    box.upper = loadFloat3(values, 2 * index + 1);
    return box;
}

void storeBox(Ptr<float> values, uint index, Box box) {
    storeFloat3(values, 2 * index, box.lower);
    storeFloat3(values, 2 * index + 1, box.upper);
}

float getVolume(Box box) {
    const float3 size = box.upper - box.lower;
    return size.x * size.y * size.z;
}

float3 lerpBox(Box box, inout Random random) {
    const float x = random.next();
    const float y = random.next();
    return lerp(box.lower, box.upper, float3(x, y, random.next()));
}

void traceSeed(Arguments arguments, uint3 id) {
    if (!isPixel(arguments, id))
        return;
    const uint index = getSampleIndex(arguments, id);
    Random random = Random(index, arguments.seed ^ seedSalt, 0u);
    const CameraRay ray = makePixelRay(arguments, id, random);
    SeedRay seed;
    tracePath(arguments, random, makePathState(ray.origin, ray.direction, ray.tMax, 0), true, seed);
    if (!seed.valid)
        return;
    const Projected projected = projectSeed(arguments, random, seed);
    if (!projected.valid)
        return;
    const float3 point = invertSilhouetteSample(arguments, projected);
    const float mass = getIntegrandMass(arguments, random, point);
    if (arguments.appendPoints == 0) {
        atomicAdd(arguments.statistics + ProjectiveTracing::statisticMass, mass);
        if (mass > 0.0)
            atomicAdd(arguments.counters + ProjectiveTracing::counterNonZero, 1u);
        return;
    }
    if (!(mass > arguments.massThreshold))
        return;
    const uint slot = atomicAdd(arguments.counters + ProjectiveTracing::counterPoints, 1u);
    if (slot >= arguments.pointCapacity)
        return;
    storeFloat3(arguments.points, slot, point);
}

float getSliceBound(uint slice) {
    return float(slice) * (1.0 / float(ProjectiveTracing::octreeSlices));
}

void initializeSlice(Arguments arguments, uint slice) {
    if (slice >= ProjectiveTracing::octreeSlices)
        return;
    Box box;
    box.lower = float3(getSliceBound(slice), 0.0, 0.0);
    box.upper = float3(getSliceBound(slice + 1), 1.0, 1.0);
    storeBox(arguments.nodes, slice, box);
}

//! dr.binary_search of Mitsuba: the first slice whose lower bound is not below x, minus one, so x = 0 has no slice.
void locatePoint(Arguments arguments, uint point) {
    if (point >= arguments.sampleCount)
        return;
    const float x = arguments.points[3 * point];
    uint low = 0;
    uint high = ProjectiveTracing::octreeSlices;
    while (low < high) {
        const uint middle = (low + high) / 2;
        if (getSliceBound(middle) < x)
            low = middle + 1;
        else
            high = middle;
    }
    arguments.pointNodes[point] = low - 1;
}

uint getOctant(float3 position, float3 middle) {
    return (position.x > middle.x ? 1u : 0u) + (position.y > middle.y ? 2u : 0u) + (position.z > middle.z ? 4u : 0u);
}

void splitNode(Arguments arguments, uint node) {
    if (node >= arguments.nodeCount)
        return;
    const Box box = loadBox(arguments.nodes, node);
    const float3 middle = (box.lower + box.upper) * 0.5;
    for (uint octant = 0; octant < 8; ++octant) {
        const uint3 side = uint3(octant & 1u, (octant >> 1) & 1u, (octant >> 2) & 1u);
        Box child;
        child.lower = select(side != 0u, middle, box.lower);
        child.upper = select(side != 0u, box.upper, middle);
        const uint index = node + octant * arguments.nodeCount;
        storeBox(arguments.nextNodes, index, child);
        atomicStore(arguments.childCounts + index, 0u);
    }
}

void assignPoint(Arguments arguments, uint point) {
    if (point >= arguments.sampleCount)
        return;
    const uint node = arguments.pointNodes[point];
    if (node == invalidNode)
        return;
    const Box box = loadBox(arguments.nodes, node);
    const uint child = node + getOctant(loadFloat3(arguments.points, point), (box.lower + box.upper) * 0.5) * arguments.nodeCount;
    arguments.pointNodes[point] = child;
    atomicAdd(arguments.childCounts + child, 1u);
}

void classifyChild(Arguments arguments, uint child) {
    if (child >= 8 * arguments.nodeCount)
        return;
    const uint count = atomicLoad(arguments.childCounts + child);
    const bool leaf = (arguments.octreeDepth >= 3 && count <= 1) || arguments.octreeDepth >= ProjectiveTracing::octreeMaxDepth;
    arguments.leafFlags[child] = leaf ? 1u : 0u;
}

void compactChild(Arguments arguments, uint child) {
    if (child >= 8 * arguments.nodeCount)
        return;
    const uint rank = arguments.leafRanks[child];
    const Box box = loadBox(arguments.nextNodes, child);
    if (arguments.leafFlags[child] != 0)
        storeBox(arguments.leaves, arguments.leafOffset + rank, box);
    else
        storeBox(arguments.nodes, child - rank, box);
}

void remapPoint(Arguments arguments, uint point) {
    if (point >= arguments.sampleCount)
        return;
    const uint child = arguments.pointNodes[point];
    if (child == invalidNode)
        return;
    arguments.pointNodes[point] = arguments.leafFlags[child] != 0 ? invalidNode : child - arguments.leafRanks[child];
}

void flushNode(Arguments arguments, uint node) {
    if (node >= arguments.nodeCount)
        return;
    storeBox(arguments.leaves, arguments.leafOffset + node, loadBox(arguments.nodes, node));
}

void estimateLeafMass(Arguments arguments, uint index) {
    if (index >= arguments.sampleCount)
        return;
    const uint leaf = arguments.leafOffset + index / arguments.extraLeafSamples;
    if (leaf >= arguments.leafCount)
        return;
    Random random = Random(leaf, leafSalt ^ arguments.seed, index % arguments.extraLeafSamples);
    const float3 point = lerpBox(loadBox(arguments.leaves, leaf), random);
    const float mass = getIntegrandMass(arguments, random, point) / float(arguments.extraLeafSamples);
    if (mass == 0.0)
        return;
    atomicAdd(arguments.leafMass + leaf, mass);
    atomicAdd(arguments.statistics + ProjectiveTracing::statisticLeafMass, mass);
}

void writeLeafWeight(Arguments arguments, uint leaf) {
    if (leaf >= arguments.leafCount)
        return;
    const float mass = atomicLoad(arguments.leafMass + leaf);
    atomicStore(arguments.leafMass + leaf, 0.0);
    const float total = atomicLoad(arguments.statistics + ProjectiveTracing::statisticLeafMass);
    arguments.scanInput[leaf] = mass < leafMassThreshold * total ? 0.0 : mass * getVolume(loadBox(arguments.leaves, leaf));
}

void estimateIndirectBoundary(Arguments arguments, uint index) {
    if (index >= arguments.sampleCount)
        return;
    const float total = arguments.leafCdf[arguments.leafCount - 1];
    if (!(total > 0.0))
        return;
    Random random = Random(index, arguments.seed, indirectSalt);
    const uint leaf = findBin(arguments.leafCdf, arguments.leafCount, random.next() * total);
    const float probability = (arguments.leafCdf[leaf] - (leaf > 0 ? arguments.leafCdf[leaf - 1] : 0.0)) / total;
    if (!(probability > 0.0))
        return;
    const Box box = loadBox(arguments.leaves, leaf);
    const float3 point = lerpBox(box, random);
    const IndirectIntegrand integrand = evaluateIndirectIntegrand(arguments, random, point);
    if (!integrand.valid)
        return;
    const float weight = dot(loadAdjoint(arguments, integrand.pixel), integrand.value) * getVolume(box) / (probability * float(arguments.sampleCount));
    addBoundaryGradient(arguments, integrand.sample, weight);
}
