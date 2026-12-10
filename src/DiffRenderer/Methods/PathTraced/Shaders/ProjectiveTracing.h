#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace ProjectiveTracing {

using namespace NoorRHI;

static const uint materialChannels = 6;
static const uint invalidEdge = 0xffffffffu;
static const uint groupSize = 256;
static const uint scanItems = 4;
static const uint scanBlock = groupSize * scanItems;
static const uint nodeFloats = 6;
static const uint pointFloats = 3;
static const uint counterNodes = 0;
static const uint counterPoints = 1;
static const uint counterNonZero = 2;
static const uint counterCount = 4;
static const uint statisticMass = 0;
static const uint statisticLeafMass = 1;
static const uint statisticCount = 2;
static const uint octreeMaxDepth = 9;
static const uint octreeSlices = 100;

struct Arguments {
    //! The rows of the world-to-camera transform.
    float4 rows[3];
    float4 intrinsics;
    float4 origin;
    float4 background;
    AccelerationStructureHandle scene;
    Ptr<float> positions;
    Ptr<uint> triangles;
    Ptr<uint> oppositeEdges;
    Ptr<float> normals;
    Ptr<float> normalSums;
    Ptr<float> normalSumGradients;
    Ptr<float> materials;
    Ptr<float> cornerUvs;
    Ptr<float> environment;
    Ptr<float> environmentRows;
    Ptr<float> environmentRowIntegrals;
    Ptr<float> environmentMarginal;
    Ptr<float> sampleRadiance;
    Ptr<float> radiance;
    Ptr<float> image;
    Ptr<float> imageGradient;
    Ptr<float> adjoint;
    Ptr<float> primaryCdf;
    Ptr<float> edgeCdf;
    Ptr<float> points;
    Ptr<uint> pointNodes;
    Ptr<float> nodes;
    Ptr<float> nextNodes;
    Ptr<float> leaves;
    Ptr<uint> leafFlags;
    Ptr<uint> leafRanks;
    Ptr<float> leafCdf;
    Ptr<float> scanInput;
    Ptr<float> scanOutput;
    Ptr<float> scanTotals;
    Ptr<uint> scanInputCounts;
    Ptr<uint> scanOutputCounts;
    Ptr<uint> scanTotalCounts;
    Ptr<float> values;
    AtomicPtr<float> atomicValues;
    AtomicPtr<float> positionGradients;
    AtomicPtr<float> normalGradients;
    AtomicPtr<float> materialGradients;
    AtomicPtr<float> environmentGradients;
    AtomicPtr<float> normalAccumulator;
    AtomicPtr<float> leafMass;
    AtomicPtr<float> statistics;
    AtomicPtr<uint> childCounts;
    AtomicPtr<uint> counters;
    uint width;
    uint height;
    uint vertexCount;
    uint triangleCount;
    uint environmentWidth;
    uint environmentHeight;
    uint textureWidth;
    uint textureHeight;
    uint textured;
    uint seed;
    uint samplesPerPixel;
    uint maxDepth;
    uint rrDepth;
    uint sampleCount;
    uint nodeCount;
    uint leafCount;
    uint leafOffset;
    uint pointCapacity;
    uint appendPoints;
    uint scanCount;
    uint valueCount;
    uint octreeDepth;
    float massThreshold;
    float lowValue;
    float highValue;
    float nearClip;
    uint extraLeafSamples;
    uint walkCount;
};

}

#if !defined(__SLANG__)
#include <cstddef>
static_assert(sizeof(ProjectiveTracing::Arguments) == 568);
static_assert(offsetof(ProjectiveTracing::Arguments, scene) == 96);
static_assert(offsetof(ProjectiveTracing::Arguments, positions) == 104);
static_assert(offsetof(ProjectiveTracing::Arguments, counters) == 448);
static_assert(offsetof(ProjectiveTracing::Arguments, width) == 456);
static_assert(offsetof(ProjectiveTracing::Arguments, walkCount) == 564);
#endif
