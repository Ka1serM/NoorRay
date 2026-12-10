#pragma once

#include "TracingScene.slang"

static const uint scanGroup = ProjectiveTracing::groupSize;
static const uint scanItems = ProjectiveTracing::scanItems;
static const uint scanBlock = ProjectiveTracing::scanBlock;

groupshared float scanValues[scanBlock];
groupshared float threadSums[scanGroup];

//! Writes the inclusive prefix sum of each block of scanInput to scanOutput and the block sum to scanTotals.
void scanFloatBlock(Arguments arguments, uint block, uint thread) {
    const uint start = block * scanBlock;
    for (uint item = 0; item < scanItems; ++item) {
        const uint index = start + item * scanGroup + thread;
        scanValues[item * scanGroup + thread] = index < arguments.scanCount ? arguments.scanInput[index] : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();
    float sum = 0.0;
    for (uint item = 0; item < scanItems; ++item)
        sum += scanValues[thread * scanItems + item];
    threadSums[thread] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 1; stride < scanGroup; stride *= 2) {
        const float other = thread >= stride ? threadSums[thread - stride] : 0.0;
        GroupMemoryBarrierWithGroupSync();
        threadSums[thread] += other;
        GroupMemoryBarrierWithGroupSync();
    }
    float prefix = thread > 0 ? threadSums[thread - 1] : 0.0;
    for (uint item = 0; item < scanItems; ++item) {
        prefix += scanValues[thread * scanItems + item];
        const uint index = start + thread * scanItems + item;
        if (index < arguments.scanCount)
            arguments.scanOutput[index] = prefix;
    }
    if (thread == scanGroup - 1)
        arguments.scanTotals[block] = threadSums[thread];
}

//! Adds the scanned sums of the earlier blocks, which are in scanTotals.
void addBlockOffsets(Arguments arguments, uint index) {
    const uint block = index / scanBlock;
    if (index >= arguments.scanCount || block == 0)
        return;
    arguments.scanOutput[index] += arguments.scanTotals[block - 1];
}
