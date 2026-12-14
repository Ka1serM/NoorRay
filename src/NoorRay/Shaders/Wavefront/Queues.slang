import NoorRHI;
import Wavefront.Records;
import Wavefront.PathState;
import Scene.SceneSurface;

//! The work counts of the grid stages. Every stage dispatches the same fixed grid, whose threads stride over its count.
uint activeCount(WavefrontFrame frame) { return atomicLoad(frame.queues.counters + counterActive); }
uint shadowCount(WavefrontFrame frame) { return atomicLoad(frame.queues.counters + counterShadow); }
uint regenerateCount(WavefrontFrame frame) { return frame.options.w != 0 ? atomicLoad(frame.queues.counters + counterFree) : 0u; }
uint binSourceCount(WavefrontFrame frame, uint source) {
    if ((source & advanceSourceEmission) != 0)
        return shadowCount(frame);
    return activeCount(frame);
}
uint binnedCount(WavefrontFrame frame, uint bin) { return atomicLoad(frame.queues.binCounts + bin); }

//! The surface bins lie one after another in shade, so the shade kernels read them as one range from the first surface bin on.
uint surfaceStart(WavefrontFrame frame) { return atomicLoad(frame.queues.binCursors + fixedMaterialBin) - binnedCount(frame, fixedMaterialBin); }
uint surfaceCount(WavefrontFrame frame) { return atomicLoad(frame.queues.binCursors + (frame.queues.binCount - 1)) - surfaceStart(frame); }
uint surfaceSlot(WavefrontFrame frame, uint start, uint index) { return frame.queues.shade[start + index]; }

bool isSurfaceBin(QueueRecord queues, uint bin) { return bin >= fixedMaterialBin && bin < queues.binCount; }

//! The bin of a surface hit: the bin of the material program of its triangle.
uint surfaceBin(SceneRecord scene, uint instance, uint primitive) {
    const MaterialRecord material = scene.materials[triangleMaterial(scene, instance, primitive)];
    return (material.flags & materialFlagGraph) != 0 ? firstGraphBin + material.graph.x : fixedMaterialBin;
}

//! The slot of the index-th path of a bin, after sortIntoBin; index is below binnedCount.
uint binnedSlot(WavefrontFrame frame, uint bin, uint index) {
    const QueueRecord queues = frame.queues;
    return queues.shade[atomicLoad(queues.binCursors + bin) - atomicLoad(queues.binCounts + bin) + index];
}

//! The groups of a grid stage over count; a full grid strides over the rest.
void writeGridDispatch(QueueRecord queues, uint slot, uint count) {
    queues.gridDispatch[slot * 3] = min((count + wavefrontGroupSize - 1) / wavefrontGroupSize, queues.gridThreads / wavefrontGroupSize);
    queues.gridDispatch[slot * 3 + 1] = 1u;
    queues.gridDispatch[slot * 3 + 2] = 1u;
}

void swapActiveQueue(WavefrontFrame frame) {
    const QueueRecord queues = frame.queues;
    const AtomicPtr<uint> counters = queues.counters;
    const uint active = atomicLoad(counters + counterNextActive);
    atomicStore(counters + counterActive, active);
    atomicStore(counters + counterNextActive, 0u);
    atomicStore(counters + counterFree, 0u);
    writeGridDispatch(queues, gridActive, active);
}

uint binKey(QueueRecord queues, uint bin, uint slot) { return bin * queues.binPartitions + (slot >> queues.binPartitionShift); }

//! Sizes the bins: a thread takes and clears the counts of the partitions of one bin, a scan over the group gives the bin starts in chunks of the
//! group, and the thread writes the start of each key. The unrolled loop issues every atomic before it waits for one.
void sizeBins(WavefrontFrame frame, uint thread, uint chunks, uint source) {
    const QueueRecord queues = frame.queues;
    uint offset = 0;
    for (uint chunk = 0; chunk < chunks; ++chunk) {
        const uint bin = chunk * wavefrontGroupSize + thread;
        const bool owns = bin < queues.binCount;
        const uint first = owns ? bin * queues.binPartitions : 0u;
        const uint partitions = owns ? queues.binPartitions : 0u;
        uint counts[maxBinPartitions];
        [ForceUnroll]
        for (uint partition = 0; partition < maxBinPartitions; ++partition)
            counts[partition] = partition < partitions ? atomicExchange(queues.binKeyCounts + (first + partition), 0u) : 0u;
        uint count = 0;
        [ForceUnroll]
        for (uint partition = 0; partition < maxBinPartitions; ++partition)
            count += counts[partition];
        const uint end = offset + scanGroup(thread, count);
        if (owns) {
            uint start = end - count;
            [ForceUnroll]
            for (uint partition = 0; partition < maxBinPartitions; ++partition) {
                if (partition < partitions)
                    queues.binKeyStarts[first + partition] = start;
                start += counts[partition];
            }
            atomicStore(queues.binCounts + bin, count);
            atomicStore(queues.binCursors + bin, end);
            queues.binDispatch[bin * 3] = (count + wavefrontGroupSize - 1) / wavefrontGroupSize;
            queues.binDispatch[bin * 3 + 1] = 1u;
            queues.binDispatch[bin * 3 + 2] = 1u;
        }
        if (bin == fixedMaterialBin)
            groupValues[0] = end - count;
        if (bin == mediumBin)
            groupValues[1] = count;
        offset += groupScan[wavefrontGroupSize - 1];
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread != 0)
        return;
    writeGridDispatch(queues, gridSurface, offset - groupValues[0]);
    writeGridDispatch(queues, gridMedium, groupValues[1]);
    writeGridDispatch(queues, gridBinned, offset);
    writeGridDispatch(queues, gridBinSource, binSourceCount(frame, source));
}

//! One group: the bookkeeping between two wavefront stages, see advance*. The bins phase scans with the whole group, the other phases run on the first thread.
void advanceQueues(WavefrontFrame frame, uint parity, uint phaseAndSource, uint thread) {
    const QueueRecord queues = frame.queues;
    const AtomicPtr<uint> counters = queues.counters;
    const uint shared = shareGroupUniform(thread, (phaseAndSource & 0xffu) | ((queues.binCount + wavefrontGroupSize - 1) / wavefrontGroupSize) << 8);
    const uint phase = shared & 0xffu;
    if (phase == advanceBins)
        sizeBins(frame, thread, shared >> 8, phaseAndSource);
    else if (phase == advanceReset)
        for (uint key = thread; key < queues.binCount * queues.binPartitions; key += wavefrontGroupSize)
            atomicStore(queues.binKeyCounts + key, 0u);
    if (thread != 0)
        return;
    switch (phase) {
    case advanceReset:
        for (uint index = 0; index < counterCount; ++index)
            atomicStore(counters + index, 0u);
        break;
    case advanceGenerate: {
        const uint count = min(atomicLoad(counters + counterSamples), frame.pool.capacity);
        atomicStore(counters + counterActive, count);
        atomicStore(counters + counterSampleCursor, count);
        writeGridDispatch(queues, gridActive, count);
        break;
    }
    case advanceShadow:
        atomicStore(queues.counters + counterNextShadow, 0u);
        writeGridDispatch(queues, gridShadow, shadowCount(frame));
        break;
    case advanceRegenerate:
        atomicStore(counters + counterShadow, 0u);
        writeGridDispatch(queues, gridFree, regenerateCount(frame));
        break;
    case advanceSwap:
        swapActiveQueue(frame);
        break;
    default:
        break;
    }
    if ((phaseAndSource & advanceThenRegenerate) != 0)
        writeGridDispatch(queues, gridFree, regenerateCount(frame));
    if ((phaseAndSource & advanceThenSwap) != 0)
        swapActiveQueue(frame);
}

groupshared uint groupScan[wavefrontGroupSize];
groupshared uint groupValues[2];
groupshared uint groupUniform;

//! WGSL accepts a barrier only in uniform control flow, and values from read-write buffers and groupshared memory are not uniform there.
uint shareGroupUniform(uint thread, uint value) {
    if (thread == 0)
        groupUniform = value;
    GroupMemoryBarrierWithGroupSync();
    return workgroupUniformLoad(groupUniform);
}

//! The inclusive sum of value over the threads up to thread, in groupScan; the last entry holds the group total until the next barrier. Every lane
//! of the group must call it in uniform control flow.
uint scanGroup(uint thread, uint value) {
    groupScan[thread] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 1; step < wavefrontGroupSize; step <<= 1) {
        const uint sum = groupScan[thread] + (thread >= step ? groupScan[thread - step] : 0u);
        GroupMemoryBarrierWithGroupSync();
        groupScan[thread] = sum;
        GroupMemoryBarrierWithGroupSync();
    }
    return groupScan[thread];
}

//! Copies each binned path into the range of its bin key at the rank that pushBin took, so that one shade kernel reads one contiguous range.
void sortIntoBin(WavefrontFrame frame, uint parity, uint source, uint index) {
    const QueueRecord queues = frame.queues;
    const uint slot = (source & advanceSourceEmission) != 0 ? shadowQueue(queues, parity)[index] : activeQueue(queues, parity)[index];
    const uint bin = frame.pool.pathBin[slot];
    if (bin >= queues.binCount)
        return;
    queues.shade[queues.binKeyStarts[binKey(queues, bin, slot)] + queues.binRanks[slot]] = slot;
}

void pushBin(WavefrontFrame frame, uint slot, uint bin) {
    frame.pool.pathBin[slot] = bin;
    if (bin < frame.queues.binCount)
        frame.queues.binRanks[slot] = appendKeyed(frame.queues.binKeyCounts, binKey(frame.queues, bin, slot));
}

void pushFree(WavefrontFrame frame, uint slot) {
    const uint index = appendIndex(frame.queues.counters + counterFree);
    frame.queues.free[index] = slot;
}
