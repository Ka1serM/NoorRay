#include "Modules/MeshPasses.slang"
#include "Modules/Guiding.slang"
#include "Modules/FloatScan.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void accumulateNormals(uint3 id : SV_DispatchThreadID) {
    addCornerNormals(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void finishNormals(uint3 id : SV_DispatchThreadID) {
    finishNormal(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void backpropagateNormals(uint3 id : SV_DispatchThreadID) {
    backpropagateNormal(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void backpropagateCornerNormals(uint3 id : SV_DispatchThreadID) {
    backpropagateCorners(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void buildEnvironmentRows(uint3 id : SV_DispatchThreadID) {
    buildEnvironmentRow(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void buildEnvironmentMarginal(uint3 id : SV_DispatchThreadID) {
    buildMarginal(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void writePrimaryWeights(uint3 id : SV_DispatchThreadID) {
    writePrimaryWeight(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void writeIndirectWeights(uint3 id : SV_DispatchThreadID) {
    writeIndirectWeight(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void samplePrimaryBoundary(uint3 id : SV_DispatchThreadID) {
    sampleBoundary(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void addScanOffsets(uint3 id : SV_DispatchThreadID) {
    addBlockOffsets(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void initializeOctree(uint3 id : SV_DispatchThreadID) {
    initializeSlice(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void locatePoints(uint3 id : SV_DispatchThreadID) {
    locatePoint(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void splitNodes(uint3 id : SV_DispatchThreadID) {
    splitNode(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void assignPoints(uint3 id : SV_DispatchThreadID) {
    assignPoint(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void classifyChildren(uint3 id : SV_DispatchThreadID) {
    classifyChild(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void compactChildren(uint3 id : SV_DispatchThreadID) {
    compactChild(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void remapPoints(uint3 id : SV_DispatchThreadID) {
    remapPoint(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void flushNodes(uint3 id : SV_DispatchThreadID) {
    flushNode(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void estimateLeafMasses(uint3 id : SV_DispatchThreadID) {
    estimateLeafMass(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void writeLeafWeights(uint3 id : SV_DispatchThreadID) {
    writeLeafWeight(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sampleIndirectBoundary(uint3 id : SV_DispatchThreadID) {
    estimateIndirectBoundary(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gatherGradients(uint3 id : SV_DispatchThreadID) {
    gatherValues(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clampParameters(uint3 id : SV_DispatchThreadID) {
    clampValues(rootArguments<Arguments>(), id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void scanBlocks(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    scanFloatBlock(rootArguments<Arguments>(), group.x, thread);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void renderSamples(uint3 id : SV_DispatchThreadID) {
    renderSample(rootArguments<Arguments>(), id);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void resolveImage(uint3 id : SV_DispatchThreadID) {
    resolvePixel(rootArguments<Arguments>(), id);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeAdjoints(uint3 id : SV_DispatchThreadID) {
    computeAdjoint(rootArguments<Arguments>(), id);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void replaySamples(uint3 id : SV_DispatchThreadID) {
    replaySample(rootArguments<Arguments>(), id);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void traceSeeds(uint3 id : SV_DispatchThreadID) {
    traceSeed(rootArguments<Arguments>(), id);
}
