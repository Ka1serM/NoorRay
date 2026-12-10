import SparseVoxelRaster;

[shader("compute")]
[numthreads(256, 1, 1)]
void prepare(uint3 id : SV_DispatchThreadID) {
    prepareVoxels(id);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void countInstances() {
    countVoxelInstances();
}

[shader("compute")]
[numthreads(256, 1, 1)]
void duplicate(uint3 id : SV_DispatchThreadID) {
    duplicateVoxels(id);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clearRanges(uint3 id : SV_DispatchThreadID) {
    clearTileRanges(id);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void identifyRanges(uint3 id : SV_DispatchThreadID) {
    identifyTileRanges(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void rasterize(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint thread : SV_GroupIndex) {
    rasterizeTiles(group, local, thread);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void rasterizeBackward(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint thread : SV_GroupIndex) {
    rasterizeTilesBackward(group, local, thread);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void scatterGradients(uint3 id : SV_DispatchThreadID) {
    scatterVoxelGradients(id);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void totalVariation(uint3 id : SV_DispatchThreadID) {
    addVariationGradients(id);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void mergeStatistics(uint3 id : SV_DispatchThreadID) {
    mergeVoxelStatistics(id);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void measureSampleRates(uint3 id : SV_DispatchThreadID) {
    measureVoxelSampleRates(id);
}
