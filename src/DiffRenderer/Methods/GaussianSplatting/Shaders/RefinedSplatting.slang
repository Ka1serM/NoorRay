import TileRendering;

export static const bool refined = true;
export static const bool faster = false;

[shader("compute")]
[numthreads(256, 1, 1)]
void preprocess(uint3 id : SV_DispatchThreadID) {
    preprocessGaussians(id);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gatherTiles(uint3 id : SV_DispatchThreadID) {
    gatherSortedTiles(id);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void countInstances() {
    countTileInstances();
}

[shader("compute")]
[numthreads(256, 1, 1)]
void duplicateKeys(uint3 id : SV_DispatchThreadID) {
    duplicateTileKeys(id);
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
[numthreads(8, 8, 1)]
void blend(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint thread : SV_GroupIndex) {
    blendTiles(group, local, thread);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void blendBackward(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint thread : SV_GroupIndex) {
    blendTilesBackward(group, local, thread);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void preprocessBackward(uint3 id : SV_DispatchThreadID) {
    preprocessGaussiansBackward(id);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void begin() {
    beginFrame();
}

[shader("compute")]
[numthreads(16, 16, 1)]
void expose(uint3 id : SV_DispatchThreadID) {
    applyExposure(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void normalLoss(uint3 id : SV_DispatchThreadID) {
    writeNormalGradient(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void exposeBackward(uint3 id : SV_DispatchThreadID) {
    exposureBackward(id);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void finish() {
    finishFrame();
}
