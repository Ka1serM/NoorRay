import SparseVoxelTopology;

[shader("compute")]
[numthreads(256, 1, 1)]
void fill(uint3 id : SV_DispatchThreadID) {
    fillValues(id);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cornerKeys(uint3 id : SV_DispatchThreadID) {
    writeCornerKeys(id);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void markUnique(uint3 id : SV_DispatchThreadID) {
    markUniqueKeys(id);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void countUnique() {
    countUniqueKeys();
}

[shader("compute")]
[numthreads(256, 1, 1)]
void linkCorners(uint3 id : SV_DispatchThreadID) {
    linkGridCorners(id);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gatherCorners(uint3 id : SV_DispatchThreadID) {
    gatherCornerValues(id);
}
