import SparseVoxelImage;

[shader("compute")]
[numthreads(16, 16, 1)]
void resampleTarget(uint3 id : SV_DispatchThreadID) {
    resampleTargetImage(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void sumRaw(uint3 id : SV_DispatchThreadID) {
    sumRawImage(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void resample(uint3 id : SV_DispatchThreadID) {
    resampleRawImage(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void ssimRows(uint3 id : SV_DispatchThreadID) {
    filterSsimRows(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void ssimColumns(uint3 id : SV_DispatchThreadID) {
    filterSsimColumns(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void ssimGradientRows(uint3 id : SV_DispatchThreadID) {
    filterSsimGradientRows(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void ssimGradientColumns(uint3 id : SV_DispatchThreadID) {
    filterSsimGradientColumns(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void resampleBackward(uint3 id : SV_DispatchThreadID) {
    resampleImageBackward(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void sumGradients(uint3 id : SV_DispatchThreadID) {
    sumRawGradients(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void finishGradients(uint3 id : SV_DispatchThreadID) {
    finishRawGradients(id);
}
