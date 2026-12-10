#include "MeshKernels.slang"
[shader("compute")][numthreads(256, 1, 1)] void clear(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    clearAccumulators(arguments, id.x);
}

    [shader("compute")][numthreads(256, 1, 1)] void projectVertices(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.vertexCount)
        return;
    projectVertex(arguments, id.x);
}

[shader("compute")][numthreads(256, 1, 1)] void accumulateNormals(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.triangleCount)
        return;
    accumulateFace(arguments, id.x);
}

    [shader("compute")][numthreads(256, 1, 1)] void finishNormals(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.vertexCount)
        return;
    finishVertex(arguments, id.x);
}

[shader("compute")][numthreads(256, 1, 1)] void buildMips(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    buildMipTexel(arguments, id.x);
}

    [shader("vertex")] RasterVaryings rasterVertex(uint index : SV_VertexID) {
    return rasterizeCorner(rootArguments<Arguments>(), index);
}

[shader("fragment")] float2 rasterFragment(RasterVaryings input) : SV_Target0 {
    if (isPeeled(rootArguments<Arguments>(), input.position))
        discard;
    return getRasterOutput(input);
}

[shader("compute")][numthreads(8, 8, 1)] void resolve(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (!isInside(arguments, id.xy))
        return;
    resolveLayer(arguments, id.xy);
}

    [shader("compute")][numthreads(8, 8, 1)] void shadePixels(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (!isInside(arguments, id.xy))
        return;
    shadeLayer(arguments, id.xy);
}

[shader("compute")][numthreads(8, 8, 1)] void composite(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (!isInside(arguments, id.xy))
        return;
    compositeLayer(arguments, id.xy);
}

    [shader("compute")][numthreads(8, 8, 1)] void antialias(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (!isInside(arguments, id.xy))
        return;
    antialiasLayer(arguments, id.xy);
}

[shader("compute")][numthreads(8, 8, 1)] void finish(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (!isInside(arguments, id.xy))
        return;
    finishImage(arguments, id.xy);
}

    [shader("compute")][numthreads(8, 8, 1)] void startBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (!isInside(arguments, id.xy))
        return;
    startPixelBackward(arguments, id.xy);
}

[shader("compute")][numthreads(8, 8, 1)] void antialiasBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (!isInside(arguments, id.xy))
        return;
    antialiasLayerBackward(arguments, id.xy);
}

    [shader("compute")][numthreads(8, 8, 1)] void compositeBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (!isInside(arguments, id.xy))
        return;
    compositeLayerBackward(arguments, id.xy);
}

[shader("compute")][numthreads(8, 8, 1)] void shadeBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (!isInside(arguments, id.xy))
        return;
    shadeLayerBackward(arguments, id.xy);
}

    [shader("compute")][numthreads(256, 1, 1)] void tangentBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.vertexCount)
        return;
    tangentVertexBackward(arguments, id.x);
}

[shader("compute")][numthreads(256, 1, 1)] void normalBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.vertexCount)
        return;
    normalVertexBackward(arguments, id.x);
}

    [shader("compute")][numthreads(256, 1, 1)] void faceBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.triangleCount)
        return;
    faceTriangleBackward(arguments, id.x);
}

[shader("compute")][numthreads(256, 1, 1)] void spreadMips(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    spreadMipGradient(arguments, id.x);
}

    [shader("compute")][numthreads(256, 1, 1)] void accumulateLaplacian(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.triangleCount)
        return;
    accumulateLaplace(arguments, id.x);
}

[shader("compute")][numthreads(256, 1, 1)] void laplacianBackward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.triangleCount)
        return;
    laplaceBackward(arguments, id.x);
}

    [shader("compute")][numthreads(256, 1, 1)] void gatherGradients(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    gatherVertex(arguments, id.x);
}

[shader("compute")][numthreads(256, 1, 1)] void gatherTexelGradients(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    gatherTexel(arguments, id.x);
}

    [shader("compute")][numthreads(256, 1, 1)] void clampMaterials(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    clampMaterial(arguments, id.x);
}
