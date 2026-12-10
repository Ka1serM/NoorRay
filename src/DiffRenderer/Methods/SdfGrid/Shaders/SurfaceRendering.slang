#include "Redistancing.slang"
#include "SurfaceGradients.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void render(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.width || id.y >= arguments.height)
        return;
    renderPixel(arguments, id.xy);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void backward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.width || id.y >= arguments.height)
        return;
    backwardPixel(arguments, id.xy);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void regularize(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint index = id.x; index < arguments.grid.size.w; index += arguments.threads)
        addLaplacianGradient(arguments, index);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void initializeSweep(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint word = id.x; word < arguments.count; word += arguments.threads)
        initializeDistances(arguments, word);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sweep(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads)
        sweepNode(arguments, index);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void redistance(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint index = id.x; index < arguments.grid.size.w; index += arguments.threads)
        applyDistance(arguments, index);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void accumulateMarginal(uint3 id : SV_DispatchThreadID) {
    accumulateEnvironmentMarginal(rootArguments<Arguments>());
}

[shader("compute")]
[numthreads(64, 1, 1)]
void accumulateRows(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x < arguments.environmentHeight)
        accumulateEnvironmentRow(arguments, id.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clear(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads)
        arguments.values[index] = 0.0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clampUnit(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads)
        arguments.values[index] = clamp(arguments.values[index], 0.0, 1.0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clampPositive(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads)
        arguments.values[index] = max(arguments.values[index], 0.0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void resample(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    for (uint index = id.x; index < arguments.grid.size.w; index += arguments.threads)
        resampleNode(arguments, index);
}
