import NoorRHI;
import SceneRecords;
import Common.Math;
#include "NoorRay/Shaders/Materials/GraphBakeRecords.h"

//! One thread averages the texels of its cell as the environment lookup reads them, so that the pyramid weighs what the paths see.
[shader("compute")]
[numthreads(environmentCellGroupSize, 1, 1)]
void environmentCells(uint3 thread : SV_DispatchThreadID) {
    const EnvironmentCellArguments arguments = rootArguments<EnvironmentCellArguments>();
    if (thread.x >= arguments.columns * arguments.rows)
        return;
    TextureHandle texture;
    texture.value = arguments.texture;
    SamplerHandle sampler;
    sampler.value = arguments.sampler;
    const uint2 cell = uint2(thread.x % arguments.columns, thread.x / arguments.columns);
    const uint2 size = uint2(arguments.width, arguments.height);
    const uint2 cells = uint2(arguments.columns, arguments.rows);
    const uint2 begin = min(cell * size / cells, size - 1);
    const uint2 end = max((cell + 1) * size / cells, begin + 1);
    float sum = 0.0;
    for (uint y = begin.y; y < end.y; ++y)
        for (uint x = begin.x; x < end.x; ++x)
            sum += luminance(max(texture.SampleLevel(sampler, (float2(x, y) + 0.5) / float2(size), 0.0).xyz, 0.0));
    const uint2 extent = end - begin;
    const float sinTheta = sin(pi * (float(cell.y) + 0.5) / float(arguments.rows));
    arguments.cells[thread.x] = sum / float(extent.x * extent.y) * sinTheta;
}
