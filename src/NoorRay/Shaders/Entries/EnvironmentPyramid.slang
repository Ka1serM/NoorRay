import NoorRHI;
import SceneRecords;
#include "NoorRay/Shaders/Materials/GraphBakeRecords.h"

//! The sums add in the order that sampleEnvironment adds them, so that its choices multiply to the cell over the total.
[shader("compute")]
[numthreads(environmentCellGroupSize, 1, 1)]
void environmentPyramid(uint3 thread : SV_DispatchThreadID) {
    const EnvironmentPyramidArguments arguments = rootArguments<EnvironmentPyramidArguments>();
    if (thread.x >= arguments.columns * arguments.rows)
        return;
    const uint2 cell = uint2(thread.x % arguments.columns, thread.x / arguments.columns);
    const uint2 first = cell * 2;
    const uint x1 = min(first.x + 1, arguments.sourceColumns - 1);
    const uint y1 = min(first.y + 1, arguments.sourceRows - 1);
    const float a = arguments.source[first.y * arguments.sourceColumns + first.x];
    const float b = x1 != first.x ? arguments.source[first.y * arguments.sourceColumns + x1] : 0.0;
    const float c = y1 != first.y ? arguments.source[y1 * arguments.sourceColumns + first.x] : 0.0;
    const float d = x1 != first.x && y1 != first.y ? arguments.source[y1 * arguments.sourceColumns + x1] : 0.0;
    arguments.target[thread.x] = (a + c) + (b + d);
}
