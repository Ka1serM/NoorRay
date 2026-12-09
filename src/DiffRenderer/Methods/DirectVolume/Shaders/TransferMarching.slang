#include "TransferMarching.h"
#include "TransferVolume.slang"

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
