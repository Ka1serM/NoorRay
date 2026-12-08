import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;
import Raster.Shade;

[shader("compute")]
[numthreads(64, 1, 1)]
void shadeRaster(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint start = surfaceStart(frame);
    const uint count = surfaceCount(frame);
    for (uint index = id.x; index < count; index += frame.queues.gridThreads)
        shadeRasterPath(frame, arguments.parity, surfaceSlot(frame, start, index));
}
