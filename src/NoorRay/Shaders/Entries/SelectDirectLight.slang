import NoorRHI;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.Queues;
import Wavefront.Shade;

[shader("compute")]
[numthreads(64, 1, 1)]
void selectDirectLight(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint count = activeCount(frame);
    const Ptr<uint> queue = activeQueue(frame.queues, arguments.parity);
    for (uint index = id.x; index < count; index += frame.queues.gridThreads)
        selectDirectLightPath(frame, queue[index]);
}
