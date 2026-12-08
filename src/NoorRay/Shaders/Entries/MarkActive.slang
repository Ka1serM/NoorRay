import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;

[shader("compute")]
[numthreads(64, 1, 1)]
void markActive(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint count = activeCount(frame);
    for (uint index = id.x; index < count; index += frame.queues.gridThreads)
        markActive(frame, arguments.parity, index);
}
