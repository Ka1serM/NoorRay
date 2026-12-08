import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;
import Wavefront.ShadeMedium;

[shader("compute")]
[numthreads(64, 1, 1)]
void shadeMedium(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint count = binnedCount(frame, arguments.bin);
    for (uint index = id.x; index < count; index += frame.queues.gridThreads)
        shadeMediumPath(frame, arguments.parity, arguments.bin, binnedSlot(frame, arguments.bin, index));
}
