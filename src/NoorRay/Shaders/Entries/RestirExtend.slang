import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;
import Wavefront.Extend;
import Restir.Candidates;

[shader("compute")]
[numthreads(64, 1, 1)]
void restirExtend(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint count = activeCount(frame);
    for (uint index = id.x; index < count; index += frame.queues.gridThreads)
        extendPath<RestirEvents>(frame, arguments.parity, index);
}
