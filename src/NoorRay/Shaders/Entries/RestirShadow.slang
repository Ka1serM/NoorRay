import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;
import Wavefront.Shadow;
import Restir.Candidates;

[shader("compute")]
[numthreads(64, 1, 1)]
void restirShadow(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint count = shadowCount(frame);
    for (uint index = id.x; index < count; index += frame.queues.gridThreads)
        traceShadow<RestirEvents>(frame, arguments.parity, index);
}
