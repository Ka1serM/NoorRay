import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;
import Wavefront.Shadow;
import Wavefront.FilmEvents;

[shader("compute")]
[numthreads(64, 1, 1)]
void shadow(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint count = shadowCount(frame);
    for (uint index = id.x; index < count; index += frame.queues.gridThreads)
        traceShadow<FilmEvents>(frame, arguments.parity, index);
}
