import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;
import Wavefront.Direct;

[shader("compute")]
[numthreads(64, 1, 1)]
void binEmission(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint count = shadowCount(frame);
    for (uint index = id.x; index < count; index += frame.queues.gridThreads)
        binEmissionLight(frame, arguments.parity, index);
}
