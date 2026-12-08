import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;

[shader("compute")]
[numthreads(64, 1, 1)]
void orderActive(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    if (id.x < frame.pool.capacity)
        orderActive(frame, arguments.parity, id.x);
}
