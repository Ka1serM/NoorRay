import NoorRHI;
import Wavefront.Records;
import Wavefront.Queues;

[shader("compute")]
[numthreads(wavefrontGroupSize, 1, 1)]
void advance(uint thread : SV_GroupIndex) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    advanceQueues(WavefrontFrame(arguments.frame), arguments.parity, arguments.bin, thread);
}
