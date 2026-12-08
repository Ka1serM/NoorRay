import NoorRHI;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.Queues;
import Wavefront.Shade;
import Restir.Candidates;

//! Runs in the slot order of the active queue, not in the order of the bins, so that neighbouring threads read neighbouring slots of the pool.
[shader("compute")]
[numthreads(64, 1, 1)]
void restirShadeSurface(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint count = activeCount(frame);
    const Ptr<uint> queue = activeQueue(frame.queues, arguments.parity);
    for (uint index = id.x; index < count; index += frame.queues.gridThreads) {
        const uint slot = queue[index];
        if (isSurfaceBin(frame.queues, frame.pool.pathBin[slot]))
            shadeSurfacePath<RestirEvents>(frame, arguments.parity, slot);
    }
}
