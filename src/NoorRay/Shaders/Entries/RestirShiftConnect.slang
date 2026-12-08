import NoorRHI;
import Wavefront.Records;
import Restir.Shift;

//! The jobs of one round of the spatial shifts, from bin on: one per pixel, at most one pool of slots.
[shader("compute")]
[numthreads(64, 1, 1)]
void restirShiftConnect(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint jobs = frame.film.width * frame.film.height;
    const uint count = min(frame.pool.capacity, jobs - min(arguments.bin & restirJobMask, jobs));
    for (uint slot = id.x; slot < count; slot += frame.queues.gridThreads)
        shiftConnect(frame, arguments.parity, arguments.bin, slot);
}
