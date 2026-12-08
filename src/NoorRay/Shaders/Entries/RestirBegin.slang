import NoorRHI;
import Wavefront.Records;
import Restir.Candidates;

[shader("compute")]
[numthreads(64, 1, 1)]
void restirBegin(uint3 id : SV_DispatchThreadID) {
    const WavefrontArguments arguments = rootArguments<WavefrontArguments>();
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const uint pixels = frame.film.width * frame.film.height;
    for (uint pixel = id.x; pixel < pixels; pixel += frame.queues.gridThreads)
        beginRestirPixel(frame, pixel);
}
