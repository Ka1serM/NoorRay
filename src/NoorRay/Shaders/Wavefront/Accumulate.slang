import NoorRHI;
import Wavefront.Records;
import Common.Math;

//! Cycles' per pixel error: the difference of the mean and the mean of half the samples over the square root of the intensity.
float adaptiveError(float4 all, float4 half, float exposure) {
    if (all.w <= 0.0 || half.w <= 0.0)
        return floatMax;
    const float3 mean = all.xyz / all.w * exposure;
    const float3 difference = abs(mean - half.xyz / half.w * exposure);
    return (difference.x + difference.y + difference.z) / (1e-4 + sqrt(max(mean.x + mean.y + mean.z, 0.0)));
}

//! Per pixel: adds the frame sums to the accumulation (or replaces it without accumulation) and writes the mean to output.
void accumulateFilm(WavefrontFrame frame, uint pixel) {
    const FilmRecord film = frame.film;
    if (pixel >= film.width * film.height)
        return;
    const AtomicPtr<float> sums = film.frame + pixel * 4;
    const float4 value = float4(atomicLoad(sums), atomicLoad(sums + 1), atomicLoad(sums + 2), atomicLoad(sums + 3));
    atomicStore(sums, 0.0);
    atomicStore(sums + 1, 0.0);
    atomicStore(sums + 2, 0.0);
    atomicStore(sums + 3, 0.0);
    const AtomicPtr<float> transparentSum = film.frame + film.width * film.height * 4 + pixel;
    const uint transparent = uint(atomicLoad(transparentSum));
    atomicStore(transparentSum, 0.0);
    float4 accumulated = film.accumulated[pixel];
    uint4 state = film.pixels[pixel];
    if (film.accumulate == 0) {
        if (value.w > 0.0) {
            accumulated = value;
            state.w = transparent;
        }
    } else {
        accumulated += value;
        state.w += transparent;
    }
    const AdaptiveRecord adaptive = frame.adaptive;
    if (adaptive.threshold > 0.0) {
        float4 half = film.accumulate == 0 ? float4(0.0, 0.0, 0.0, 0.0) : adaptive.half[pixel];
        if (adaptive.odd != 0)
            half += value;
        adaptive.half[pixel] = half;
        state.x = asuint(adaptiveError(accumulated, half, film.exposure));
    }
    film.pixels[pixel] = state;
    film.accumulated[pixel] = accumulated;
    const float alpha = saturate(1.0 - float(state.w) / max(accumulated.w, 1.0));
    const float4 mean = accumulated.w > 0.0 ? float4(accumulated.xyz / accumulated.w * film.exposure, alpha) : float4(0.0, 0.0, 0.0, 1.0);
    film.output[pixel] = mean;
    if (film.shared.value != 0)
        film.shared[uint2(pixel % film.width, pixel / film.width)] = mean;
}
