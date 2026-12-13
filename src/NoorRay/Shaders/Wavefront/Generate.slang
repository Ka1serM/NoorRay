import NoorRHI;
import Lights.SgLighting;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.Queues;
import Wavefront.RadianceCache;
import Common.Math;
import Common.Random;
import Common.RayCone;
import Scene.Camera;
import Scene.Motion;
import Wavefront.ShutterProbe;
import Spectral.Wavelengths;

uint2 pixelCoordinate(FilmRecord film, uint pixel) { return uint2(pixel % film.width, pixel / film.width); }

//! A 16x16 ordered dither in [0, 1) that spreads the first sample of a budget below one path per pixel over the frames.
float tileDither(uint2 pixel) {
    const uint x = pixel.x & 15u;
    const uint y = pixel.y & 15u;
    const uint v = x ^ y;
    const uint bits = ((v & 1u) << 7) | ((x & 1u) << 6) | ((v & 2u) << 4) | ((x & 2u) << 3) | ((v & 4u) << 1) | (x & 4u) | ((v & 8u) >> 2) | ((x & 8u) >> 3);
    return (float(bits) + 0.5) / 256.0;
}

//! A pixel takes samples until it has the most, and from the fewest on while the error of a pixel in its 3x3 block is above the threshold, as Cycles.
bool takesAdaptiveSamples(WavefrontFrame frame, uint pixel, float taken) {
    const AdaptiveRecord adaptive = frame.adaptive;
    if (taken >= float(adaptive.maxSamples))
        return false;
    if (taken < float(adaptive.minSamples))
        return true;
    const FilmRecord film = frame.film;
    const int2 centre = int2(pixelCoordinate(film, pixel));
    const int2 last = int2(film.width, film.height) - 1;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            const int2 neighbour = clamp(centre + int2(x, y), int2(0, 0), last);
            if (asfloat(film.pixels[neighbour.y * film.width + neighbour.x].x) >= adaptive.threshold)
                return true;
        }
    return false;
}

//! The extra samples of a pixel that the last frame did not see; with them the denoiser, which has no history there, starts from less noise.
static const uint disocclusionSamples = 3u;

//! Whether the point of a pixel at its last depth falls outside the film of the last camera, as at the borders that a moving view uncovers.
bool isUncovered(WavefrontFrame frame, CameraRecord before, uint pixel) {
    const FilmRecord film = frame.film;
    const CameraRecord camera = frame.camera[0];
    const float depth = film.normalDepth[pixel].w;
    const CameraRay ray = generateCameraRay(camera, (float2(pixelCoordinate(film, pixel)) + 0.5) / float2(film.width, film.height), float2(0.5, 0.5), 550.0);
    const float3 world = ray.origin + ray.direction * (depth > 0.0 ? depth : 1e5);
    float2 last;
    if (!projectToFilm(before, before.worldToCamera, world, last))
        return true;
    return any(last < 0.0) || any(last >= 1.0);
}

//! Per pixel: spreads the path budget over the pixels that take samples, turns its share into whole samples with a carried credit, and lists them.
void buildSampleList(WavefrontFrame frame, uint pixel) {
    const FilmRecord film = frame.film;
    if (pixel >= film.width * film.height)
        return;
    const ShutterGuide shutter = keepShutterGuide(frame, pixel);
    uint4 state = film.pixels[pixel];
    //! An accumulation numbers its samples from zero, with a fresh dithered credit, so that it draws the same samples as every other of its seed.
    if (frame.options.z != 0)
        state.yz = uint2(0u, 0u);
    float rate = frame.limits.y / float(film.width * film.height);
    uint most = 16u;
    const AdaptiveRecord adaptive = frame.adaptive;
    if (adaptive.threshold > 0.0) {
        if (film.accumulate != 0) {
            const float taken = film.accumulated[pixel].w;
            if (!takesAdaptiveSamples(frame, pixel, taken))
                return;
            rate = frame.limits.y / float(max(atomicLoad(adaptive.lastActive), 1u));
            most = min(most, uint(float(adaptive.maxSamples) - taken));
        }
        atomicAdd(adaptive.active, 1u);
    }
    float credit = state.z == 0 && asfloat(state.y) == 0.0 ? tileDither(pixelCoordinate(film, pixel)) : asfloat(state.y);
    credit += rate;
    uint count = min(uint(floor(credit)), most);
    credit -= float(count);
    const uint extraLimit = frame.lighting.y;
    if (count != 0 && extraLimit != 0 && film.accumulate == 0 && isUncovered(frame, frame.previousCamera[0], pixel))
        if (atomicAdd(frame.queues.counters + counterExtra, disocclusionSamples) + disocclusionSamples <= extraLimit)
            count += disocclusionSamples;
    if (count != 0 && extraLimit != 0 && shutter.change > 0.0)
        if (atomicAdd(frame.queues.counters + counterExtra, streakSamples) + streakSamples <= extraLimit)
            count += streakSamples;
    state.y = asuint(min(credit, 1.0));
    if (count != 0) {
        const uint first = atomicAdd(frame.queues.counters + counterSamples, count);
        for (uint j = 0; j < count; ++j)
            if (first + j < frame.queues.sampleCapacity)
                frame.queues.samples[first + j] = uint2(pixel | (j == 0 ? 0x80000000u : 0u), state.z + j);
        state.z += count;
    }
    film.pixels[pixel] = state;
}

//! Starts a camera path in a pool slot. Returns false when the camera produced no ray; the sample then counts as black.
bool spawnPath(WavefrontFrame frame, CameraRecord camera, uint slot, uint2 entry) {
    const FilmRecord film = frame.film;
    const SceneRecord scene = SceneRecord(frame.scene);
    PathState path;
    path.pixel = entry.x & 0x7fffffffu;
    path.sampleIndex = entry.y;
    const bool primarySample = (entry.x & 0x80000000u) != 0;
    const bool rasterized = primarySample && frame.raster.enabled != 0;
    path.flags = pathFlagDelta | (primarySample ? pathFlagPrimarySample : 0u) | (rasterized ? pathFlagRasterPrimary : 0u) |
                 (frame.raster.rgb != 0 ? pathFlagRgb : 0u);
    path.radiance = float3(0.0, 0.0, 0.0);
    path.diffuseFraction = 1.0;
    path.setReceiver(mediumReceiver());
    SobolSampler cameraSampler = pathSampler(frame, path, patternCamera);
    const float4 u = cameraSampler.next4();
    SobolSampler wavelengthSampler = pathSampler(frame, path, patternWavelength);
    const float hero = wavelengthSampler.next();
    path.hero = packHero(hero);
    const Wavelengths wavelengths = pathWavelengths(scene, path);
    const uint2 coordinate = pixelCoordinate(film, path.pixel);
    const float2 jitter = cameraFilmOffset(frame, path, u.xy);
    const float2 filmPosition = (float2(coordinate) + jitter) / float2(film.width, film.height);
    const CameraRay ray = generateCameraRay(movedCamera(scene, camera, pathTime(frame, path)), filmPosition, u.zw, wavelengths.lambda.x);
    path.origin = ray.origin;
    path.direction = ray.direction;
    path.cone = cameraRayCone(camera);
    path.previousPdf = 0.0;
    path.throughput = float4(ray.weight, ray.weight, ray.weight, ray.weight);
    if (ray.dispersive)
        path.setFlag(pathFlagSecondaryTerminated, true);
    if (!ray.valid || ray.weight <= 0.0) {
        finishPath(film, path);
        path.flags |= pathDepthMask;
        storePath(frame.pool, slot, path);
        return false;
    }
    if (primarySample && isRadianceCacheUpdatePixel(frame.cache, coordinate, frame.cache.frameIndex)) {
        path.setFlag(pathFlagCacheUpdate, true);
        beginRadianceCacheUpdate(frame.cache, slot);
    }
    storePath(frame.pool, slot, path);
    frame.pool.lightPath[slot] = uint2(0u, 0u);
    frame.pool.minRayPdf[slot] = floatMax;
    return true;
}


//! Fills the first slots of the pool; a camera sample without a ray stays in the queue as a dead path that Extend frees.
void generatePath(WavefrontFrame frame, uint index) {
    spawnPath(frame, frame.camera[0], index, frame.queues.samples[index]);
    frame.queues.active0[index] = index;
}

//! Refills ended slots with the next samples of the list, into the queue of the next iteration.
void regeneratePath(WavefrontFrame frame, uint parity, uint index) {
    const uint slot = frame.queues.free[index];
    const uint available = min(atomicLoad(frame.queues.counters + counterSamples), frame.queues.sampleCapacity);
    const CameraRecord camera = frame.camera[0];
    for (uint attempt = 0; attempt < 8; ++attempt) {
        const uint sample = atomicAdd(frame.queues.counters + counterSampleCursor, 1u);
        if (sample >= available)
            return;
        if (spawnPath(frame, camera, slot, frame.queues.samples[sample])) {
            pushActive(frame, parity, slot);
            return;
        }
    }
}

//! At the end of the frame: paths still in flight write what they have gathered.
void finishInFlightPath(WavefrontFrame frame, uint parity, uint index) {
    const uint slot = activeQueue(frame.queues, parity)[index];
    const PathState path = loadPath(frame.pool, slot);
    if (!isDeadPath(path))
        finishPath(frame.film, path);
}
