import NoorRHI;
import Lights.SgLighting;
import Lights.Lights;
import Lights.Environment;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.Queues;
import Wavefront.Direct;
import Wavefront.Extend;
import Wavefront.Shadow;
import Wavefront.SurfaceShading;
import Bsdf.Principled;
import Common.Math;
import Common.Random;
import Common.Sampling;
import Common.RayCone;
import Common.LinkConstants;
import Materials.Closure;
import Materials.Material;
import Materials.Graph;
import Scene.Camera;
import Scene.SceneSurface;
import Spectral.Wavelengths;
import Wavefront.Media;
import Restir.Candidates;

//! The visibility ray of the slot ends the shift once it arrives, with the integrand and the Jacobian in the throughput; the flags go in the w of the
//! state of a shift slot.
static const uint restirShiftArrives = 4u;
//! The visibility ray of the slot found an occluder; the shift has failed.
static const uint restirShiftOccluded = 8u;

//! Whether the primary vertices of two pixels are alike, as the neighbor test of ReSTIR PT: both miss, or the normals and the distances are close.
bool similarPrimaries(float4 central, float4 other) {
    if (central.y < restirPrimaryMiss || other.y < restirPrimaryMiss)
        return false;
    if (central.y < 0.0 || other.y < 0.0)
        return central.y < 0.0 && other.y < 0.0;
    return dot(unpackOctahedral(asuint(central.x)), unpackOctahedral(asuint(other.x))) > 0.9 && abs(other.y - central.y) < 0.1 * min(central.y, other.y);
}

//! The pixel that a pixel pairs with in a try of a step, or invalidIndex outside the film: the pixels pair up within square blocks of the radius by
//! an exclusive or of their coordinates with a random mask per block, so that each pixel is the partner of its partner; the grid of the blocks moves
//! with each try.
uint pairPartner(WavefrontFrame frame, uint pixel, uint step, uint attempt) {
    const FilmRecord film = frame.film;
    const RestirRecord restir = frame.restir;
    const uint size = 2u << firstbithigh(uint(restir.radius));
    const uint stepSeed = hashCombine(hashCombine(hashCombine(restir.seed, 0x5a71a1u), step), attempt);
    const uint2 offset = uint2(stepSeed, hashCombine(stepSeed, 1u)) & (size - 1u);
    const uint2 moved = uint2(pixel % film.width, pixel / film.width) + offset;
    const uint blockSeed = hashCombine(hashCombine(stepSeed, moved.x / size), moved.y / size);
    uint2 mask = uint2(blockSeed, hashCombine(blockSeed, 2u)) & (size - 1u);
    if (all(mask == 0u))
        mask.x = 1u;
    const int2 coordinate = int2(moved ^ mask) - int2(offset);
    if (any(coordinate < 0) || coordinate.x >= int(film.width) || coordinate.y >= int(film.height))
        return invalidIndex;
    return uint(coordinate.y) * film.width + uint(coordinate.x);
}

bool pairsAlike(WavefrontFrame frame, uint pixel, uint other) {
    return other != invalidIndex && similarPrimaries(frame.restir.primaries[pixel], frame.restir.primaries[other]);
}

//! Whether a pixel pairs in the first try: its partner is alike.
bool pairsFirst(WavefrontFrame frame, uint pixel, uint step) { return pairsAlike(frame, pixel, pairPartner(frame, pixel, step, 0u)); }

//! Whether a pixel pairs in the second try: its partner is alike and neither of them paired in the first try.
bool pairsSecond(WavefrontFrame frame, uint pixel, uint step) {
    const uint other = pairPartner(frame, pixel, step, 1u);
    return pairsAlike(frame, pixel, other) && !pairsFirst(frame, pixel, step) && !pairsFirst(frame, other, step);
}

//! The neighbor of a pixel in a step of the spatial pass, or invalidIndex: the partner of the first try in which both are alike and neither paired
//! before. A pair forms in the same try for both of its pixels, so each pixel is the neighbor of its neighbor and one shift serves both.
uint spatialNeighbor(WavefrontFrame frame, uint pixel, uint step) {
    if (frame.restir.radius < 1.0)
        return invalidIndex;
    const uint first = pairPartner(frame, pixel, step, 0u);
    if (pairsAlike(frame, pixel, first))
        return first;
    const uint second = pairPartner(frame, pixel, step, 1u);
    if (pairsAlike(frame, pixel, second) && !pairsFirst(frame, second, step))
        return second;
    const uint third = pairPartner(frame, pixel, step, 2u);
    if (pairsAlike(frame, pixel, third) && !pairsFirst(frame, third, step) && !pairsSecond(frame, third, step))
        return third;
    return invalidIndex;
}

//! The light tree receiver of a shifted vertex at depth, packed and unpacked as a path keeps it, so that its pdfs match those of the path tracer.
LightReceiver shiftReceiver(WavefrontFrame frame, PrincipledBsdf bsdf, float3 view, uint depth) {
    LightReceiver receiver = bsdf.lightReceiver(view);
    receiver.byPower = depth >= frame.lighting.x;
    receiver.segmentDirection = float3(0.0, 0.0, 0.0);
    receiver.segmentRange = float2(0.0, 0.0);
    return unpackReceiver(packReceiver(receiver));
}

//! The radiance of a light point seen from a new origin: an analytic light with a falloff or a spot cone changes with the origin; the environment,
//! distant and triangle lights keep the stored radiance.
float3 shiftLightRadiance(SceneRecord scene, uint index, float3 origin, float3 point, float3 direction, bool distant, float3 stored) {
    if (distant || index == environmentLight || index == invalidIndex)
        return stored;
    const LightRecord light = scene.lights[index];
    if (light.meta.x == lightTypeTriangle || light.meta.x == lightTypeDirectional)
        return stored;
    const bool delta = (light.meta.x == lightTypePoint || light.meta.x == lightTypeSpot) && light.position.w <= 0.0;
    float2 uv = float2(0.0, 0.0);
    if (!delta && !lightSampleUv(light, origin, point, uv))
        return float3(0.0, 0.0, 0.0);
    const LightSample sample = sampleLightRecord(light, origin, uv);
    if (!delta && dot(sample.direction, direction) < 0.9999)
        return float3(0.0, 0.0, 0.0);
    return sample.radiance;
}

//! Whether the paths track the media of a segment with delta tracking, so that its transmittance is part of the pdf of the segment and of the Jacobian
//! of a shift; else it is part of the integrand.
bool tracksMedia(WavefrontFrame frame) { return (frame.settings.x >> 8) != 0 || frame.bounces.w != 0; }

//! The mean transmittance of the media along a new segment of a shift.
float shiftTransmittance(WavefrontFrame frame, SceneRecord scene, float3 origin, float3 direction, float tMax, uint seed) {
    if (!hasVolumes || scene.counts.w == 0)
        return 1.0;
    const Wavelengths wavelengths = rgbWavelengths();
    return spectralMean(mediumTransmittance(scene, origin, direction, tMax, wavelengths, hashCombine(frame.restir.seed, seed)), wavelengths);
}

//! The result of the shift of the sample of a pixel to its neighbor: the integrand and the Jacobian of the shift, and the reconnection of the sample
//! in the neighbor, as ReconnectionData::update, with the primary vertex of the neighbor.
void writeShift(WavefrontFrame frame, uint job, uint target, RestirReconnection data, float3 radiance, float secondaryJacobian) {
    const RestirRecord restir = frame.restir;
    const float jacobian = secondaryJacobian / data.pixel.w;
    if (!isFiniteValue(radiance) || isnan(jacobian) || isinf(jacobian)) {
        restir.shifts[job] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    restir.shifts[job] = float4(restirClamped(frame, radiance, data.meta.z & restirPathLengthMask), jacobian);
    //! Only the temporal pass of the next frame reads the resampled reservoir.
    if (restir.temporal == 0)
        return;
    RestirReconnection shifted = data;
    shifted.firstHit = asuint(restirRow(restir.paths, target, restirRowFirstHit));
    shifted.pixel = float4(restirRow(restir.paths, target, restirRowPixel).xyz, secondaryJacobian);
    shifted.meta.x = asuint(restirWord(restir.paths, target, restirRowMeta, 0u));
    shifted.lens = restirRow(restir.paths, target, restirRowLens);
    restir.shifted[target] = shifted;
}

//! A shift that failed: no integrand.
void failShift(WavefrontFrame frame, uint job) { frame.restir.shifts[job] = float4(0.0, 0.0, 0.0, 1.0); }

//! The result of a shift slot, whose state holds the target, the source and the flags.
void finishShiftSlot(WavefrontFrame frame, uint base, uint slot, float3 radiance, float secondaryJacobian) {
    const uint4 state = frame.pool.state[slot];
    writeShift(frame, base + slot, state.x, frame.restir.chosen[state.y], radiance, secondaryJacobian);
}

//! The BSDF of a shifted vertex from its closure, with Filter Glossy after the smallest scatter pdf of the path as Shade; false for a holdout or a
//! subsurface vertex.
bool shiftBsdf(WavefrontFrame frame, SceneRecord scene, PackedClosure closure, Surface surface, float3 view, float minRayPdf, out BsdfInputs inputs,
               out PrincipledBsdf bsdf) {
    inputs = blurGlossy(frame, unpackClosure(closure), minRayPdf);
    bsdf = makePrincipled(inputs, view, surface.context.geometricNormal.xyz, isBackfacing(surface.context), rgbWavelengths(), sceneEnergyLut(scene), false);
    return !isHoldout(closure, surface.instanceFlags) && !(inputs.subsurface.w > 0.0);
}

//! The first stage of a shift job, as pathReconnectionShift with the primary vertex of the target pixel, which the path tracer kept with its closure:
//! the emission at y1 for a path of length 1, else the reconnection to x2, whose visibility ray goes to the shadow layers. A path of length 2 ends
//! with that ray; a longer one waits for the material of x2. The camera segment of the target pixel is the same for all its samples, so its weight
//! scales the integrand and is not part of the Jacobian.
void shiftConnect(WavefrontFrame frame, uint parity, uint bin, uint slot) {
    const RestirRecord restir = frame.restir;
    const uint base = bin & restirJobMask;
    const uint job = base + slot;
    restir.shifts[job] = float4(0.0, 0.0, 0.0, 1.0);
    const uint source = job;
    const uint target = spatialNeighbor(frame, source, bin >> restirRoundShift);
    restir.partners[source] = target;
    if (target == invalidIndex)
        { failShift(frame, job); return; }
    if (!(restirTarget(restir.reservoirs[source].xyz) > 0.0))
        { failShift(frame, job); return; }
    const RestirReconnection data = restir.chosen[source];
    if ((data.meta.z & restirNoReconnection) != 0)
        { failShift(frame, job); return; }
    const SceneRecord scene = SceneRecord(frame.scene);
    const float4 primary = restir.primaries[target];
    if (primary.y < restirPrimaryMiss)
        { failShift(frame, job); return; }
    const uint pathLength = data.meta.z & restirPathLengthMask;
    const bool environment = pathLength == 1 && (data.meta.z & restirLightIsDistant) != 0;
    const float3 direction = -unpackOctahedral(asuint(primary.w));
    const float cameraWeight = primary.z;
    if (environment || primary.y < 0.0) {
        if (environment && primary.y < 0.0)
            writeShift(frame, job, target, data, backgroundRadiance(scene, direction) * cameraWeight, 1.0);
        else
            failShift(frame, job);
        return;
    }
    const uint4 firstHit = asuint(restirRow(restir.paths, target, restirRowFirstHit));
    const RayCone cone = propagate(cameraRayCone(frame.camera[0]), primary.y);
    const Surface first = loadSurface(scene, firstHit.w, firstHit.z, asfloat(firstHit.xy), direction, primary.y, cone, 0.5);
    const uint4 state = uint4(target, source, pathFlagRgb, 0u);
    frame.pool.state[slot] = state;
    const float3 view = -direction;
    //! With delta tracking the transmittance of a new segment goes to the Jacobian, else to the integrand.
    const bool tracks = tracksMedia(frame);
    const PackedClosure closure = restir.primaryClosures[target];
    if (pathLength == 1) {
        const bool holdout = isHoldout(closure, first.instanceFlags);
        const BsdfInputs emitter = blurGlossy(frame, unpackClosure(closure), floatMax);
        const float3 emitted = holdout ? float3(0.0, 0.0, 0.0) : rgbWavelengths().toFilm(emittedRadiance(emitter, rgbWavelengths()));
        finishShiftSlot(frame, base, slot, emitted * cameraWeight, 1.0);
        return;
    }
    BsdfInputs inputs;
    PrincipledBsdf bsdf;
    if (!shiftBsdf(frame, scene, closure, first, view, floatMax, inputs, bsdf)) {
        failShift(frame, job);
        return;
    }
    const uint flags = data.meta.z;
    //! The distant flag tells of the light vertex, which is x2 for a path of length 2 only.
    const bool distant = pathLength == 2 && (flags & restirLightIsDistant) != 0;
    const uint light = data.meta.w;
    const float3 position = first.context.position.xyz;
    float3 point;
    float3 wi;
    float distance;
    float cosine;
    Surface second;
    if ((flags & restirSecondIsLight) != 0) {
        point = asfloat(data.secondHit.xyz);
        wi = distant ? point : normalize(point - position);
        distance = distant ? floatMax : length(point - position);
        cosine = distant ? 1.0 : lightPointCosine(scene, light, point, wi);
    } else {
        second = loadSurface(scene, data.secondHit.w, data.secondHit.z, asfloat(data.secondHit.xy), float3(0.0, 0.0, -1.0), 0.0, makeRayCone(0.0, 0.0), 0.5);
        point = second.context.position.xyz;
        wi = normalize(point - position);
        distance = length(point - position);
        cosine = abs(dot(second.worldNormal, wi));
    }
    const float geometry = distant ? 1.0 : cosine / (distance * distance);
    const float3 origin = spawnOrigin(first, wi);
    const float tMax = distant ? floatMax : shadowDistance(length(point - origin));
    const uint set = first.instanceFlags >> lightSetShift;
    float diffuseFraction;
    const BsdfValue value = bsdf.evaluate(wi, diffuseFraction);
    const bool transmitted = dot(bsdf.geometricNormal, wi) <= 0.0;
    const uint lightPath = nextLightPath(0u, lightPathDiffuse | (transmitted ? lightPathTransmission : 0u));
    if (all(value.value <= 0.0) || (pathLength > 2 && !(value.pdf > 0.0))) {
        failShift(frame, job);
        return;
    }
    const float segment = shiftTransmittance(frame, scene, origin, wi, tMax, job * 4u + 1u);
    if (pathLength == 2) {
        const bool delta = (flags & restirLightIsDelta) != 0;
        const float3 emitted = shiftLightRadiance(scene, light, origin, point, wi, distant, data.irradiance.xyz);
        float3 radiance = float3(0.0, 0.0, 0.0);
        float jacobian = 1.0;
        uint mask = instanceMaskShadow;
        //! Only a path whose light is at x2 needs the light pdfs at y1, from the receiver that the path tracer would build there.
        const LightReceiver receiver = shiftReceiver(frame, bsdf, view, 0);
        if ((flags & restirLightIsNee) != 0) {
            const float pdf = delta ? lightSelection(scene, set, light, origin, receiver) : lightPdf(scene, set, light, origin, receiver, wi, distance, cosine);
            const bool last = (frame.settings.x & 0xffu) <= 1u && frame.bounces.w == 0;
            const float weight = delta || last || !lightTakesMis(scene, light) ? 1.0 : powerHeuristic(pdf, value.pdf);
            const float share = visibleShare(hiddenRays(scene, light), diffuseFraction, transmitted);
            //! A shadow ray takes the transmittance of its segment in the integrand.
            if (pdf > 0.0)
                radiance = rgbWavelengths().toFilm(value.value) * emitted * (weight * share * segment * cameraWeight / pdf);
            jacobian = delta ? pdf : pdf * geometry;
            if (!castsShadow(scene, light)) {
                finishShiftSlot(frame, base, slot, radiance, jacobian);
                return;
            }
        } else {
            const bool analytic = light == environmentLight || (light != invalidIndex && scene.lights[light].meta.x != lightTypeTriangle);
            const bool hidden = analytic && isHiddenFrom(hiddenRays(scene, light), lightPath);
            const bool reaches = light == invalidIndex || reachesSet(scene, light, set);
            const float pdf = light == invalidIndex ? 0.0 : lightPdf(scene, set, light, origin, receiver, wi, distance, cosine);
            const float weight = light == invalidIndex ? 1.0 : powerHeuristic(value.pdf, pdf);
            if (value.pdf > 0.0 && !hidden && reaches)
                radiance = rgbWavelengths().toFilm(value.value / value.pdf) * emitted * (weight * cameraWeight * (tracks ? 1.0 : segment));
            jacobian = value.pdf * geometry * (tracks ? segment : 1.0);
            mask = rayInstanceMask(lightPath, false);
        }
        frame.pool.state[slot] = uint4(state.x, state.y, pathFlagRgb | 1u, state.w | restirShiftArrives);
        frame.pool.lightPath[slot] = uint2(lightPath, lightPath);
        frame.pool.throughput[slot] = float4(radiance, jacobian);
        queueShiftShadow(frame, parity, slot, origin, wi, tMax, mask);
        return;
    }
    if ((flags & restirSecondIsLight) != 0) {
        failShift(frame, job);
        return;
    }
    const float roughness = bsdf.roughness();
    frame.pool.origin[slot] = float4(origin, asfloat(packRayCone(widenRayCone(cone, roughness * roughness))));
    frame.pool.direction[slot] = float4(wi, value.pdf);
    frame.pool.state[slot] = uint4(state.x, state.y, pathFlagRgb | 1u, state.w);
    frame.pool.lightPath[slot] = uint2(lightPath, lightPath);
    frame.pool.minRayPdf[slot] = length(point - origin);
    frame.pool.throughput[slot] = float4(rgbWavelengths().toFilm(value.value / value.pdf) * (cameraWeight * (tracks ? 1.0 : segment)),
                                         value.pdf * geometry * (tracks ? segment : 1.0));
    pushActive(frame, parity, slot);
    queueShiftShadow(frame, parity, slot, origin, wi, tMax, rayInstanceMask(lightPath, false));
}

//! Queues the visibility ray of a shift slot as a shadow ray of the path tracer, so that the material kernels evaluate the alpha of its occluders
//! by bin; the mask goes in the w of the direction.
void queueShiftShadow(WavefrontFrame frame, uint parity, uint slot, float3 origin, float3 direction, float tMax, uint mask) {
    frame.pool.shadowOrigin[slot] = float4(origin, tMax);
    frame.pool.shadowDirection[slot] = float4(direction, asfloat(mask));
    pushShadow(frame, parity, slot);
}

void occludeShift(WavefrontFrame frame, uint base, uint slot) {
    failShift(frame, base + slot);
    uint4 state = frame.pool.state[slot];
    state.w |= restirShiftOccluded;
    frame.pool.state[slot] = state;
}

//! The visibility ray of a shift slot, as traceShadow: an occluder fails the shift, and the alpha choice of a hit hashes the frame and the hit point,
//! the same for every shift through it. A ray that arrives ends a shift of length 2.
void traceShiftShadow(WavefrontFrame frame, uint parity, uint bin, uint index) {
    const uint slot = shadowQueue(frame.queues, parity)[index];
    const uint base = bin & restirJobMask;
    const SceneRecord scene = SceneRecord(frame.scene);
    const float4 origin = frame.pool.shadowOrigin[slot];
    const float4 direction = frame.pool.shadowDirection[slot];
    RayDesc ray;
    ray.Origin = origin.xyz;
    ray.Direction = direction.xyz;
    ray.TMin = 0.0;
    ray.TMax = origin.w;
    ShadowFilter filter;
    filter.frame = frame;
    filter.scene = scene;
    filter.direction = direction.xyz;
    filter.rayType = float4(0.0, 1.0, 0.0, 0.0);
    filter.seed = hashCombine(frame.restir.seed, 0xa1fa7u);
    //! ReSTIR PT is off while the scene moves, so its rays see the middle of the shutter.
    filter.time = 0.5;
    RayHit hit;
    if (traceRayInline(scene.tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | meshRayFlags, asuint(direction.w), ray, filter.time, filter, hit)) {
        occludeShift(frame, base, slot);
        return;
    }
    //! Lit Gaussians shadow as in traceShadow; the seed of the frame accepts the same Gaussians for every shift.
    if (litGaussians) {
        GaussianShadowFilter gaussians;
        gaussians.scene = scene;
        gaussians.seed = hashCombine(frame.restir.seed, 0x6a055u);
        gaussians.tMax = origin.w;
        if (traceRayInline(scene.gaussianTlas, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0xffu, ray, gaussians, hit)) {
            occludeShift(frame, base, slot);
            return;
        }
    }
    if ((frame.pool.state[slot].w & restirShiftArrives) != 0) {
        const float4 result = frame.pool.throughput[slot];
        finishShiftSlot(frame, base, slot, result.xyz, result.w);
    }
}

//! A visible shift of length 3 or more goes on to the material of x2, which waits in the material kernels; an occluded one leaves the bins.
void shiftReconnect(WavefrontFrame frame, uint slot) {
    const uint4 state = frame.pool.state[slot];
    if ((state.w & restirShiftOccluded) != 0) {
        frame.pool.pathBin[slot] = invalidIndex;
        return;
    }
    const uint4 secondHit = frame.restir.chosen[state.y].secondHit;
    PathHit next;
    next.t = frame.pool.minRayPdf[slot];
    next.barycentrics = asfloat(secondHit.xy);
    next.primitive = secondHit.z;
    next.kind = hitKindMesh;
    next.instance = secondHit.w;
    storeHit(frame.pool, slot, next);
    pushBin(frame, slot, surfaceBin(SceneRecord(frame.scene), next.instance, next.primitive));
}

//! The last stage at x2 after its material, as handleReconnectionHit: the scatter at x2 toward x3 and the light of the path.
void shiftFinish(WavefrontFrame frame, uint base, uint slot) {
    const SceneRecord scene = SceneRecord(frame.scene);
    const uint4 state = frame.pool.state[slot];
    if ((state.w & restirShiftOccluded) != 0)
        return;
    const RestirReconnection data = frame.restir.chosen[state.y];
    const uint pathLength = data.meta.z & restirPathLengthMask;
    const PathHit hit = loadHit(frame.pool, slot);
    const float4 ray = frame.pool.origin[slot];
    const float3 direction = frame.pool.direction[slot].xyz;
    const Surface second = loadSurface(scene, hit.instance, hit.primitive, hit.barycentrics, direction, hit.t, propagate(unpackRayCone(asuint(ray.w)), hit.t), 0.5);
    const float3 view = -direction;
    BsdfInputs inputs;
    PrincipledBsdf bsdf;
    if (!shiftBsdf(frame, scene, frame.pool.closures[slot], second, view, frame.pool.direction[slot].w, inputs, bsdf)) {
        failShift(frame, base + slot);
        return;
    }
    const float3 wo = unpackOctahedral(data.meta.y);
    float diffuseFraction;
    const BsdfValue value = bsdf.evaluate(wo, diffuseFraction);
    const float4 throughput = frame.pool.throughput[slot];
    float jacobian = throughput.w;
    float3 radiance = float3(0.0, 0.0, 0.0);
    const uint flags = data.meta.z;
    if (pathLength == 3) {
        const uint light = data.meta.w;
        const uint set = second.instanceFlags >> lightSetShift;
        const LightReceiver receiver = shiftReceiver(frame, bsdf, view, 1);
        const float3 origin = spawnOrigin(second, wo);
        const float3 emitted = data.irradiance.xyz;
        if ((flags & restirLightIsNee) != 0) {
            const bool delta = (flags & restirLightIsDelta) != 0;
            const float pdf = delta ? lightSelection(scene, set, light, origin, receiver)
                                    : lightPdf(scene, set, light, origin, receiver, wo, data.light.x, data.light.y);
            const bool last = (frame.settings.x & 0xffu) <= 2u && frame.bounces.w == 0;
            const float weight = delta || last || !lightTakesMis(scene, light) ? 1.0 : powerHeuristic(pdf, value.pdf);
            const float share = visibleShare(hiddenRays(scene, light), diffuseFraction, dot(bsdf.geometricNormal, wo) <= 0.0);
            if (pdf > 0.0)
                radiance = throughput.xyz * rgbWavelengths().toFilm(value.value) * emitted * (weight * share / pdf);
            jacobian *= pdf;
        } else {
            const float pdf = light == invalidIndex ? 0.0 : lightPdf(scene, set, light, origin, receiver, wo, data.light.x, data.light.y);
            const float weight = light == invalidIndex ? 1.0 : powerHeuristic(value.pdf, pdf);
            if (value.pdf > 0.0)
                radiance = throughput.xyz * rgbWavelengths().toFilm(value.value / value.pdf) * emitted * weight;
            jacobian *= value.pdf;
        }
    } else {
        if (value.pdf > 0.0)
            radiance = throughput.xyz * rgbWavelengths().toFilm(value.value / value.pdf) * data.irradiance.xyz;
        jacobian *= value.pdf;
    }
    //! The segment from x2 to x3 stays, so the transmittance that the path tracer gave it does too.
    if (pathLength > 3 || (flags & restirLightIsNee) == 0)
        radiance *= data.light.w;
    finishShiftSlot(frame, base, slot, radiance, jacobian);
}

//! The unbiased contribution weight of a reservoir: its total weight over its target.
float contributionWeight(float4 reservoir) {
    const float target = restirTarget(reservoir.xyz);
    return target > 0.0 ? reservoir.w / target : 0.0;
}

//! PathReservoir::addSampleFromReservoir: streams a reservoir into the result with its shifted integrand, MIS weight and Jacobian; true when chosen.
bool addReservoir(inout float4 result, inout float confidence, float u, float mis, float3 integrand, float jacobian, float4 other, float otherConfidence) {
    const float weight = mis * restirTarget(integrand) * contributionWeight(other) * jacobian;
    result.w += isnan(weight) ? 0.0 : weight;
    confidence = min(confidence + otherConfidence, restirConfidenceCap);
    const bool chosen = u * result.w < weight;
    if (chosen)
        result.xyz = integrand;
    return chosen;
}

//! One pass of GatherTemporalResampling with the share of its shift. The camera stands still within an accumulation, so the previous reservoir is
//! the one of the pixel and both shifts are the identity: the shifted integrand is the stored one and the Jacobian is 1.
void gatherTemporal(inout float4 result, inout float confidence, inout float2 subPixel, inout RestirReconnection chosen, float2 u, float share,
                    float4 current, float currentConfidence, float2 currentSubPixel, RestirReconnection currentData, float4 previous,
                    float previousConfidence, float2 previousSubPixel, RestirReconnection previousData) {
    float currentMis = 0.0;
    if (any(current.xyz > 0.0)) {
        const float m1 = restirTarget(current.xyz) * currentConfidence;
        const float m2 = restirTarget(current.xyz) * previousConfidence * share;
        currentMis = m1 + m2 == 0.0 ? 0.0 : m1 / (m1 + m2);
    }
    if (addReservoir(result, confidence, u.x, currentMis, current.xyz, 1.0, current, currentConfidence)) {
        chosen = currentData;
        subPixel = currentSubPixel;
    }
    float previousMis = 0.0;
    if (any(previous.xyz > 0.0)) {
        const float m1 = restirTarget(previous.xyz) * currentConfidence;
        const float m2 = restirTarget(previous.xyz) * previousConfidence * share;
        previousMis = m1 + m2 == 0.0 ? 0.0 : m2 / (m1 + m2);
    }
    if (addReservoir(result, confidence, u.y, previousMis, previous.xyz, 1.0, previous, previousConfidence)) {
        chosen = previousData;
        subPixel = previousSubPixel;
    }
}

//! GatherTemporalResampling of Reservoir Splatting: the lens vertex copy pass, then with depth of field the primary hit reconnection pass on its result.
//! Without the spatial pass it keeps the result for the next frame and splats it.
void resampleTemporal(WavefrontFrame frame, uint pixel) {
    const RestirRecord restir = frame.restir;
    float4 result = restir.reservoirs[pixel];
    float4 resultPixel = restir.reservoirPixels[pixel];
    RestirReconnection chosen = restir.chosen[pixel];
    if (restir.temporal == 2) {
        const float4 previous = restir.spatialReservoirs[pixel];
        const float4 previousPixel = restir.spatialPixels[pixel];
        const RestirReconnection previousData = restir.spatialPaths[pixel];
        const uint seed = hashCombine(hashCombine(restir.seed, 0x7e3b0u), pixel);
        const float copyShare = restirWord(restir.paths, pixel, restirRowLens, 3u);
        const uint passes = frame.camera[0].aperture.x > 0.0 && copyShare < 1.0 ? 2u : 1u;
        for (uint pass = 0; pass < passes; ++pass) {
            const float4 current = result;
            const float currentConfidence = resultPixel.z;
            const float2 currentSubPixel = resultPixel.xy;
            const RestirReconnection currentData = chosen;
            result = float4(0.0, 0.0, 0.0, 0.0);
            float confidence = 0.0;
            float2 subPixel = float2(0.5, 0.5);
            chosen.meta.z |= restirNoReconnection;
            const uint passSeed = hashCombine(seed, pass);
            const uint dimension = restirDecisionTemporal + pass * 2u;
            const float2 u = float2(decisionUniform(frame, pixel, dimension, hashCombine(passSeed, 1u)), decisionUniform(frame, pixel, dimension + 1u, hashCombine(passSeed, 2u)));
            gatherTemporal(result, confidence, subPixel, chosen, u, pass == 0 ? copyShare : 1.0 - copyShare, current,
                           currentConfidence, currentSubPixel, currentData, previous, previousPixel.z, previousPixel.xy, previousData);
            resultPixel = float4(subPixel, confidence, 0.0);
        }
        restir.reservoirs[pixel] = result;
        restir.reservoirPixels[pixel] = resultPixel;
        restir.chosen[pixel] = chosen;
    }
    if (restir.spatial != 0)
        return;
    //! A filter that drops the bright reservoirs, as RTXDI's boiling filter, darkens the frames that reuse them, as the weights count the dropped ones.
    restir.spatialReservoirs[pixel] = result;
    restir.spatialPixels[pixel] = resultPixel;
    restir.spatialPaths[pixel] = chosen;
    splatRadiance(frame.film, pixel, sanitize(result.xyz * contributionWeight(result)));
}

//! SpatialResampling of Reservoir Splatting with the pairwise MIS of the central sample and one neighbor per step, with confidence weights; a step
//! streams its neighbor into the reservoir, the last one the central sample. The film takes the MIS sum of all samples rather than the one that the
//! resampling keeps for the next frame; without temporal reuse the central term is the sum of the candidates minus the share that the neighbors take,
//! whose mean is the MIS weighted candidates. Between the steps the candidates hold the sum of the neighbor terms and the canonical weight.
void resampleSpatial(WavefrontFrame frame, uint pixel, uint step) {
    const RestirRecord restir = frame.restir;
    const float4 central = restir.reservoirs[pixel];
    const float4 centralPixel = restir.reservoirPixels[pixel];
    const uint neighbor = restir.partners[pixel];
    const uint seed = hashCombine(hashCombine(hashCombine(restir.seed, 0x5e1ec7u), pixel), step);
    float4 result = float4(0.0, 0.0, 0.0, 0.0);
    float confidence = 0.0;
    float2 subPixel = float2(0.5, 0.5);
    float valid = 0.0;
    //! Without the temporal pass the film takes the MIS sum only, and no reservoir is kept.
    const bool keeps = restir.temporal != 0;
    RestirReconnection chosen = (RestirReconnection)0;
    float4 sums = float4(0.0, 0.0, 0.0, 1.0);
    if (step == 0) {
        if (keeps)
            chosen = restir.chosen[pixel];
        chosen.meta.z |= restirNoReconnection;
    } else {
        const float4 kept = restir.spatialPixels[pixel];
        subPixel = kept.xy;
        confidence = kept.z;
        valid = kept.w;
        if (keeps) {
            result = restir.spatialReservoirs[pixel];
            chosen = restir.spatialPaths[pixel];
        }
        sums = restir.candidates[pixel];
    }
    const float centralWeight = restirTarget(central.xyz) * centralPixel.z;
    if (neighbor != invalidIndex) {
        const float4 other = restir.reservoirs[neighbor];
        const float4 otherPixel = restir.reservoirPixels[neighbor];
        float m1 = 0.0;
        if (any(central.xyz > 0.0)) {
            const float4 shift = restir.shifts[pixel];
            m1 = restirTarget(shift.xyz) * shift.w * otherPixel.z;
            m1 = isnan(m1) ? 0.0 : m1;
        }
        sums.w += 1.0 - (m1 + centralWeight > 0.0 ? m1 / (m1 + centralWeight) : 0.0);
        float3 integrand = float3(0.0, 0.0, 0.0);
        float jacobian = 1.0;
        float neighborMis = 0.0;
        if (any(other.xyz > 0.0)) {
            const float4 shift = restir.shifts[neighbor];
            const float neighborWeight = restirTarget(shift.xyz) * shift.w * centralPixel.z;
            const bool shifted = !isnan(neighborWeight);
            integrand = shifted ? shift.xyz : float3(0.0, 0.0, 0.0);
            jacobian = shifted ? shift.w : 1.0;
            const float m2 = restirTarget(other.xyz) * otherPixel.z;
            const float weight = shifted ? neighborWeight : 0.0;
            neighborMis = m2 + weight > 0.0 ? m2 / (weight + m2) : 0.0;
        }
        sums.xyz += neighborMis * integrand * (contributionWeight(other) * jacobian);
        valid += 1.0;
        if (keeps && addReservoir(result, confidence, decisionUniform(frame, pixel, restirDecisionSpatial + step * 2u, hashCombine(seed, 1u)), neighborMis,
                                  integrand, jacobian, other, otherPixel.z)) {
            chosen = restir.shifted[pixel];
            subPixel = centralPixel.xy;
        }
    }
    if (step + 1 < restir.neighbors) {
        restir.spatialPixels[pixel] = float4(subPixel, confidence, valid);
        if (keeps) {
            restir.spatialReservoirs[pixel] = result;
            restir.spatialPaths[pixel] = chosen;
        }
        restir.candidates[pixel] = sums;
        return;
    }
    const float centralMis = sums.w;
    if (keeps && addReservoir(result, confidence, decisionUniform(frame, pixel, restirDecisionSpatial + step * 2u + 1u, hashCombine(seed, 2u)), centralMis,
                              central.xyz, 1.0, central, centralPixel.z)) {
        chosen = restir.chosen[pixel];
        subPixel = centralPixel.xy;
    }
    const float share = 1.0 / (valid + 1.0);
    result.w *= share;
    if (keeps) {
        restir.spatialReservoirs[pixel] = result;
        restir.spatialPixels[pixel] = float4(subPixel, confidence, 0.0);
        restir.spatialPaths[pixel] = chosen;
    }
    const float3 centralEstimate = central.xyz * contributionWeight(central);
    const float3 centralTerm = restir.temporal == 0 ? restir.totals[pixel].xyz - (1.0 - centralMis * share) * centralEstimate : centralMis * share * centralEstimate;
    splatRadiance(frame.film, pixel, sanitize(centralTerm + share * sums.xyz));
}
