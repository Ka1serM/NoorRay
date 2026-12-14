#include "NoorRayShaderConfig.h"

import NoorRHI;
import Lights.SgLighting;
import Wavefront.Records;
import Materials.Closure;
import Common.Math;
import Common.Random;
import Common.RayCone;
import Scene.Camera;
import Scene.Motion;
import Spectral.Wavelengths;
import Common.LinkConstants;

//! Sobol patterns: 0 film and lens, 1 wavelength, then patternsPerBounce per depth: light, BSDF and roulette, medium point, medium light.
static const uint patternCamera = 0u;
static const uint patternWavelength = 1u;
static const uint patternsPerBounce = 4u;
static const uint patternFirstBounce = 2u;
//! The subsurface probe of each depth has a pattern outside the bounce patterns, because the medium patterns of a depth precede its surface hit.
static const uint patternSubsurface = 0x53535300u;
//! The shutter time of a camera path, which all its rays share.
static const uint patternTime = 0x54494d45u;

WavefrontFrame loadFrame(WavefrontArguments arguments) { return WavefrontFrame(arguments.frame); }

Ptr<uint> activeQueue(QueueRecord queues, uint parity) { return parity == 0 ? queues.active0 : queues.active1; }
Ptr<uint> shadowQueue(QueueRecord queues, uint parity) { return parity == 0 ? queues.shadow0 : queues.shadow1; }

struct PathState {
    float3 origin;
    RayCone cone;
    float3 direction;
    float previousPdf;
    float4 throughput;
    float3 radiance;
    //! The diffuse share of the light that reaches the primary vertex along this path, which weighs its specular hit distance for DLSS-RR.
    float diffuseFraction;
    //! The packed light receiver of the vertex that the ray left, a medium one at the camera: NEE and MIS weigh the light tree for it.
    uint4 receiver;
    uint pixel;
    uint sampleIndex;
    uint flags;
    uint hero;

    uint depth() { return flags & pathDepthMask; }
    LightReceiver lightReceiver() { return unpackReceiver(receiver); }
    [mutating]
    void setReceiver(LightReceiver value) { receiver = packReceiver(value); }
    bool hasFlag(uint flag) { return (flags & flag) != 0; }
    [mutating]
    void setFlag(uint flag, bool value) { flags = value ? (flags | flag) : (flags & ~flag); }
    uint lightSet() { return (flags & pathLightSetMask) >> pathLightSetShift; }
    [mutating]
    void setLightSet(uint set) { flags = (flags & ~pathLightSetMask) | (min(set, lightSetCount - 1) << pathLightSetShift); }
    //! Whether the hit of the ray is the primary vertex: the camera ray, or its continuation behind smooth glass.
    bool isPrimaryVertex() { return depth() == 0 || hasFlag(pathFlagGuideThrough); }
    //! passesGuide: the vertex transmits through smooth glass, so a primary vertex hands the guides on to the next hit.
    [mutating]
    void advanceDepth(bool passesGuide = false) {
        const bool primary = isPrimaryVertex();
        setFlag(pathFlagGuideThrough, primary && passesGuide);
        setFlag(pathFlagGuideBounce, primary && !passesGuide);
        flags = (flags & ~pathDepthMask) | min(depth() + 1, pathDepthMask);
    }
};

//! A camera sample without a ray: it already wrote its black sample and only waits for its slot to be freed.
bool isDeadPath(PathState path) { return path.depth() == pathDepthMask; }

PathState loadPath(PathPoolRecord pool, uint slot) {
    const float4 origin = pool.origin[slot];
    const float4 direction = pool.direction[slot];
    const uint4 state = pool.state[slot];
    PathState path;
    path.origin = origin.xyz;
    path.cone = unpackRayCone(asuint(origin.w));
    path.direction = direction.xyz;
    path.previousPdf = direction.w;
    path.throughput = pool.throughput[slot];
    const float4 radiance = pool.radiance[slot];
    path.radiance = radiance.xyz;
    path.diffuseFraction = radiance.w;
    path.receiver = pool.receiver[slot];
    path.pixel = state.x;
    path.sampleIndex = state.y;
    path.flags = state.z;
    path.hero = state.w;
    return path;
}

void storeRay(PathPoolRecord pool, uint slot, PathState path) {
    pool.origin[slot] = float4(path.origin, asfloat(packRayCone(path.cone)));
    pool.direction[slot] = float4(path.direction, path.previousPdf);
    pool.receiver[slot] = path.receiver;
}

void storePath(PathPoolRecord pool, uint slot, PathState path) {
    storeRay(pool, slot, path);
    pool.throughput[slot] = path.throughput;
    pool.radiance[slot] = float4(path.radiance, path.diffuseFraction);
    pool.state[slot] = uint4(path.pixel, path.sampleIndex, path.flags, path.hero);
}

//! The bits of a light path: the last event in bits 0 to 4, then the diffuse, glossy, transmission and transparent bounce counts of Cycles in 6 bits each.
static const uint lightPathDiffuse = 1u;
static const uint lightPathGlossy = 2u;
static const uint lightPathSingular = 4u;
static const uint lightPathTransmission = 8u;
static const uint lightPathVolumeScatter = 16u;
static const uint lightPathEvents = 31u;
static const uint lightPathDiffuseShift = 8u;
static const uint lightPathGlossyShift = 14u;
static const uint lightPathTransmissionShift = 20u;
static const uint lightPathTransparentShift = 26u;
static const uint lightPathCountMask = 63u;

uint lightPathCount(uint lightPath, uint shift) { return (lightPath >> shift) & lightPathCountMask; }

uint addLightPathCount(uint lightPath, uint shift) { return lightPathCount(lightPath, shift) < lightPathCountMask ? lightPath + (1u << shift) : lightPath; }

//! As Cycles counts: a transmission counts as transmission, a diffuse or glossy reflection as diffuse or glossy, a volume scatter as neither.
uint nextLightPath(uint previous, uint event) {
    uint counts = previous & ~lightPathEvents;
    if ((event & lightPathTransmission) != 0)
        counts = addLightPathCount(counts, lightPathTransmissionShift);
    else if ((event & lightPathDiffuse) != 0)
        counts = addLightPathCount(counts, lightPathDiffuseShift);
    else if ((event & lightPathGlossy) != 0)
        counts = addLightPathCount(counts, lightPathGlossyShift);
    return counts | event;
}

//! The instances that the ray in flight sees, as Cycles' Ray Visibility.
uint rayInstanceMask(uint lightPath, bool camera) {
    if (camera)
        return instanceMaskCamera;
    if ((lightPath & lightPathVolumeScatter) != 0)
        return instanceMaskVolumeScatter;
    if ((lightPath & lightPathTransmission) != 0)
        return instanceMaskTransmission;
    return (lightPath & lightPathDiffuse) != 0 ? instanceMaskDiffuse : instanceMaskGlossy;
}

//! Whether a light with these hidden rays is dark for the ray in flight.
bool isHiddenFrom(uint hidden, uint lightPath) {
    if ((lightPath & lightPathVolumeScatter) != 0)
        return (hidden & lightHiddenVolumeScatter) != 0;
    if ((lightPath & lightPathDiffuse) != 0)
        return (hidden & lightHiddenDiffuse) != 0;
    return (hidden & ((lightPath & lightPathTransmission) != 0 ? lightHiddenTransmission : lightHiddenGlossy)) != 0;
}

//! x is the light path of the ray in flight, y the light path at the vertex that sent the last shadow ray.
uint loadLightPath(PathPoolRecord pool, uint slot) { return pool.lightPath[slot].x; }

void recordLightPath(PathPoolRecord pool, uint slot, uint event) {
    const uint previous = pool.lightPath[slot].x;
    pool.lightPath[slot] = uint2(nextLightPath(previous, event), previous);
}

//! Whether no scatter ray follows the last vertex: then its light sample carries the full weight, as no ray can find the light.
bool isLastVertex(WavefrontFrame frame, PathState path) { return path.depth() + 1 >= (frame.settings.x & 0xffu) && frame.bounces.w == 0; }

//! Whether the diffuse, glossy or transmission count of the ray in flight passed its limit: Cycles then ends the path at the vertex after its emission.
bool reachedKindBounces(WavefrontFrame frame, uint lightPath) {
    return lightPathCount(lightPath, lightPathDiffuseShift) > frame.bounces.x || lightPathCount(lightPath, lightPathGlossyShift) > frame.bounces.y
           || lightPathCount(lightPath, lightPathTransmissionShift) > frame.bounces.z;
}

//! Keeps the smallest pdf of the non-delta scatters of the path for Filter Glossy.
void recordScatterPdf(PathPoolRecord pool, uint slot, float pdf) {
    if (pdf > 0.0)
        pool.minRayPdf[slot] = min(pool.minRayPdf[slot], pdf);
}

//! Cycles' Filter Glossy: after scatters of small pdf, the glossy lobes take at least the alpha sqrt(1 - pdf * filter_glossy) / 2.
BsdfInputs blurGlossy(WavefrontFrame frame, BsdfInputs inputs, float minRayPdf) {
    const float blur = frame.filter.z * minRayPdf;
    if (frame.filter.z <= 0.0 || blur >= 1.0)
        return inputs;
    const float roughness = sqrt(sqrt(1.0 - blur) * 0.5);
    inputs.metallicRoughnessIorSpecular.y = max(inputs.metallicRoughnessIorSpecular.y, roughness);
    inputs.coat.y = max(inputs.coat.y, roughness);
    return inputs;
}

//! The salt of the opacity decision at a surface: each transparent layer of a ray decides on its own.
uint opacitySalt(PathPoolRecord pool, uint slot) { return 2u + (lightPathCount(pool.lightPath[slot].x, lightPathTransparentShift) << 16); }

//! A surface that the stochastic opacity lets through counts as a transparent bounce.
void recordTransparentBounce(PathPoolRecord pool, uint slot) {
    const uint2 lightPath = pool.lightPath[slot];
    pool.lightPath[slot] = uint2(addLightPathCount(lightPath.x, lightPathTransparentShift), lightPath.y);
}

Wavelengths pathWavelengths(SceneRecord scene, PathState path) {
#if NOORRAY_SPECTRAL
    if (path.hasFlag(pathFlagRgb))
        return rgbWavelengths();
    return sampleWavelengths(scene.spectral, unpackHero(path.hero), path.hasFlag(pathFlagSecondaryTerminated));
#else
    return rgbWavelengths();
#endif
}

SobolSampler pixelSampler(WavefrontFrame frame, uint pixel, uint sampleIndex, uint pattern) {
    SobolSampler sampler;
    sampler.index = sampleIndex;
    sampler.dimension = pattern;
    sampler.mask = frame.blueNoise;
    const uint width = frame.film.width;
    sampler.coordinate = uint2(pixel % width, pixel / width);
    sampler.slice = frame.options.y;
    const uint pixelSeed = hashCombine(pixel, frame.settings.w);
    sampler.seed = isNull(sampler.mask) ? pixelSeed : frame.settings.w;
    sampler.low = pixelSeed & 0x00ffffffu;
    sampler.tile = blueNoiseTile(sampler.coordinate);
    return sampler;
}

SobolSampler pathSampler(WavefrontFrame frame, PathState path, uint pattern) { return pixelSampler(frame, path.pixel, path.sampleIndex, pattern); }

//! The shutter time of the sample of a pixel: each sample sees the scene at one time, and the samples of a pixel spread over the shutter.
float sampleTime(WavefrontFrame frame, uint pixel, uint sampleIndex) {
    const SceneRecord scene = SceneRecord(frame.scene);
    if (!sceneMoves(scene))
        return 0.5;
    SobolSampler sampler = pixelSampler(frame, pixel, sampleIndex, patternTime);
    return shutterTime(scene, sampler.next());
}

float pathTime(WavefrontFrame frame, PathState path) { return sampleTime(frame, path.pixel, path.sampleIndex); }

//! The shutter time of the path in a pool slot.
float slotTime(WavefrontFrame frame, uint slot) {
    const uint4 state = frame.pool.state[slot];
    return sampleTime(frame, state.x, state.y);
}

//! The uniform of a resampling decision of a pixel: blue noise over the pixels and the frames when the mask is there, else the hash.
float decisionUniform(WavefrontFrame frame, uint pixel, uint dimension, uint hash) {
    const Ptr<uint> mask = frame.blueNoise;
    if (isNull(mask))
        return uintToFloat(hash);
    const uint width = frame.film.width;
    return blueNoiseUniform(mask, uint2(pixel % width, pixel / width), frame.options.x, dimension, hash);
}

float blackmanHarrisIntegral(float t) {
    return 0.35875 * t + (-0.48829 * sin(twoPi * t) + 0.07064 * sin(2.0 * twoPi * t) - 0.01168 / 3.0 * sin(3.0 * twoPi * t)) / twoPi;
}

//! Inverts the integral by Newton steps kept inside the bracket, which bisect where the window is flat.
float sampleBlackmanHarris(float u) {
    const float target = u * 0.35875;
    float low = 0.0;
    float high = 1.0;
    float t = u;
    for (uint i = 0; i < 8; ++i) {
        const float error = blackmanHarrisIntegral(t) - target;
        if (error > 0.0)
            high = t;
        else
            low = t;
        const float next = t - error / max(blackmanHarris(t), 1e-6);
        t = next > low && next < high ? next : 0.5 * (low + high);
    }
    return t;
}

//! Cycles' pixel filter by importance sampling each axis, so every camera sample has weight one and the mean of the samples is the filtered pixel.
float2 samplePixelFilter(float2 u, float width) {
    if (width <= 0.0)
        return u;
    return 0.5 + (float2(sampleBlackmanHarris(u.x), sampleBlackmanHarris(u.y)) - 0.5) * width;
}

//! The offset in its pixel of the camera ray of a path: the raster jitter of a rasterized primary sample, else the fixed offset or the filtered sample.
float2 cameraFilmOffset(WavefrontFrame frame, PathState path, float2 u) {
    if (path.hasFlag(pathFlagPrimarySample) && frame.raster.enabled != 0)
        return frame.raster.jitter;
    return frame.limits.z >= 0.0 ? frame.limits.zw : samplePixelFilter(u, frame.filter.x);
}

float4 bouncePattern(WavefrontFrame frame, PathState path, uint offset) {
    SobolSampler sampler = pathSampler(frame, path, patternFirstBounce + path.depth() * patternsPerBounce + offset);
    return sampler.next4();
}

float4 subsurfacePattern(WavefrontFrame frame, PathState path) {
    SobolSampler sampler = pathSampler(frame, path, patternSubsurface + path.depth());
    return sampler.next4();
}

//! A per-ray seed for hashed decisions that must not depend on traversal order (Gaussian acceptance).
uint raySeed(WavefrontFrame frame, PathState path, uint salt) {
    return hashCombine(hashCombine(hashCombine(path.pixel, path.sampleIndex), frame.settings.z), path.depth() * 16 + salt);
}

//! The ray seed of one segment of a ray that transparent hits split, so each segment samples its medium on its own instead of repeating the first.
uint segmentSeed(WavefrontFrame frame, PathState path, uint lightPath, uint salt) {
    return hashCombine(raySeed(frame, path, salt), lightPathCount(lightPath, lightPathTransparentShift));
}

//! The RGB film value of a spectral contribution, scaled down to the indirect clamp of limits.x or the direct clamp of filter.y when set.
float3 filmValue(WavefrontFrame frame, Wavelengths wavelengths, float4 contribution, bool indirect) {
    const float4 value = sanitize(contribution);
    const float3 rgb = max(sanitize(wavelengths.toFilm(value)), 0.0);
    const float limit = indirect ? frame.limits.x : frame.filter.y;
    //! Cycles bounds the mean of the RGB components; the mean over the wavelengths has that value for white light without the colour noise of the samples.
    const float mean = max(dot(value, wavelengths.weights) * 0.25, 0.0);
    if (limit <= 0.0 || mean <= limit)
        return rgb;
    return rgb * (limit / mean);
}

//! Whether the paths of the frame stream into the ReSTIR PT reservoirs; a kernel with a ReSTIR twin knows it without reading the frame.
bool streamsRestir(WavefrontFrame frame) { return restirMode == restirAlways || (restirMode == restirByFrame && frame.restir.enabled != 0); }

//! ReSTIR PT keeps the throughput of a path up to x2 apart, so the light that it adds to the film as the path tracer takes that back.
float4 restirEarly(WavefrontFrame frame, uint pixel) { return streamsRestir(frame) ? frame.restir.early[pixel] : float4(1.0, 1.0, 1.0, 1.0); }

//! Emission that a path hits: as in Cycles, the light that the primary vertex scatters toward the camera is direct, so it is indirect from depth 2.
void addRadiance(WavefrontFrame frame, inout PathState path, Wavelengths wavelengths, float4 contribution) {
    path.radiance += filmValue(frame, wavelengths, contribution * restirEarly(frame, path.pixel), path.depth() > 1);
}

void addFilm(AtomicPtr<float> target, float3 value) {
    if (all(value == 0.0))
        return;
    atomicAdd(target, value.x);
    atomicAdd(target + 1, value.y);
    atomicAdd(target + 2, value.z);
}

//! Adds light to a pixel without counting a sample; the shadow rays of ended paths still arrive this way.
void splatRadiance(FilmRecord film, uint pixel, float3 value) { addFilm(film.frame + pixel * 4, value); }

//! Adds the primary hit distance of a path to the specular hit distance sums, weighted by its specular share.
void splitHitDistance(FilmRecord film, uint pixel, float distance, float diffuseFraction) {
    const AtomicPtr<float> target = film.lighting + pixel * lightingStride;
    const float diffuse = saturate(diffuseFraction);
    const float hit = min(distance, 65000.0);
    if (diffuse < 1.0) {
        atomicAdd(target + lightingSpecularHit, hit * (1.0 - diffuse));
        atomicAdd(target + lightingSpecularHit + 1, 1.0 - diffuse);
    }
}

void splitHitDistance(FilmRecord film, PathState path, float distance) {
    if (film.splitsLighting != 0)
        splitHitDistance(film, path.pixel, distance, path.diffuseFraction);
}

//! Counts a camera sample that sees no surface and no background, for the alpha of the film.
void countTransparentSample(FilmRecord film, uint pixel) { atomicAdd(film.frame + film.width * film.height * 4 + pixel, 1.0); }

//! Writes the finished path into the frame film with atomics: several paths can share a pixel.
void finishPath(FilmRecord film, PathState path) {
    const AtomicPtr<float> pixel = film.frame + path.pixel * 4;
    const float3 value = sanitize(path.radiance);
    atomicAdd(pixel, value.x);
    atomicAdd(pixel + 1, value.y);
    atomicAdd(pixel + 2, value.z);
    atomicAdd(pixel + 3, 1.0);
}

//! Writes the primary AOVs of the first sample of a pixel at its first scattering vertex.
void writePrimaryAovs(FilmRecord film, PathState path, float3 albedo, float3 normal, float depth, uint objectId) {
    if (!path.isPrimaryVertex() || !path.hasFlag(pathFlagPrimarySample) || path.hasFlag(pathFlagVolumeGuide))
        return;
    film.albedo[path.pixel] = float4(albedo, 1.0);
    film.normalDepth[path.pixel] = float4(normal, depth);
    film.objectIds[path.pixel] = objectId;
    if (!isNull(film.motion))
        film.motion[path.pixel] = uint2(0, 0);
}

//! The world offset to the frame before of the primary hit of the first sample of a pixel, after its primary AOVs.
void writePrimaryMotion(FilmRecord film, PathState path, float3 offset) {
    if (isNull(film.motion) || !path.isPrimaryVertex() || !path.hasFlag(pathFlagPrimarySample) || path.hasFlag(pathFlagVolumeGuide))
        return;
    film.motion[path.pixel] = uint2(packHalf2(offset.xy), packHalf2(float2(offset.z, 1.0)));
}

//! The camera distance of the point at t on a camera ray, which after transparent hits starts behind the last of them. Behind smooth glass it is
//! the length of the whole path from the camera, the virtual depth along the pixel ray of the surface the glass shows.
float cameraRayDistance(WavefrontFrame frame, PathState path, uint slot, float t) {
    if (path.depth() != 0)
        return path.hasFlag(pathFlagGuideThrough) ? t + length(path.origin - cameraPosition(frame.camera[0])) : t;
    if (lightPathCount(loadLightPath(frame.pool, slot), lightPathTransparentShift) == 0)
        return t;
    return t + max(dot(path.origin - cameraPosition(frame.camera[0]), path.direction), 0.0);
}

//! The depth and object of the first surface of a primary sample that scatters in a thin medium before it; normal and albedo keep those of an earlier frame.
void writePrimarySurfaceDepth(FilmRecord film, PathState path, float depth, uint objectId) {
    if (!path.isPrimaryVertex() || !path.hasFlag(pathFlagPrimarySample) || path.hasFlag(pathFlagVolumeGuide))
        return;
    film.normalDepth[path.pixel].w = depth;
    film.objectIds[path.pixel] = objectId;
    if (!isNull(film.motion))
        film.motion[path.pixel] = uint2(0, 0);
}

//! The demodulation AOVs of a denoised frame at the primary vertex of the first sample of a pixel.
void writeDemodulation(FilmRecord film, PathState path, float3 diffuseAlbedo, float3 specularAlbedo, float roughness) {
    if (film.splitsLighting == 0 || !path.isPrimaryVertex() || !path.hasFlag(pathFlagPrimarySample) || path.hasFlag(pathFlagVolumeGuide))
        return;
    film.demodulation[path.pixel * 2] = float4(diffuseAlbedo, roughness);
    film.demodulation[path.pixel * 2 + 1].xyz = specularAlbedo;
}

//! One atomic per lane: a subgroup append broadcasts its base after a branch, and without maximal reconvergence lanes read it before it is written.
uint appendIndex(AtomicPtr<uint> counter) { return atomicAdd(counter, 1u); }

uint appendKeyed(AtomicPtr<uint> counters, uint key) { return atomicAdd(counters + key, 1u); }

void pushActive(WavefrontFrame frame, uint parity, uint slot) {
    const uint index = appendIndex(frame.queues.counters + counterNextActive);
    activeQueue(frame.queues, parity ^ 1)[index] = slot;
}

void pushShadow(WavefrontFrame frame, uint parity, uint slot) {
    const uint index = appendIndex(frame.queues.counters + counterShadow);
    shadowQueue(frame.queues, parity)[index] = slot;
}

//! The hit record that Extend writes for Shade.
struct PathHit {
    float t;
    float2 barycentrics;
    uint primitive;
    uint kind;
    uint instance;
};

PathHit loadHit(PathPoolRecord pool, uint slot) {
    const uint4 packed = pool.hit[slot];
    const uint instance = pool.hitInstance[slot];
    PathHit hit;
    hit.t = asfloat(packed.x);
    hit.barycentrics = float2(asfloat(packed.y), asfloat(packed.z));
    hit.primitive = packed.w;
    hit.kind = instance >> 30;
    hit.instance = instance & 0x3fffffffu;
    return hit;
}

void storeHit(PathPoolRecord pool, uint slot, PathHit hit) {
    pool.hit[slot] = uint4(asuint(hit.t), asuint(hit.barycentrics.x), asuint(hit.barycentrics.y), hit.primitive);
    pool.hitInstance[slot] = (hit.kind << 30) | (hit.instance & 0x3fffffffu);
}

//! Cycles' continuation probability: the square root of the throughput maximum, which ends dim paths later and so weights the survivors less.
float rouletteSurvival(float4 throughput) { return min(sqrt(max(max(throughput.x, throughput.y), max(throughput.z, throughput.w))), 1.0); }

//! Russian roulette from rouletteStart on, by rouletteSurvival; returns false when the path ends. survival is the chance that the path went on.
bool continuePath(WavefrontFrame frame, inout PathState path, float u, out float survival) {
    survival = 1.0;
    if (path.depth() + 1 >= (frame.settings.x & 0xffu)) {
        if (frame.bounces.w == 0)
            return false;
        path.setFlag(pathFlagFinalRay, true);
        return true;
    }
    if (path.depth() < frame.settings.y)
        return true;
    survival = rouletteSurvival(path.throughput);
    if (u >= survival)
        return false;
    path.throughput /= survival;
    return true;
}
