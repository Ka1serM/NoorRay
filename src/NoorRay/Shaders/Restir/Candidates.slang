import NoorRHI;
import Lights.SgLighting;
import Lights.Lights;
import Lights.Environment;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.PathEvents;
import Wavefront.Media;
import Wavefront.Direct;
import Wavefront.Extend;
import Wavefront.Shade;
import Wavefront.Shadow;
import Wavefront.RadianceCache;
import Bsdf.Principled;
import Common.Math;
import Common.Random;
import Common.Sampling;
import Common.RayCone;
import Common.LinkConstants;
import Materials.Closure;
import Scene.Camera;
import Scene.SceneSurface;
import Spectral.Wavelengths;

//! The candidate events of a path vertex, which pick the random number of the choice: depth * restirEventStride + kind.
static const uint restirEventEmission = 0u;
static const uint restirEventLight = 1u;
static const uint restirEventEnvironment = 2u;
static const uint restirEventSun = 3u;
static const uint restirEventRayLight = 4u;
static const uint restirEventCache = 5u;
static const uint restirEventStride = 8u;

uint4 packSurfaceHit(PathHit hit) { return uint4(asuint(hit.barycentrics.x), asuint(hit.barycentrics.y), hit.primitive, hit.instance); }

float3 cameraForward(CameraRecord camera) { return -normalize(float3(camera.cameraToWorld[0].z, camera.cameraToWorld[1].z, camera.cameraToWorld[2].z)); }

//! The offset in its pixel of the camera ray of the path, as Generate picks it; a shift keeps it in the other pixel, so the shift of a pixel to itself is the path.
float2 cameraSubPixel(WavefrontFrame frame, PathState path) {
    SobolSampler sampler = pathSampler(frame, path, patternCamera);
    return cameraFilmOffset(frame, path, sampler.next4().xy);
}

//! The share of the lens vertex copy among the spatial shifts of a pixel by the circle of confusion at camera depth, floatMax for the environment, as
//! computeDepthOfFieldGatherShiftProbabilities; the rest takes the primary hit reconnection. Its curve has a pole at 5.6 pixels that gives the
//! smallest share below it, where the primary hit reconnection fails for most neighbors, so a circle up to 5.6 pixels takes the copy. The circle
//! of confusion is that of a thin perspective lens; other cameras take the copy alone.
float lensCopyShare(WavefrontFrame frame, CameraRecord camera, float depth) {
    const float radius = camera.aperture.x;
    if (!(radius > 0.0) || camera.meta.x != cameraTypePerspective)
        return 1.0;
    const float focus = camera.projection.z;
    const float pixel = 0.5 * focus / max(camera.projection.x, 1e-6) * length(camera.sensor.xy / float2(frame.film.width, frame.film.height));
    const float film = depth >= floatMax ? radius : abs(radius / depth * (depth - focus));
    const float confusion = film / pixel;
    return confusion <= 5.6 ? 1.0 : clamp(0.2 + 6.2 / (confusion - 5.6), 0.2, 1.0);
}

//! The point or spot light with a radius that is a disk facing the receiver moves with the receiver, so a reconnection to it cannot keep its point.
bool movesWithReceiver(SceneRecord scene, uint index) {
    if (index == environmentLight || index == invalidIndex)
        return false;
    const LightRecord light = scene.lights[index];
    return (light.meta.x == lightTypePoint || light.meta.x == lightTypeSpot) && light.position.w > 0.0 && !isSphereShape(light);
}

//! The cosine between the emitter normal at a point of a light and the direction from the receiver; 1 for a point without a normal.
float lightPointCosine(SceneRecord scene, uint index, float3 point, float3 direction) {
    if (index == environmentLight || index == invalidIndex)
        return 1.0;
    const LightRecord light = scene.lights[index];
    float3 normal;
    switch (light.meta.x) {
    case lightTypePoint:
    case lightTypeSpot:
    case lightTypeSphere:
        if (light.position.w <= 0.0 || (light.meta.x != lightTypeSphere && !isSphereShape(light)))
            return 1.0;
        normal = normalize(point - light.position.xyz);
        break;
    case lightTypeRect:
    case lightTypeDisk:
        normal = light.direction.xyz;
        break;
    case lightTypeDirectional:
        return 1.0;
    default:
        normal = normalize(cross(light.tangent.xyz, light.bitangent.xyz));
        break;
    }
    return abs(dot(normal, direction));
}

//! The target function of the reservoirs: the sum of the components, not the luminance of the reference, so that a chosen sample of one colour
//! scales each component by at most the sum of the weights.
float restirTarget(float3 integrand) { return integrand.x + integrand.y + integrand.z; }

//! An integrand with the clamp of filmValue: a path of length 3 and more is indirect, as the light that x1 scatters is direct.
float3 restirClamped(WavefrontFrame frame, float3 value, uint pathLength) {
    const float3 rgb = max(sanitize(value), 0.0);
    const float limit = pathLength >= 3 ? frame.limits.x : frame.filter.y;
    //! Cycles bounds the sum of the components.
    const float sum = rgb.x + rgb.y + rgb.z;
    return limit <= 0.0 || sum <= limit ? rgb : rgb * (limit / sum);
}

//! The blue-noise dimensions of the resampling decisions: the candidate events, the temporal passes and the spatial steps.
static const uint restirDecisionCandidate = 0x100u;
static const uint restirDecisionTemporal = 0x80u;
static const uint restirDecisionSpatial = 0x90u;

//! CandidateReservoir::addVertex: streams the candidate of a path of the length, clamped as the path tracer clamps it, into the reservoir of the
//! pixel with the weight restirTarget(integrand); true when it is chosen.
bool addCandidate(WavefrontFrame frame, uint pixel, uint event, float3 unclamped, uint pathLength) {
    const RestirRecord restir = frame.restir;
    const float3 integrand = restirClamped(frame, unclamped, pathLength);
    const float weight = restirTarget(integrand);
    if (!(weight > 0.0) || isinf(weight))
        return false;
    restir.totals[pixel] = restir.totals[pixel] + float4(integrand, 0.0);
    float4 candidate = restir.candidates[pixel];
    candidate.w += weight;
    const bool chosen = decisionUniform(frame, pixel, restirDecisionCandidate + event, hashCombine(hashCombine(restir.seed, pixel), event)) * candidate.w < weight;
    if (chosen)
        candidate.xyz = integrand;
    restir.candidates[pixel] = candidate;
    return chosen;
}

//! The reconnection of the path in flight for a chosen candidate whose light vertex has the index length; the caller fills in the light.
RestirReconnection pathReconnection(RestirRecord restir, uint pixel, uint length) {
    RestirReconnection data = restir.paths[pixel];
    data.meta.z = (data.meta.z & ~restirPathLengthMask) | length;
    data.meta.w = invalidIndex;
    data.irradiance = float4(0.0, 0.0, 0.0, 0.0);
    data.light = float4(0.0, 0.0, 0.0, data.light.w);
    return data;
}

//! The reconnection of a primary miss, whose path has no vertex: the sub-pixel and the direction of the camera ray.
RestirReconnection missReconnection(WavefrontFrame frame, PathState path) {
    RestirReconnection data = (RestirReconnection)0;
    data.pixel = float4(cameraSubPixel(frame, path), 1.0, restirWord(frame.restir.paths, path.pixel, restirRowPixel, 3u));
    data.meta = uint4(packOctahedral(-path.direction), 0u, 1u, invalidIndex);
    data.light.w = 1.0;
    data.lens = float4(0.0, 0.0, 0.0, lensCopyShare(frame, frame.camera[0], floatMax));
    return data;
}

//! A light that a ray of the path reaches as the chosen candidate, with its emitter cosine and distance; L = depth + 1 is its vertex. weighted is its light
//! times the throughput after x3 and the MIS weight.
void chooseRayLight(WavefrontFrame frame, PathState path, uint light, float3 radiance, float pdf, float distance, float emitterCosine, bool distant,
                    float3 weighted) {
    const RestirRecord restir = frame.restir;
    const SceneRecord scene = SceneRecord(frame.scene);
    const uint depth = path.depth();
    RestirReconnection data = depth == 0 ? missReconnection(frame, path) : pathReconnection(restir, path.pixel, depth + 1);
    data.meta.w = light;
    if (distant)
        data.meta.z |= restirLightIsDistant;
    if (movesWithReceiver(scene, light))
        data.meta.z |= restirNoReconnection;
    const float geometry = distant ? 1.0 : abs(emitterCosine) / (distance * distance);
    if (depth == 0) {
        data.irradiance = float4(radiance, 0.0);
        if (!distant)
            data.meta.z |= restirNoReconnection;
    } else if (depth == 1) {
        data.secondHit = uint4(asuint(distant ? path.direction : path.origin + path.direction * distance), light);
        data.meta.z |= restirSecondIsLight;
        data.pixel.w *= path.previousPdf * geometry;
        data.irradiance = float4(radiance, pdf * geometry);
        if (path.hasFlag(pathFlagDelta) || !(path.previousPdf > 0.0))
            data.meta.z |= restirNoReconnection;
    } else if (depth == 2) {
        data.pixel.w *= path.previousPdf;
        data.irradiance = float4(radiance, pdf);
        data.light.xy = float2(distant ? floatMax : distance, emitterCosine);
        if (path.hasFlag(pathFlagDelta) || !(path.previousPdf > 0.0))
            data.meta.z |= restirNoReconnection;
    } else
        data.irradiance = float4(weighted, 0.0);
    restir.chosen[path.pixel] = data;
}

//! The analytic lights along the ray before tMax, as lightsAlongRay, one candidate each.
void addRayLightCandidates(WavefrontFrame frame, PathState path, uint lightPath, Wavelengths wavelengths, float tMax) {
    const SceneRecord scene = SceneRecord(frame.scene);
    const bool camera = path.depth() == 0;
    if (camera && (sceneFlags(scene) & sceneFlagCameraLights) == 0)
        return;
    const float4 early = frame.restir.early[path.pixel];
    float start = 0.0;
    for (uint step = 0; step < 4; ++step) {
        const LightHit hit = intersectLights(scene, path.lightSet(), path.origin + path.direction * start, path.direction, tMax - start, camera);
        if (hit.light == invalidIndex)
            break;
        const float distance = start + hit.distance;
        start = distance * (1.0 + 1e-5) + 1e-5;
        if (camera ? (scene.lights[hit.light].linking.z & lightFlagCamera) == 0 : isHiddenFrom(hiddenRays(scene, hit.light), lightPath))
            continue;
        const float pdf =
            lightPdf(scene, path.lightSet(), hit.light, path.origin, path.lightReceiver(), path.direction, distance, hit.emitterCosine);
        const float weight = misWeight(path, pdf);
        const float4 weighted = path.throughput * wavelengths.upsample(hit.radiance) * weight;
        if (addCandidate(frame, path.pixel, path.depth() * restirEventStride + restirEventRayLight + step, wavelengths.toFilm(early * weighted), path.depth() + 1))
            chooseRayLight(frame, path, hit.light, hit.radiance, pdf, distance, hit.emitterCosine, false, wavelengths.toFilm(weighted));
    }
}

//! The environment and the sun that a ray leaving the scene sees, as addMissLight, one candidate each.
void addMissCandidates(WavefrontFrame frame, uint slot, PathState path, uint lightPath, Wavelengths wavelengths, MediumRange range) {
    const SceneRecord scene = SceneRecord(frame.scene);
    writeMissAovs(frame, path, slot, range);
    if (path.depth() == 0 && scene.sceneCenter.w == environmentTransparent)
        countTransparentSample(frame.film, path.pixel);
    if (path.depth() == 0)
        frame.restir.primaries[path.pixel] = float4(0.0, -1.0, spectralMean(path.throughput, wavelengths), asfloat(packOctahedral(-path.direction)));
    const float4 early = frame.restir.early[path.pixel];
    const uint event = path.depth() * restirEventStride;
    float3 environmentSeen = path.depth() == 0 ? backgroundRadiance(scene, path.direction) : environmentRadiance(scene, path.direction);
    if (path.depth() > 0 && isHiddenFrom(hiddenRays(scene, environmentLight), lightPath))
        environmentSeen = float3(0.0, 0.0, 0.0);
    const LightReceiver receiver = path.lightReceiver();
    float4 background = float4(0.0, 0.0, 0.0, 0.0);
    if (any(environmentSeen > 0.0)) {
        const float pdf = lightPdf(scene, path.lightSet(), environmentLight, path.origin, receiver, path.direction, floatMax, 1.0);
        const float weight = misWeight(path, pdf);
        background += wavelengths.upsample(environmentSeen) * weight;
        const float4 weighted = path.throughput * wavelengths.upsample(environmentSeen) * weight;
        if (addCandidate(frame, path.pixel, event + restirEventEnvironment, wavelengths.toFilm(early * weighted), path.depth() + 1))
            chooseRayLight(frame, path, environmentLight, environmentSeen, pdf, floatMax, 1.0, true, wavelengths.toFilm(weighted));
    }
    uint directional;
    const float3 sun = directionalRadiance(scene, path.lightSet(), path.direction, directional);
    if (directional != invalidIndex && path.depth() > 0 && !isHiddenFrom(hiddenRays(scene, directional), lightPath)) {
        const float pdf = lightPdf(scene, path.lightSet(), directional, path.origin, receiver, path.direction, floatMax, 1.0);
        const float weight = misWeight(path, pdf);
        background += wavelengths.upsample(sun) * weight;
        const float4 weighted = path.throughput * wavelengths.upsample(sun) * weight;
        if (addCandidate(frame, path.pixel, event + restirEventSun, wavelengths.toFilm(early * weighted), path.depth() + 1))
            chooseRayLight(frame, path, directional, sun, pdf, floatMax, 1.0, true, wavelengths.toFilm(weighted));
    }
    if (path.hasFlag(pathFlagCacheUpdate)) {
        applyRadianceCachePending(frame.cache, slot);
        updateRadianceCacheEnd(frame.cache, wavelengths, slot, background);
    }
    finishPath(frame.film, path);
}

//! The emission of a hit as candidate, raw at x1 to x3 so that a shift weighs it again, else weighted; the cache light has no light index, so no MIS.
void addEmissionCandidate(WavefrontFrame frame, PathState path, Surface surface, PathHit hit, Wavelengths wavelengths, float4 emission, float weight,
                          float pdf, uint kind, uint light) {
    const RestirRecord restir = frame.restir;
    const uint depth = path.depth();
    const float4 weighted = path.throughput * emission * weight;
    if (!addCandidate(frame, path.pixel, depth * restirEventStride + kind, wavelengths.toFilm(restir.early[path.pixel] * weighted), depth + 1))
        return;
    RestirReconnection data = pathReconnection(restir, path.pixel, depth + 1);
    const float3 raw = wavelengths.toFilm(emission);
    data.meta.w = light;
    if (depth == 0)
        data.irradiance = float4(raw, 0.0);
    else if (depth == 1)
        data.irradiance = float4(raw, pdf * abs(dot(surface.worldNormal, path.direction)) / (hit.t * hit.t));
    else if (depth == 2) {
        data.irradiance = float4(raw, pdf);
        data.light.xy = float2(hit.t, dot(surface.worldNormal, path.direction));
    } else
        data.irradiance = float4(wavelengths.toFilm(weighted), 0.0);
    restir.chosen[path.pixel] = data;
}

//! The x1 to x3 data of the path, as PathTracer::handleHit of Reservoir Splatting. At x2 and x3 the throughput so far moves to early, so that Russian
//! roulette sees the throughput after the scatter at x2 only, as the reset of the reference.
void reachRestirVertex(WavefrontFrame frame, uint slot, inout PathState path, Surface surface, PathHit hit) {
    const RestirRecord restir = frame.restir;
    const uint depth = path.depth();
    const uint pixel = path.pixel;
    if (depth == 0) {
        const CameraRecord camera = frame.camera[0];
        const float3 position = surface.context.position.xyz;
        //! Along the ray from the eye, as cameraRayDistance: the ray of a camera may start on its lens or near plane and moves on past the
        //! transparent hits before x1, and an orthographic ray does not pass the eye.
        const float3 eye = cameraPosition(camera);
        const float distance = max(dot(position - eye, path.direction), 0.0);
        RestirReconnection data = (RestirReconnection)0;
        data.firstHit = packSurfaceHit(hit);
        data.pixel = float4(cameraSubPixel(frame, path), 1.0, 1.0);
        const float depthZ = abs(dot(position - eye, cameraForward(camera)));
        data.lens = float4(0.0, 0.0, 0.0, lensCopyShare(frame, camera, depthZ));
        data.meta = uint4(packOctahedral(-path.direction), 0u, hit.kind == hitKindMesh ? 0u : restirNoReconnection, invalidIndex);
        data.pixel.w = restirWord(restir.paths, pixel, restirRowPixel, 3u);
        data.light.w = 1.0;
        restir.paths[pixel] = data;
        if (hit.kind == hitKindMesh) {
            const float weight = spectralMean(path.throughput, pathWavelengths(SceneRecord(frame.scene), path));
            restir.primaries[pixel] = float4(asfloat(packOctahedral(surface.worldNormal)), distance, weight, asfloat(packOctahedral(-path.direction)));
            restir.primaryClosures[pixel] = frame.pool.closures[slot];
        }
        return;
    }
    if (depth > 2)
        return;
    restir.early[pixel] = restir.early[pixel] * path.throughput;
    path.throughput = float4(1.0, 1.0, 1.0, 1.0);
    const bool delta = path.hasFlag(pathFlagDelta) || !(path.previousPdf > 0.0) || hit.kind != hitKindMesh;
    if (depth == 1) {
        setRestirRow(restir.paths, pixel, restirRowSecondHit, packSurfaceHit(hit));
        setRestirWord(restir.paths, pixel, restirRowPixel, 3u,
                      restirWord(restir.paths, pixel, restirRowPixel, 3u) * path.previousPdf * abs(dot(surface.worldNormal, path.direction)) / (hit.t * hit.t));
    } else
        setRestirWord(restir.paths, pixel, restirRowPixel, 3u, restirWord(restir.paths, pixel, restirRowPixel, 3u) * path.previousPdf);
    if (delta)
        addRestirFlags(restir.paths, pixel, restirNoReconnection);
}

//! The NEE of a vertex: the light point and pdf wait for the shadow ray, which adds the candidate when it arrives.
void queueRestirLight(WavefrontFrame frame, PathState path, LightSample light, float3 position, float4 contribution, bool evaluated) {
    const SceneRecord scene = SceneRecord(frame.scene);
    const Wavelengths wavelengths = pathWavelengths(scene, path);
    const uint depth = path.depth();
    const bool distant = light.distance >= floatMax;
    const float3 point = position + light.direction * light.distance;
    const float cosine = distant ? 1.0 : lightPointCosine(scene, light.light, point, light.direction);
    uint flags = restirLightIsNee | (distant ? restirLightIsDistant : 0u) | (light.delta ? restirLightIsDelta : 0u)
                 | (evaluated ? restirLightIsEvaluated : 0u) | (movesWithReceiver(scene, light.light) ? restirNoReconnection : 0u);
    RestirPendingLight pending;
    pending.integrand = float4(wavelengths.toFilm(contribution), float(depth));
    pending.vertex = uint4(asuint(distant ? light.direction : point), light.light);
    const float pdf = depth == 0 && !distant && !light.delta ? light.pdf * cosine / (light.distance * light.distance) : light.pdf;
    pending.irradiance = float4(light.radiance, pdf);
    pending.light = float4(light.distance, cosine, light.selection, asfloat(flags));
    frame.restir.pending[path.pixel] = pending;
}

//! The shadow ray of the NEE of the pixel arrived: its light is a candidate, with the emission that the material kernels may have put in since.
void addRestirLight(WavefrontFrame frame, uint slot, PathState path, float4 origin, float3 direction) {
    const RestirRecord restir = frame.restir;
    const SceneRecord scene = SceneRecord(frame.scene);
    const Wavelengths wavelengths = pathWavelengths(scene, path);
    const RestirPendingLight pending = restir.pending[path.pixel];
    const uint depth = uint(pending.integrand.w);
    const float4 arrived = frame.pool.shadowRadiance[slot];
    //! The media of the last segment of the shadow ray, as addShadowLight; a shift traces its own segment to the light again.
    float4 transmittance = float4(1.0, 1.0, 1.0, 1.0);
    if (hasVolumes && scene.counts.w != 0)
        transmittance = mediumTransmittance(scene, origin.xyz, direction, origin.w, wavelengths, raySeed(frame, path, 5));
    const float3 contribution = wavelengths.toFilm(arrived * transmittance);
    if (!addCandidate(frame, path.pixel, depth * restirEventStride + restirEventLight, wavelengths.toFilm(restir.early[path.pixel]) * contribution, depth + 2))
        return;
    RestirReconnection data = pathReconnection(restir, path.pixel, depth + 2);
    const uint flags = asuint(pending.light.w);
    data.meta.z |= flags;
    data.meta.w = pending.vertex.w;
    float3 radiance = pending.irradiance.xyz;
    if ((flags & restirLightIsEvaluated) != 0)
        radiance *= select(pending.integrand.xyz > 0.0, wavelengths.toFilm(arrived) / max(pending.integrand.xyz, 1e-30), float3(0.0, 0.0, 0.0));
    if (depth == 0) {
        data.secondHit = pending.vertex;
        data.meta.z |= restirSecondIsLight;
        data.pixel.w *= pending.irradiance.w;
        data.irradiance = float4(radiance, pending.irradiance.w);
    } else if (depth == 1) {
        data.meta.y = packOctahedral(direction);
        //! The segment from x2 to the light stays in a shift, so its media stay with the light.
        data.irradiance = float4(radiance * spectralMean(transmittance, wavelengths), pending.irradiance.w);
        data.light.xyz = pending.light.xyz;
        data.pixel.w *= pending.irradiance.w;
    } else
        data.irradiance = float4(contribution, 0.0);
    restir.chosen[path.pixel] = data;
}

//! The media that a ray of the path passed: with delta tracking, the pdf of x2 holds the transmittance of x1 to x2, for the Jacobian of a shift; without,
//! the integrand holds it, and the segment from x2 to x3, which a shift keeps, leaves it in light.w. The camera segment belongs to the pixel.
void crossRestirMedium(WavefrontFrame frame, PathState path, MediumRange range, float tEnd, Wavelengths wavelengths, bool scatters, float kept) {
    const RestirRecord restir = frame.restir;
    const uint depth = path.depth();
    if (!scatters && depth == 2)
        setRestirWord(restir.paths, path.pixel, restirRowLight, 3u, kept);
    if (!scatters || depth != 1)
        return;
    const SceneRecord scene = SceneRecord(frame.scene);
    const float4 transmittance =
        transmittanceBetween(scene, range, path.origin, path.direction, 0.0, tEnd, wavelengths, hashCombine(raySeed(frame, path, 10), depth));
    setRestirWord(restir.paths, path.pixel, restirRowPixel, 3u, restirWord(restir.paths, path.pixel, restirRowPixel, 3u) * spectralMean(transmittance, wavelengths));
}

//! Reservoir Splatting's initial candidates: the path tracer streams every light that a path finds into the candidate reservoir of its pixel.
struct RestirEvents : IPathEvents {
    static bool film() { return true; }
    static Wavelengths wavelengths(SceneRecord scene, PathState path) { return pathWavelengths(scene, path); }
    static void rayLights(WavefrontFrame frame, uint slot, inout PathState path, uint lightPath, Wavelengths wavelengths, float tMax) {
        addRayLightCandidates(frame, path, lightPath, wavelengths, tMax);
    }
    static void hitDistance(WavefrontFrame frame, PathState path, float t) { splitHitDistance(frame.film, path, t); }
    static void crossMedium(WavefrontFrame frame, PathState path, MediumRange range, float tEnd, Wavelengths wavelengths, bool scatters, float kept) {
        crossRestirMedium(frame, path, range, tEnd, wavelengths, scatters, kept);
    }
    static void miss(WavefrontFrame frame, uint slot, inout PathState path, uint lightPath, Wavelengths wavelengths, MediumRange range) {
        addMissCandidates(frame, slot, path, lightPath, wavelengths, range);
    }
    static void end(WavefrontFrame frame, PathState path) { finishPath(frame.film, path); }
    static void holdout(WavefrontFrame frame, uint slot, PathState path, float3 view, float distance, uint instance) {
        if (path.depth() == 0)
            countTransparentSample(frame.film, path.pixel);
        writePrimaryAovs(frame.film, path, float3(0.0, 0.0, 0.0), view, distance, instance);
        finishPath(frame.film, path);
    }
    static void reach(WavefrontFrame frame, uint slot, inout PathState path, Surface surface, PathHit hit) { reachRestirVertex(frame, slot, path, surface, hit); }
    static bool vertex(WavefrontFrame frame, uint slot, inout PathState path, Surface surface, PathHit hit, PackedClosure closure, Wavelengths wavelengths,
                       float4 emission, float emissionWeight, float emissionPdf, float4 cached, bool ends) {
        if (any(emission > 0.0))
            addEmissionCandidate(frame, path, surface, hit, wavelengths, emission, emissionWeight, emissionPdf, restirEventEmission, surface.light);
        if (any(cached > 0.0))
            addEmissionCandidate(frame, path, surface, hit, wavelengths, cached, 1.0, 0.0, restirEventCache, invalidIndex);
        return !ends;
    }
    static void splitSubsurface(WavefrontFrame frame, PathState path, float probability) {
        if (path.depth() <= 1 && probability > 0.0)
            addRestirFlags(frame.restir.paths, path.pixel, restirNoReconnection);
    }
    static float4 bsdfPattern(WavefrontFrame frame, PathState path) { return bouncePattern(frame, path, 1); }
    static LightReceiver receiver(WavefrontFrame frame, PathState path, PrincipledBsdf bsdf, Surface surface) {
        return depthReceiver(frame, path, bsdf.lightReceiver(-path.direction));
    }
    static bool lights(WavefrontFrame frame, PathState path) { return true; }
    static bool lastVertex(WavefrontFrame frame, PathState path) { return isLastVertex(frame, path); }
    static void scatter(WavefrontFrame frame, uint parity, uint slot, PathState path, Surface surface, PrincipledBsdf bsdf, Wavelengths wavelengths,
                        BsdfSample sample, float diffuseFraction, RayCone cone, float roulette, bool updates) {
        if (path.depth() == 1)
            recordView<uint>(frame.restir.paths)[(path.pixel * restirRows + restirRowMeta) * 4u + 1u] = packOctahedral(sample.direction);
        scatterFilmPath(frame, parity, slot, path, surface, bsdf, wavelengths, sample, diffuseFraction, cone, roulette, updates);
    }
    static void queueShadow(WavefrontFrame frame, uint parity, uint slot, PathState path, LightSample light, float3 position, float4 u, BsdfValue value,
                            float diffuseFraction, float4 local, float4 contribution, bool evaluated) {
        queueRestirLight(frame, path, light, position, contribution, evaluated);
        writeShadowRay(frame, parity, slot, SceneRecord(frame.scene), path, light, position, diffuseFraction, contribution, evaluated);
    }
    //! The light sample of a scatter in a medium goes to the film.
    static void arrive(WavefrontFrame frame, uint slot, PathState path, float4 origin, float3 direction) {
        if (recordView<float>(frame.restir.pending)[path.pixel * 16u + 3u] < 0.0)
            addShadowLight(frame, slot, path, origin, direction);
        else
            addRestirLight(frame, slot, path, origin, direction);
    }
};

//! Per pixel before the paths: an empty candidate reservoir and no throughput moved out of the path yet.
void beginRestirPixel(WavefrontFrame frame, uint pixel) {
    const RestirRecord restir = frame.restir;
    restir.candidates[pixel] = float4(0.0, 0.0, 0.0, 0.0);
    restir.totals[pixel] = float4(0.0, 0.0, 0.0, 0.0);
    restir.early[pixel] = float4(1.0, 1.0, 1.0, 1.0);
    restir.primaries[pixel] = float4(0.0, -2.0, 0.0, 0.0);
    setRestirRow(restir.chosen, pixel, restirRowMeta, uint4(0u, 0u, restirNoReconnection, invalidIndex));
    setRestirRow(restir.paths, pixel, restirRowLens, float4(0.0, 0.0, 0.0, lensCopyShare(frame, frame.camera[0], floatMax)));
    setRestirWord(restir.paths, pixel, restirRowPixel, 3u, 1.0);
    setRestirWord(restir.paths, pixel, restirRowLight, 3u, 1.0);
}

//! InitialCandidates of Reservoir Splatting: the path reservoir of one candidate reservoir; without reuse the film takes the sum of the candidates,
//! which the reservoir only estimates.
void resolveRestirPixel(WavefrontFrame frame, uint pixel) {
    const RestirRecord restir = frame.restir;
    const float4 candidate = restir.candidates[pixel];
    const float target = restirTarget(candidate.xyz);
    const float contributionWeight = target > 0.0 ? candidate.w / target : 0.0;
    restir.reservoirs[pixel] = float4(candidate.xyz, candidate.w);
    restir.reservoirPixels[pixel] = float4(restirRow(restir.chosen, pixel, restirRowPixel).xy, 1.0, 0.0);
    if (restir.spatial == 0 && restir.temporal == 0)
        splatRadiance(frame.film, pixel, sanitize(restir.totals[pixel].xyz));
}
