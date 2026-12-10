import NoorRHI;
import Lights.SgLighting;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.Queues;
import Wavefront.Media;
import Wavefront.Direct;
import Wavefront.Shadow;
import Wavefront.RadianceCache;
import Bsdf.Principled;
import Common.Math;
import Common.Random;
import Common.LinkConstants;
import Common.Sampling;
import Lights.Lights;
import Lights.Environment;
import Scene.Gaussians;
import Scene.Camera;
import Scene.SceneSurface;
import Spectral.Wavelengths;
import Raster.VisibilityBuffer;
import Materials.Material;
import Materials.Graph;
import Common.RayCone;
import Wavefront.PathEvents;

//! Accepts opaque-material triangles of non-opaque meshes, and alpha-tested ones that are not clear: Shade decides a partly transparent hit, so its
//! emission adds every time instead of by chance. Opacity is that of the nearest accepted hit, which traversal commits.
struct SurfaceFilter : IHitFilter {
    WavefrontFrame frame;
    SceneRecord scene;
    float3 direction;
    float4 rayType;
    uint seed;
    float time;
    float t;
    float opacity;

    [mutating]
    HitVerdict filter(RayCandidate candidate) {
        const MaterialRecord material = scene.materials[triangleMaterial(scene, candidate.instanceId, candidate.primitiveIndex)];
        float hitOpacity = 1.0;
        if (hasAlphaTest && (material.flags & materialFlagAlphaTest) != 0) {
            hitOpacity = alphaHitOpacity(frame, scene, material, candidate, direction, rayType, seed, time);
            if (hitOpacity <= 0.0 && (material.flags & materialFlagEmissive) == 0)
                return HitVerdict.Ignore;
        }
        if (candidate.t < t) {
            t = candidate.t;
            opacity = hitOpacity;
        }
        return HitVerdict.Accept;
    }
};

//! Tests Gaussians stochastically and keeps the nearest accepted peak. With commits, an accepted Gaussian commits its proxy entry, so traversal culls
//! every proxy that the ray enters later, though such a proxy can hold a nearer peak: that pass only bounds the peak, and a pass without commits
//! below the bound makes it exact.
struct GaussianFilter : IHitFilter {
    SceneRecord scene;
    uint seed;
    bool commits;
    float t;
    uint cloud;
    uint gaussian;

    [mutating]
    HitVerdict filter(RayCandidate candidate) {
        const GaussianCandidate tested = testGaussian(scene, candidate, 0.0, t, seed);
        if (!tested.accepted)
            return HitVerdict.Ignore;
        t = tested.t;
        cloud = candidate.instanceId;
        gaussian = tested.gaussian;
        return commits ? HitVerdict.Accept : HitVerdict.Ignore;
    }
};

//! Whether light reaches a fog point along a ray: the fog points trace their own shadow rays, with the alpha choices of a shadow ray.
bool isFogLightVisible(WavefrontFrame frame, SceneRecord scene, float3 origin, float3 direction, float tMax, uint seed, float time) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = tMax;
    ShadowFilter filter;
    filter.frame = frame;
    filter.scene = scene;
    filter.direction = direction;
    filter.rayType = float4(0.0, 1.0, 0.0, 0.0);
    filter.seed = seed;
    filter.time = time;
    RayHit hit;
    if (traceRayInline(scene.tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | meshRayFlags, instanceMaskShadow, ray, time, filter, hit))
        return false;
    if (!litGaussians)
        return true;
    GaussianShadowFilter gaussians;
    gaussians.scene = scene;
    gaussians.seed = seed;
    gaussians.tMax = tMax;
    return !traceRayInline(scene.gaussianTlas, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0xffu, ray, gaussians, hit);
}

bool isAlphaTested(SceneRecord scene, uint instance, uint primitive) {
    return (scene.materials[triangleMaterial(scene, instance, primitive)].flags & materialFlagAlphaTest) != 0;
}

float misWeight(PathState path, float lightPdf) {
    if (path.hasFlag(pathFlagDelta) || path.previousPdf <= 0.0)
        return 1.0;
    return powerHeuristic(path.previousPdf, lightPdf);
}

//! Emission of analytic area lights that the ray passes before tMax. Lights do not occlude, and volumes do not attenuate them.
float4 lightsAlongRay(WavefrontFrame frame, SceneRecord scene, PathState path, uint lightPath, Wavelengths wavelengths, float tMax) {
    float4 total = float4(0.0, 0.0, 0.0, 0.0);
    const bool camera = path.depth() == 0;
    if (camera && (sceneFlags(scene) & sceneFlagCameraLights) == 0)
        return total;
    float start = 0.0;
    for (uint step = 0; step < 4; ++step) {
        const LightHit hit = intersectLights(scene, path.lightSet(), path.origin + path.direction * start, path.direction, tMax - start, camera);
        if (hit.light == invalidIndex)
            break;
        const float distance = start + hit.distance;
        start = distance * (1.0 + 1e-5) + 1e-5;
        if (camera ? (scene.lights[hit.light].linking.z & lightFlagCamera) == 0
                   : isHiddenFrom(hiddenRays(scene, hit.light), lightPath))
            continue;
        const float pdf =
            lightPdf(scene, path.lightSet(), hit.light, path.origin, path.lightReceiver(), path.direction, distance, hit.emitterCosine);
        total += wavelengths.upsample(hit.radiance) * misWeight(path, pdf);
    }
    return total;
}

//! Cycles' volume direct light: segment points by one-sample MIS of equiangular sampling towards a light and an exponential of the majorant on the segment.
//! As in Cycles, the light tree picks one light for the whole segment, which every point lights, so the equiangular sampling always aims at the light
//! that the points take; a distant light leaves the segment to distance sampling.
struct VolumeDirect {
    bool active;
    bool mis;
    bool equiangular;
    Equiangular sampler;
    float u;
    //! The segment that the light tree saw from origin along direction, empty when the points pick their own lights.
    float2 segment;
    uint light;
    float selection;
};

//! active false leaves the direct light to the scatter of delta tracking in ShadeMedium.
//! byPower is that of the receiver of the scatter, which the MIS of its phase sample sees.
VolumeDirect planVolumeDirect(SceneRecord scene, MediumRange range, float3 origin, float3 direction, float2 pointU, float4 lightU, bool active, bool byPower) {
    VolumeDirect plan;
    plan.active = active;
    plan.mis = false;
    plan.equiangular = false;
    plan.u = pointU.x;
    plan.segment = float2(0.0, 0.0);
    plan.light = invalidIndex;
    plan.selection = 0.0;
    if (!plan.active || range.volume >= scene.counts.w || !(range.tEnd > range.tStart))
        return plan;
    plan.segment = float2(range.tStart, range.tEnd);
    LightReceiver receiver = segmentReceiver(direction, plan.segment);
    receiver.byPower = byPower;
    plan.light = selectLight(scene, scene.volumes[range.volume].kind >> lightSetShift, origin, receiver, lightU.w, plan.selection);
    if (plan.light == invalidIndex)
        return plan;
    const float3 middle = origin + direction * (0.5 * (range.tStart + range.tEnd));
    const LightSample light = sampleLight(scene, plan.light, middle, lightU.xyz);
    if (light.pdf <= 0.0 || light.distance >= floatMax)
        return plan;
    plan.sampler = makeEquiangular(origin, direction, middle + light.direction * light.distance, range.tStart, range.tEnd);
    plan.mis = plan.sampler.isValid();
    plan.equiangular = plan.mis && pointU.y >= 0.5;
    return plan;
}

//! The camera segment lights several points, since its fog light is seen directly and one gobo-lit point per frame leaves most pixels dark.
static const uint mediumCameraPoints = 2;

uint mediumPointCount(PathState path) { return path.depth() == 0 ? mediumCameraPoints : 1; }

//! Point i of count: the segment random in stratum i, and the light randoms rotated by a rank-1 lattice, so each point alone is unbiased.
VolumeDirect stratifyMediumPoint(VolumeDirect plan, uint point, uint count) {
    plan.u = (float(point) + plan.u) / float(count);
    return plan;
}

float4 rotateMediumLightU(float4 u, uint point) { return frac(u + float(point) * float4(0.7548777, 0.5698403, 0.6180340, 0.4142136)); }

//! The segment point and its light toward one light sample, before the shadow ray; contribution is zero when there is nothing to trace.
struct MediumLight {
    float4 emission;
    float4 contribution;
    float3 position;
    float3 direction;
    float distance;
    float diffuseFraction;
};

//! ends is set when no phase sample of the segment can find the light, which then takes the full weight.
MediumLight sampleMediumLight(SceneRecord scene, PathState path, Wavelengths wavelengths, MediumRange range, VolumeDirect plan, float4 u, uint seed,
                              bool ends) {
    MediumLight result = (MediumLight)0;
    result.diffuseFraction = 1.0;
    const float opticalDepth = range.majorant * (range.tEnd - range.tStart);
    const float mass = opticalDepth < 1e-4 ? opticalDepth * (1.0 - 0.5 * opticalDepth) : 1.0 - exp(-opticalDepth);
    float equiangularPdf = 0.0;
    float t = plan.equiangular ? clamp(plan.sampler.sample(plan.u, equiangularPdf), range.tStart, range.tEnd)
                               : range.tStart - log(1.0 - plan.u * mass) / range.majorant;
    t = min(t, range.tEnd);
    const float distancePdf = range.majorant * exp(-range.majorant * (t - range.tStart)) / mass;
    if (plan.mis && !plan.equiangular)
        equiangularPdf = plan.sampler.pdf(t);
    //! One-sample MIS picks each strategy half the time, so the power heuristic weight over the chosen pdf is 2 pdf / (sum of squares).
    const float chosen = plan.equiangular ? equiangularPdf : distancePdf;
    const float pointWeight = plan.mis ? 2.0 * chosen / (distancePdf * distancePdf + equiangularPdf * equiangularPdf) : 1.0 / distancePdf;
    if (!(pointWeight > 0.0) || isinf(pointWeight))
        return result;
    const MediumPoint point = trackToPoint(scene, range, path.origin, path.direction, t, wavelengths, seed);
    result.emission = path.throughput * point.transmittance * point.medium.emission * pointWeight;
    if (point.medium.volume == invalidIndex)
        return result;
    const VolumeRecord volume = scene.volumes[point.medium.volume];
    result.position = path.origin + path.direction * t;
    LightSample light = emptyLightSample();
    if (plan.segment.y > plan.segment.x) {
        if (plan.light != invalidIndex) {
            light = sampleLight(scene, plan.light, result.position, u.xyz);
            light.pdf *= plan.selection;
        }
    } else
        light = sampleLights(scene, volume.kind >> lightSetShift, result.position, mediumReceiver(), u);
    if (light.pdf <= 0.0 || all(light.radiance <= 0.0) || !lightReachesBounce(scene, light.light, path.depth())
        || (hiddenRays(scene, light.light) & lightHiddenVolumeScatter) != 0)
        return result;
    PhaseScatter phase;
    phase.direction = path.direction;
    phase.g = volume.boundsMax.w;
    phase.alpha = volume.draineAlpha;
    phase.albedo = float4(1.0, 1.0, 1.0, 1.0);
    const BsdfValue value = phase.evaluateScatter(light.direction, result.diffuseFraction);
    const float weight = pointWeight * (light.delta || ends || !lightTakesMis(scene, light.light) ? 1.0 : powerHeuristic(light.pdf, value.pdf)) / light.pdf;
    const float4 contribution = path.throughput * point.transmittance * point.medium.scattering * value.value * wavelengths.upsample(light.radiance) * weight;
    if (all(contribution <= 0.0) || !isFiniteValue(contribution.xyz) || isnan(contribution.w) || isinf(contribution.w))
        return result;
    result.contribution = contribution;
    result.direction = light.direction;
    result.distance = castsShadow(scene, light.light) ? shadowDistance(light.distance) : 0.0;
    return result;
}

//! The medium range of the whole camera ray of a ray that continues behind transparent hits, from the camera to tEnd of the ray; the guides then
//! match those of the pixels beside a transparent card. offset is the camera distance of the ray origin.
MediumRange cameraMediumRange(WavefrontFrame frame, SceneRecord scene, MediumRange range, PathState path, float offset, float tEnd) {
    return offset > 0.0 ? mediumRange(scene, path.origin - path.direction * offset, path.direction, offset + tEnd) : range;
}

//! The primary AOVs of a miss: in fog, the guides of the middle of the fog, so the denoiser filters the fog light of the pixel.
void writeMissAovs(WavefrontFrame frame, PathState path, uint slot, MediumRange range) {
    const FilmRecord film = frame.film;
    const float offset = cameraRayDistance(frame, path, slot, 0.0);
    const MediumRange camera = cameraMediumRange(frame, SceneRecord(frame.scene), range, path, offset, hasMedium(range) ? range.tEnd : 0.0);
    if (!hasMedium(camera)) {
        writePrimaryAovs(film, path, float3(0.0, 0.0, 0.0), -path.direction, 0.0, invalidIndex);
        return;
    }
    writePrimaryAovs(film, path, float3(1.0, 1.0, 1.0), -path.direction, 0.5 * (camera.tStart + camera.tEnd), invalidIndex);
    writeDemodulation(film, path, float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0), 1.0);
}

//! The guides of the first sample of a pixel whose camera ray passes a medium that lets less than half through before the first surface.
void writeMediumGuide(WavefrontFrame frame, SceneRecord scene, MediumRange range, inout PathState path, uint slot, float tEnd) {
    const FilmRecord film = frame.film;
    if (film.splitsLighting == 0 || path.depth() != 0 || !path.hasFlag(pathFlagPrimarySample))
        return;
    const float offset = cameraRayDistance(frame, path, slot, 0.0);
    const MediumGuide guide = mediumGuide(scene, cameraMediumRange(frame, scene, range, path, offset, tEnd), path.origin - path.direction * offset,
                                          path.direction, offset + tEnd);
    if (!(guide.t > 0.0))
        return;
    writePrimaryAovs(film, path, guide.albedo, -path.direction, guide.t, invalidIndex);
    writeDemodulation(film, path, guide.albedo, float3(0.0, 0.0, 0.0), 1.0);
    path.setFlag(pathFlagVolumeGuide, true);
}

//! The mean emission of the segment points, which a path that does not scatter in the medium adds; LightMedium traces their light.
float4 mediumSegmentEmission(WavefrontFrame frame, SceneRecord scene, PathState path, Wavelengths wavelengths, MediumRange range, VolumeDirect plan, float4 u) {
    const uint count = mediumPointCount(path);
    float4 emission = float4(0.0, 0.0, 0.0, 0.0);
    for (uint point = 0; point < count; ++point)
        emission += sampleMediumLight(scene, path, wavelengths, range, stratifyMediumPoint(plan, point, count), rotateMediumLightU(u, point),
                                      hashCombine(raySeed(frame, path, 7), point), true).emission / float(count);
    return emission;
}

//! Lights the segment points with their own shadow rays, as the path may still shade the surface behind.
void lightMediumSegment(WavefrontFrame frame, SceneRecord scene, PathState path, Wavelengths wavelengths, MediumRange range, VolumeDirect plan, float4 u,
                        bool scatters) {
    const bool ends = !scatters || isLastVertex(frame, path);
    const uint count = mediumPointCount(path);
    float4 contribution = float4(0.0, 0.0, 0.0, 0.0);
    for (uint point = 0; point < count; ++point) {
        const MediumLight light = sampleMediumLight(scene, path, wavelengths, range, stratifyMediumPoint(plan, point, count), rotateMediumLightU(u, point),
                                                    hashCombine(raySeed(frame, path, 7), point), ends);
        if (all(light.contribution <= 0.0)
            || !isFogLightVisible(frame, scene, light.position, light.direction, light.distance, hashCombine(raySeed(frame, path, 8), point), lightTime))
            continue;
        contribution += light.contribution / float(count)
                        * mediumTransmittance(scene, light.position, light.direction, light.distance, wavelengths, hashCombine(raySeed(frame, path, 9), point));
    }
    if (all(contribution <= 0.0))
        return;
    const float3 film = filmValue(frame, wavelengths, contribution * restirEarly(frame, path.pixel), path.depth() > 0);
    splatRadiance(frame.film, path.pixel, film);
}

//! The fog light job of a path in the shadow origin of its slot, which is free until Shade: the end of the ray, whether the path scatters, and w 1.
float4 mediumJob(float tEnd, bool scatters) { return float4(tEnd, scatters ? 1.0 : 0.0, 0.0, 1.0); }

//! The plan of the segment from the state of the path before Extend; its throughput is in the shadow radiance of the slot.
VolumeDirect planMediumSegment(WavefrontFrame frame, SceneRecord scene, PathState path, MediumRange range) {
    return planVolumeDirect(scene, range, path.origin, path.direction, bouncePattern(frame, path, 2).xy, bouncePattern(frame, path, 3), true,
                            depthReceiver(frame, path, mediumReceiver()).byPower);
}

//! Traces the fog light of the segment that Extend left in the slot, apart from Extend so that its shadow rays do not weigh on the registers of Extend.
void lightMediumPath(WavefrontFrame frame, uint parity, uint index) {
    const uint slot = activeQueue(frame.queues, parity)[index];
    const float4 job = frame.pool.shadowOrigin[slot];
    if (job.w == 0.0)
        return;
    PathState path = loadPath(frame.pool, slot);
    path.throughput = frame.pool.shadowRadiance[slot];
    const SceneRecord scene = SceneRecord(frame.scene);
    lightTime = pathTime(frame, path);
    const MediumRange range = mediumRange(scene, path.origin, path.direction, job.x);
    lightMediumSegment(frame, scene, path, pathWavelengths(scene, path), range, planMediumSegment(frame, scene, path, range), bouncePattern(frame, path, 3),
                       job.y != 0.0);
}

//! The light of the environment and the sun that a path tracer ray finds when it leaves the scene, which ends the path.
void addMissLight(WavefrontFrame frame, uint slot, inout PathState path, uint lightPath, Wavelengths wavelengths, MediumRange range) {
    const SceneRecord scene = SceneRecord(frame.scene);
    writeMissAovs(frame, path, slot, range);
    if (path.depth() == 0 && scene.sceneCenter.w == environmentTransparent)
        countTransparentSample(frame.film, path.pixel);
    float3 environmentSeen = path.depth() == 0 ? backgroundRadiance(scene, path.direction) : environmentRadiance(scene, path.direction);
    if (path.depth() > 0 && isHiddenFrom(hiddenRays(scene, environmentLight), lightPath))
        environmentSeen = float3(0.0, 0.0, 0.0);
    float4 background = wavelengths.upsample(environmentSeen)
                        * misWeight(path, lightPdf(scene, path.lightSet(), environmentLight, path.origin, path.lightReceiver(),
                                                   path.direction, floatMax, 1.0));
    uint directional;
    const float3 sun = directionalRadiance(scene, path.lightSet(), path.direction, directional);
    if (directional != invalidIndex && path.depth() > 0 && !isHiddenFrom(hiddenRays(scene, directional), lightPath))
        background += wavelengths.upsample(sun)
                      * misWeight(path, lightPdf(scene, path.lightSet(), directional, path.origin, path.lightReceiver(),
                                                 path.direction, floatMax, 1.0));
    addRadiance(frame, path, wavelengths, path.throughput * background);
    if (path.hasFlag(pathFlagCacheUpdate)) {
        applyRadianceCachePending(frame.cache, slot);
        updateRadianceCacheEnd(frame.cache, wavelengths, slot, background);
    }
    finishPath(frame.film, path);
}

void extendPath<E : IPathEvents>(WavefrontFrame frame, uint parity, uint index) {
    const uint slot = activeQueue(frame.queues, parity)[index];
    PathState path = loadPath(frame.pool, slot);
    const SceneRecord scene = SceneRecord(frame.scene);
    if (hasVolumes && scene.counts.w != 0)
        frame.pool.shadowOrigin[slot] = float4(0.0, 0.0, 0.0, 0.0);
    if (isDeadPath(path)) {
        frame.pool.pathBin[slot] = invalidIndex;
        pushFree(frame, slot);
        return;
    }
    const Wavelengths wavelengths = E.wavelengths(scene, path);
    const uint lightPath = loadLightPath(frame.pool, slot);

    RayDesc ray;
    ray.Origin = path.origin;
    ray.Direction = path.direction;
    ray.TMin = 0.0;
    ray.TMax = path.depth() == 0 ? cameraFarDistance(frame.camera[0], path.origin, path.direction) : floatMax;
    SurfaceFilter filter;
    filter.frame = frame;
    filter.scene = scene;
    filter.direction = path.direction;
    filter.rayType = graphRayType(path.depth() == 0, false, lightPath);
    filter.seed = raySeed(frame, path, opacitySalt(frame.pool, slot));
    filter.time = pathTime(frame, path);
    lightTime = filter.time;
    filter.t = floatMax;
    filter.opacity = 1.0;
    RayHit meshHit = (RayHit)0;
    RasterCoverage coverage = RasterCoverage.NeedsTrace;
    if (path.hasFlag(pathFlagRasterPrimary)) {
        path.setFlag(pathFlagRasterPrimary, false);
        const uint2 pixel = uint2(path.pixel % frame.film.width, path.pixel / frame.film.width);
        coverage = loadRasterHit(frame.raster, scene, pixel, path.origin, path.direction, meshHit);
    }
    const bool found = coverage == RasterCoverage.NeedsTrace ? traceRayInline(scene.tlas, meshRayFlags, rayInstanceMask(lightPath, path.depth() == 0), ray, filter.time, filter, meshHit)
                                                             : coverage == RasterCoverage.Mesh;
    //! Gaussians trace after the surfaces, bounded by them, with back faces culled so each proxy is tested once, where the ray enters it. A proxy
    //! encloses its peak, so the second pass up to the bound of the first tests every proxy with a nearer peak; the hash of the seed accepts the same
    //! Gaussians in both, so the nearest accepted peak does not depend on traversal order.
    GaussianFilter gaussians;
    gaussians.scene = scene;
    gaussians.seed = segmentSeed(frame, path, lightPath, 0);
    gaussians.commits = true;
    gaussians.t = floatMax;
    gaussians.cloud = invalidIndex;
    gaussians.gaussian = 0;
    if (hasGaussians) {
        ray.TMax = found ? meshHit.t : ray.TMax;
        gaussians.t = ray.TMax;
        RayHit gaussianHit;
        if (traceRayInline(scene.gaussianTlas, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0xffu, ray, gaussians, gaussianHit)) {
            gaussians.commits = false;
            ray.TMax = gaussians.t;
            traceRayInline(scene.gaussianTlas, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0xffu, ray, gaussians, gaussianHit);
        }
    }

    PathHit hit;
    hit.t = found ? meshHit.t : floatMax;
    hit.kind = found ? hitKindMesh : hitKindMiss;
    hit.instance = found ? meshHit.instanceId : 0;
    hit.primitive = found ? meshHit.primitiveIndex : 0;
    hit.barycentrics = found ? meshHit.barycentrics : float2(0.0, 0.0);
    path.setFlag(pathFlagAlphaCandidate, false);
    if (hasAlphaTest && coverage == RasterCoverage.Mesh && isAlphaTested(scene, hit.instance, hit.primitive))
        path.setFlag(pathFlagAlphaCandidate, true);
    if (hasAlphaTest && coverage == RasterCoverage.NeedsTrace && found && filter.opacity < 1.0)
        path.setFlag(pathFlagAlphaCandidate, true);
    if (hasGaussians && gaussians.cloud != invalidIndex) {
        hit.t = gaussians.t;
        hit.kind = hitKindGaussian;
        hit.instance = gaussians.cloud;
        hit.primitive = gaussians.gaussian;
        hit.barycentrics = float2(0.0, 0.0);
        path.setFlag(pathFlagAlphaCandidate, false);
    }

    if (path.depth() == 1)
        E.hitDistance(frame, path, hit.t);
    E.rayLights(frame, slot, path, lightPath, wavelengths, hit.t);

    const MediumRange range = hasVolumes && scene.counts.w != 0 ? mediumRange(scene, path.origin, path.direction, hit.t) : (MediumRange)0;
    //! An alpha-tested hit may be clear, so Shade writes the fog opacity of the pixel once it knows; a ray that ends in the medium before it keeps that of
    //! an earlier frame.
    if (E.film() && !path.hasFlag(pathFlagAlphaCandidate))
        writeFogOpacity(frame, scene, path, slot, hit.t);
    if (hasVolumes && hasMedium(range)) {
        writeMediumGuide(frame, scene, range, path, slot, hit.t);
        //! The segment of the light tree, as planVolumeDirect sets it; LightMedium plans the light of the segment points itself.
        const float2 segment = range.volume < scene.counts.w && range.tEnd > range.tStart ? float2(range.tStart, range.tEnd) : float2(0.0, 0.0);
        const bool final = path.hasFlag(pathFlagFinalRay);
        const bool below = ((path.flags & pathVolumeMask) >> pathVolumeShift) < (frame.settings.x >> 8);
        const bool scatters = !final && (below || frame.bounces.w != 0);
        //! As Cycles, a final ray still gathers the emission of the media it crosses, which light sampling cannot reach.
        if (!scatters) {
            const VolumeDirect plan = planMediumSegment(frame, scene, path, range);
            addRadiance(frame, path, wavelengths, mediumSegmentEmission(frame, scene, path, wavelengths, range, plan, bouncePattern(frame, path, 3)));
        }
        if (!final) {
            frame.pool.shadowOrigin[slot] = mediumJob(hit.t, scatters);
            frame.pool.shadowRadiance[slot] = path.throughput;
        }
        float4 absorbed;
        const float before = spectralMean(path.throughput, wavelengths);
        const MediumEvent event =
            trackMedium(scene, range, path.origin, path.direction, hit.t, wavelengths, segmentSeed(frame, path, lightPath, 1), scatters, path.throughput, absorbed);
        addRadiance(frame, path, wavelengths, absorbed);
        if (event.kind == mediumEventNone)
            E.crossMedium(frame, path, range, hit.t, wavelengths, scatters, before > 0.0 ? spectralMean(path.throughput, wavelengths) / before : 1.0);
        if (event.kind == mediumEventAbsorb) {
            finishPath(frame.film, path);
            storePath(frame.pool, slot, path);
            frame.pool.pathBin[slot] = invalidIndex;
            pushFree(frame, slot);
            return;
        }
        if (event.kind == mediumEventScatter) {
            //! An alpha-tested hit may be clear where the ray would reach it, so its depth is not that of the pixel; the pixel keeps an earlier one.
            if (hit.kind != hitKindMesh)
                writeMissAovs(frame, path, slot, range);
            else if (!path.hasFlag(pathFlagAlphaCandidate))
                writePrimarySurfaceDepth(frame.film, path, cameraRayDistance(frame, path, slot, hit.t), hit.instance);
            hit.t = event.t;
            hit.kind = hitKindVolume;
            hit.instance = event.volume;
            //! The weight of the direct light at the scatter, none when the segment point took it, and the segment of the light tree in the primitive
            //! and y, which ShadeMedium reads for the MIS of the phase sample.
            hit.primitive = asuint(segment.x);
            hit.barycentrics = float2(0.0, segment.y);
            path.setFlag(pathFlagAlphaCandidate, false);
        }
    }

    if (hit.kind == hitKindMiss) {
        E.miss(frame, slot, path, lightPath, wavelengths, range);
        storePath(frame.pool, slot, path);
        frame.pool.pathBin[slot] = invalidIndex;
        pushFree(frame, slot);
        return;
    }

    //! A last ray adds only the emission of its hit, so a hit on a material that cannot emit ends the path here without shading.
    if (hit.kind == hitKindMesh && path.depth() > 0 && !path.hasFlag(pathFlagAlphaCandidate) && !path.hasFlag(pathFlagCacheUpdate)
        && (path.hasFlag(pathFlagFinalRay) || reachedKindBounces(frame, lightPath))
        && (scene.materials[triangleMaterial(scene, hit.instance, hit.primitive)].flags & materialFlagEmissive) == 0) {
        E.end(frame, path);
        storePath(frame.pool, slot, path);
        frame.pool.pathBin[slot] = invalidIndex;
        pushFree(frame, slot);
        return;
    }
    storeHit(frame.pool, slot, hit);
    storePath(frame.pool, slot, path);
    pushBin(frame, slot, hit.kind == hitKindMesh ? surfaceBin(scene, hit.instance, hit.primitive) : mediumBin);
}
