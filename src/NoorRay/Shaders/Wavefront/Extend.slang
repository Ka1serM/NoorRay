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
    if (traceGeometry(scene.tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | meshRayFlags, instanceMaskShadow, ray, time, filter, hit))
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

//! The steps of the lights that a ray finds: the analytic lights before its hit, then on a miss the environment and the sun.
static const uint rayLightSteps = 4;
static const uint rayLightEnvironment = rayLightSteps;
static const uint rayLightSun = rayLightSteps + 1;
static const uint rayLightEnd = rayLightSteps + 2;

//! A light that a ray finds at a step; pdf, the light sample pdf of its MIS, is set only when the path sees the light.
struct RayLight {
    uint light;
    uint step;
    float3 radiance;
    float distance;
    float emitterCosine;
    float pdf;
    bool visible;
};

//! The light of the next step, from which step and start go on. Every light of a ray comes through here, so a kernel holds one light pdf.
//! Analytic area lights do not occlude, and volumes do not attenuate them. everyPdf sets pdf also when misWeight does not use it.
RayLight nextRayLight(SceneRecord scene, PathState path, uint lightPath, float tMax, bool misses, bool everyPdf, inout uint step, inout float start) {
    RayLight found = (RayLight)0;
    found.light = invalidIndex;
    found.step = step;
    found.distance = floatMax;
    found.emitterCosine = 1.0;
    const bool camera = path.depth() == 0;
    if (step < rayLightSteps && camera && (sceneFlags(scene) & sceneFlagCameraLights) == 0)
        step = rayLightSteps;
    if (step < rayLightSteps) {
        const LightHit hit = intersectLights(scene, path.lightSet(), path.origin + path.direction * start, path.direction, tMax - start, camera);
        if (hit.light != invalidIndex) {
            step = hit.more ? step + 1 : rayLightSteps;
            found.light = hit.light;
            found.radiance = hit.radiance;
            found.distance = start + hit.distance;
            found.emitterCosine = hit.emitterCosine;
            start = found.distance * (1.0 + 1e-5) + 1e-5;
            found.visible = camera ? (scene.lights[hit.light].linking.z & lightFlagCamera) != 0 : !isHiddenFrom(hiddenRays(scene, hit.light), lightPath);
        } else
            step = rayLightSteps;
    }
    if (found.light == invalidIndex && step >= rayLightSteps) {
        found.step = step;
        if (!misses || step >= rayLightEnd)
            step = rayLightEnd;
        else if (step == rayLightEnvironment) {
            step = camera ? rayLightEnd : rayLightSun;
            found.light = environmentLight;
            found.radiance = camera ? backgroundRadiance(scene, path.direction) : environmentRadiance(scene, path.direction);
            found.visible = (camera || !isHiddenFrom(hiddenRays(scene, environmentLight), lightPath)) && any(found.radiance > 0.0);
        } else {
            step = rayLightEnd;
            found.radiance = directionalRadiance(scene, path.lightSet(), path.direction, found.light);
            found.visible = found.light != invalidIndex && !isHiddenFrom(hiddenRays(scene, found.light), lightPath);
        }
    }
    if (found.visible && (everyPdf || takesMis(path)))
        found.pdf = lightPdf(scene, path.lightSet(), found.light, path.origin, path.lightReceiver(), path.direction, found.distance, found.emitterCosine);
    return found;
}

MissLights emptyMissLights() {
    MissLights lights;
    lights.environment = float4(0.0, 0.0, 0.0, 0.0);
    lights.sun = float4(0.0, 0.0, 0.0, 0.0);
    lights.directional = invalidIndex;
    return lights;
}

//! Keeps a light of a miss step for the miss, which weighs it with the throughput that the media leave.
void keepMissLight(inout MissLights lights, RayLight found) {
    if (found.step == rayLightEnvironment)
        lights.environment = float4(found.radiance, found.pdf);
    else {
        lights.sun = float4(found.radiance, found.pdf);
        lights.directional = found.light;
    }
}

//! Whether the MIS weight of a light that the path finds depends on the light pdf.
bool takesMis(PathState path) { return !path.hasFlag(pathFlagDelta) && path.previousPdf > 0.0; }

float misWeight(PathState path, float lightPdf) {
    if (!takesMis(path))
        return 1.0;
    return powerHeuristic(path.previousPdf, lightPdf);
}

//! Emission of the analytic lights that the ray passes before tMax, and the lights of a miss in lights.
float4 lightsAlongRay(SceneRecord scene, PathState path, uint lightPath, Wavelengths wavelengths, float tMax, bool misses, out MissLights lights) {
    lights = emptyMissLights();
    float4 total = float4(0.0, 0.0, 0.0, 0.0);
    float start = 0.0;
    for (uint step = 0; step < rayLightEnd;) {
        const RayLight found = nextRayLight(scene, path, lightPath, tMax, misses, false, step, start);
        if (!found.visible)
            continue;
        if (found.step < rayLightSteps)
            total += wavelengths.upsample(found.radiance) * misWeight(path, found.pdf);
        else
            keepMissLight(lights, found);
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
    //! The part of the segment that the light can reach, where the equiangular points lie: within the cone of a spot.
    float2 lit;
    //! The segment that the light tree saw from origin along direction, empty when the points pick their own lights.
    float2 segment;
    uint light;
    float selection;
};

//! Whether a point is within the cone of a spot at apex about axis, whose outer cosine is cosOuter.
bool insideCone(float3 point, float3 apex, float3 axis, float cosOuter) {
    const float3 offset = point - apex;
    return dot(axis, offset) > cosOuter * length(offset);
}

//! The part of range along the ray within the cone of a spot without radius, which lights nothing outside it; the cone is convex, so the part is one
//! interval, the pieces between the ends and the roots of the cone quadric that hold an inside point. A cone of 90 degrees or more keeps the range.
float2 clipToCone(float3 origin, float3 direction, float3 apex, float3 axis, float cosOuter, float2 range) {
    if (cosOuter <= 0.0)
        return range;
    const float3 offset = origin - apex;
    const float m = dot(axis, offset);
    const float n = dot(axis, direction);
    const float c2 = cosOuter * cosOuter;
    const float a = n * n - c2;
    const float b = 2.0 * (m * n - c2 * dot(offset, direction));
    const float c = m * m - c2 * dot(offset, offset);
    float t1 = range.y;
    float t2 = range.y;
    if (abs(a) > 1e-8) {
        const float discriminant = b * b - 4.0 * a * c;
        if (discriminant >= 0.0) {
            const float root = sqrt(discriminant);
            const float q = -0.5 * (b + (b >= 0.0 ? root : -root));
            const float r1 = q / a;
            const float r2 = q != 0.0 ? c / q : r1;
            t1 = clamp(min(r1, r2), range.x, range.y);
            t2 = clamp(max(r1, r2), range.x, range.y);
        }
    } else if (abs(b) > 1e-12) {
        t1 = clamp(-c / b, range.x, range.y);
    }
    float2 lit = float2(range.y, range.x);
    if (t1 > range.x && insideCone(origin + direction * (0.5 * (range.x + t1)), apex, axis, cosOuter))
        lit = float2(min(lit.x, range.x), max(lit.y, t1));
    if (t2 > t1 && insideCone(origin + direction * (0.5 * (t1 + t2)), apex, axis, cosOuter))
        lit = float2(min(lit.x, t1), max(lit.y, t2));
    if (range.y > t2 && insideCone(origin + direction * (0.5 * (t2 + range.y)), apex, axis, cosOuter))
        lit = float2(min(lit.x, t2), max(lit.y, range.y));
    return lit;
}

//! active false leaves the direct light to the scatter of delta tracking in ShadeMedium.
//! byPower is that of the receiver of the scatter, which the MIS of its phase sample sees.
VolumeDirect planVolumeDirect(SceneRecord scene, MediumRange range, float3 origin, float3 direction, float2 pointU, float4 lightU, bool active, bool byPower) {
    VolumeDirect plan;
    plan.active = active;
    plan.mis = false;
    plan.equiangular = false;
    plan.u = pointU.x;
    plan.lit = float2(range.tStart, range.tEnd);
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
    if (plan.light != environmentLight) {
        const LightRecord record = sceneLight(scene, plan.light);
        if (record.meta.x == lightTypeSpot && record.position.w <= 0.0)
            plan.lit = clipToCone(origin, direction, record.position.xyz, record.direction.xyz, record.direction.w, plan.lit);
    }
    if (!(plan.lit.y > plan.lit.x))
        return plan;
    plan.sampler = makeEquiangular(origin, direction, middle + light.direction * light.distance, plan.lit.x, plan.lit.y);
    plan.mis = plan.sampler.isValid();
    plan.equiangular = plan.mis && pointU.y >= 0.5;
    return plan;
}

//! The camera segment lights several points, since its fog light is seen directly and one gobo-lit point per frame leaves most pixels dark.
static const uint mediumCameraPoints = 2;

uint mediumPointCount(PathState path) { return path.depth() == 0 ? mediumCameraPoints : 1; }

//! Point i of count: the segment random in stratum i, and the light randoms rotated by a rank-1 lattice, so each point alone is unbiased.
//! With two points and both strategies, the first takes equiangular and the second distance sampling over the whole segment, which is two-sample MIS: the
//! one-sample weight over the count is then the power heuristic of each, without the variance of picking a strategy.
VolumeDirect stratifyMediumPoint(VolumeDirect plan, uint point, uint count) {
    if (count == 2 && plan.mis) {
        plan.equiangular = point == 0;
        plan.u = frac(plan.u + 0.5 * float(point));
        return plan;
    }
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
        equiangularPdf = t >= plan.lit.x && t <= plan.lit.y ? plan.sampler.pdf(t) : 0.0;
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
    if (!writesPrimaryGuides(film, path))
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

//! The segment points: with lights, their light by their own shadow rays, as the path may still shade the surface behind; with emits, their mean
//! emission, which a path that does not scatter in the medium adds.
void lightMediumSegment(WavefrontFrame frame, SceneRecord scene, PathState path, Wavelengths wavelengths, MediumRange range, VolumeDirect plan, float4 u,
                        bool scatters, bool lights, bool emits) {
    const bool ends = !scatters || isLastVertex(frame, path);
    const uint count = mediumPointCount(path);
    float4 emission = float4(0.0, 0.0, 0.0, 0.0);
    float4 contribution = float4(0.0, 0.0, 0.0, 0.0);
    for (uint point = 0; point < count; ++point) {
        const MediumLight light = sampleMediumLight(scene, path, wavelengths, range, stratifyMediumPoint(plan, point, count), rotateMediumLightU(u, point),
                                                    hashCombine(raySeed(frame, path, 7), point), ends);
        emission += light.emission / float(count);
        if (!lights || all(light.contribution <= 0.0))
            continue;
        const float4 share = light.contribution / float(count);
        const float weight = shadowRouletteWeight(luminance(wavelengths.toFilm(share)) * frame.film.exposure, hashCombine(raySeed(frame, path, 12), point));
        if (weight == 0.0
            || !isFogLightVisible(frame, scene, light.position, light.direction, light.distance, hashCombine(raySeed(frame, path, 8), point), lightTime))
            continue;
        contribution += share * weight
                        * mediumTransmittance(scene, light.position, light.direction, light.distance, wavelengths, hashCombine(raySeed(frame, path, 9), point));
    }
    const float4 early = restirEarly(frame, path.pixel);
    //! The emission is light that the path finds, which addRadiance would add: indirect from depth 2.
    if (emits && any(emission > 0.0))
        splatRadiance(frame.film, path.pixel, sanitize(filmValue(frame, wavelengths, emission * early, path.depth() > 1)));
    if (any(contribution > 0.0))
        splatRadiance(frame.film, path.pixel, filmValue(frame, wavelengths, contribution * early, path.depth() > 0));
}

//! The tasks of a medium job, which LightMedium does after Extend so that their volume lookups do not weigh on Extend.
static const uint mediumTaskLight = 1u;
static const uint mediumTaskEmission = 2u;
static const uint mediumTaskGuide = 4u;
static const uint mediumTaskFogOpacity = 8u;

//! The medium job of a path in the shadow origin of its slot, which is free until Shade: the end of the ray, whether the path scatters, the tasks, and w 1.
float4 mediumJob(float tEnd, bool scatters, uint tasks) { return float4(tEnd, scatters ? 1.0 : 0.0, asfloat(tasks), 1.0); }

//! The plan of the segment from the state of the path before Extend; its throughput is in the shadow radiance of the slot.
VolumeDirect planMediumSegment(WavefrontFrame frame, SceneRecord scene, PathState path, MediumRange range) {
    return planVolumeDirect(scene, range, path.origin, path.direction, bouncePattern(frame, path, 2).xy, bouncePattern(frame, path, 3), true,
                            depthReceiver(frame, path, mediumReceiver()).byPower);
}

//! Does the medium job that Extend left in the slot: the fog light and emission of the segment, and the fog guides of the pixel. The guides overwrite
//! those that Extend wrote, and the guide flag reaches Shade through the stored path.
void lightMediumPath(WavefrontFrame frame, uint parity, uint index) {
    const uint slot = activeQueue(frame.queues, parity)[index];
    const float4 job = frame.pool.shadowOrigin[slot];
    if (job.w == 0.0)
        return;
    const uint tasks = asuint(job.z);
    PathState path = loadPath(frame.pool, slot);
    const SceneRecord scene = SceneRecord(frame.scene);
    lightTime = pathTime(frame, path);
    const MediumRange range = mediumRange(scene, path.origin, path.direction, job.x);
    if ((tasks & mediumTaskFogOpacity) != 0)
        writeFogOpacity(frame, scene, path, slot, job.x);
    if ((tasks & mediumTaskGuide) != 0) {
        writeMediumGuide(frame, scene, range, path, slot, job.x);
        frame.pool.state[slot].z = path.flags;
    }
    if ((tasks & (mediumTaskLight | mediumTaskEmission)) == 0)
        return;
    path.throughput = frame.pool.shadowRadiance[slot];
    lightMediumSegment(frame, scene, path, pathWavelengths(scene, path), range, planMediumSegment(frame, scene, path, range), bouncePattern(frame, path, 3),
                       job.y != 0.0, (tasks & mediumTaskLight) != 0, (tasks & mediumTaskEmission) != 0);
}

//! The light of the environment and the sun that a path tracer ray finds when it leaves the scene, which ends the path.
void addMissLight(WavefrontFrame frame, uint slot, inout PathState path, Wavelengths wavelengths, MediumRange range, MissLights lights) {
    const SceneRecord scene = SceneRecord(frame.scene);
    writeMissAovs(frame, path, slot, range);
    if (path.depth() == 0 && scene.sceneCenter.w == environmentTransparent)
        countTransparentSample(frame.film, path.pixel);
    float4 background = wavelengths.upsample(lights.environment.xyz) * misWeight(path, lights.environment.w);
    if (lights.directional != invalidIndex)
        background += wavelengths.upsample(lights.sun.xyz) * misWeight(path, lights.sun.w);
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
    const bool found = coverage == RasterCoverage.NeedsTrace ? traceGeometry(scene.tlas, meshRayFlags, rayInstanceMask(lightPath, path.depth() == 0), ray, filter.time, filter, meshHit)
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

    if (path.hasFlag(pathFlagGuideBounce))
        E.hitDistance(frame, path, hit.t);
    const MissLights missLights = E.rayLights(frame, slot, path, lightPath, wavelengths, hit.t, hit.kind == hitKindMiss);

    const MediumRange range = hasVolumes && scene.counts.w != 0 ? mediumRange(scene, path.origin, path.direction, hit.t) : (MediumRange)0;
    uint mediumTasks = 0;
    //! An alpha-tested hit may be clear, so Shade writes the fog opacity of the pixel once it knows; a ray that ends in the medium before it keeps that of
    //! an earlier frame. Without volumes the fog opacity is zero.
    if (E.film() && !path.hasFlag(pathFlagAlphaCandidate) && writesPrimaryGuides(frame.film, path)) {
        if (hasVolumes && scene.counts.w != 0)
            mediumTasks |= mediumTaskFogOpacity;
        else
            writeFogOpacity(frame, scene, path, slot, hit.t);
    }
    const bool inMedium = hasVolumes && hasMedium(range);
    const bool final = path.hasFlag(pathFlagFinalRay);
    const bool below = ((path.flags & pathVolumeMask) >> pathVolumeShift) < (frame.settings.x >> 8);
    const bool scatters = !final && (below || frame.bounces.w != 0);
    if (inMedium) {
        if (writesPrimaryGuides(frame.film, path))
            mediumTasks |= mediumTaskGuide;
        //! As Cycles, a final ray still gathers the emission of the media it crosses, which light sampling cannot reach.
        if (!scatters)
            mediumTasks |= mediumTaskEmission;
        if (!final)
            mediumTasks |= mediumTaskLight;
    }
    if (hasVolumes && mediumTasks != 0) {
        frame.pool.shadowOrigin[slot] = mediumJob(hit.t, scatters, mediumTasks);
        frame.pool.shadowRadiance[slot] = path.throughput;
    }
    if (inMedium) {
        //! The segment of the light tree, as planVolumeDirect sets it; LightMedium plans the light of the segment points itself.
        const float2 segment = range.volume < scene.counts.w && range.tEnd > range.tStart ? float2(range.tStart, range.tEnd) : float2(0.0, 0.0);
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
        E.miss(frame, slot, path, wavelengths, range, missLights);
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
