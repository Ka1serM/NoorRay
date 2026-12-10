import NoorRHI;
import Lights.SgLighting;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.Queues;
import Common.Math;
import Common.Sampling;
import Lights.Lights;
import Wavefront.RadianceCache;
import Bsdf.Principled;
import Scene.SceneSurface;
import Scene.Volumes;
import Spectral.Wavelengths;
import Wavefront.Media;
import Common.LinkConstants;
import Wavefront.PathEvents;

//! diffuseFraction is the diffuse share of the value, for the light visibility of the diffuse lobes.
interface IScatterFunction {
    BsdfValue evaluateScatter(float3 wi, out float diffuseFraction);
    //! The share of the value that a light with these hidden rays gives.
    float lightShare(uint hidden, float3 wi, float diffuseFraction);
};

struct SurfaceScatter : IScatterFunction {
    PrincipledBsdf bsdf;
    BsdfValue evaluateScatter(float3 wi, out float diffuseFraction) { return bsdf.evaluate(wi, diffuseFraction); }
    float lightShare(uint hidden, float3 wi, float diffuseFraction) {
        return visibleShare(hidden, diffuseFraction, dot(bsdf.geometricNormal, wi) <= 0.0);
    }
};

struct PhaseScatter : IScatterFunction {
    float3 direction;
    float g;
    float alpha;
    float4 albedo;
    //! The phase is Draine's, and the pdf that of the Henyey-Greenstein sampling of scatterInMedium.
    BsdfValue evaluateScatter(float3 wi, out float diffuseFraction) {
        diffuseFraction = 1.0;
        const float cosTheta = dot(direction, wi);
        BsdfValue value;
        value.value = albedo * draine(cosTheta, g, alpha);
        value.pdf = henyeyGreenstein(cosTheta, g);
        return value;
    }
    float lightShare(uint hidden, float3 wi, float diffuseFraction) { return (hidden & lightHiddenVolumeScatter) != 0 ? 0.0 : 1.0; }
};

//! Samples a light and hands its shadow ray to the events of the path; position is offset already, ends marks no scatter ray after. True when queued.
bool queueDirectLight<S : IScatterFunction, E : IPathEvents>(WavefrontFrame frame, uint parity, uint slot, SceneRecord scene, PathState path,
                                                             Wavelengths wavelengths, S scatter, float3 position, float4 u, bool ends = false) {
    LightSample light = sampleLights(scene, path.lightSet(), position, path.lightReceiver(), u);
    //! The material kernels put the emission of an evaluated light in later, at the light point that the shadow ray reaches.
    const bool evaluated = light.light < scene.counts.y && scene.lights[light.light].meta.x == lightTypeTriangle
                           && scene.lights[light.light].linking.w == lightEmissionEvaluated;
    if (evaluated)
        light.radiance = float3(1.0, 1.0, 1.0);
    if (light.pdf <= 0.0 || all(light.radiance <= 0.0) || !lightReachesBounce(scene, light.light, path.depth()))
        return false;
    float diffuseFraction;
    const BsdfValue value = scatter.evaluateScatter(light.direction, diffuseFraction);
    if (all(value.value <= 0.0))
        return false;
    const bool last = ends || E.lastVertex(frame, path);
    const float weight = light.delta || last || !lightTakesMis(scene, light.light) ? 1.0 : powerHeuristic(light.pdf, value.pdf);
    const float4 local = value.value * wavelengths.upsample(light.radiance)
                         * (weight * scatter.lightShare(hiddenRays(scene, light.light), light.direction, diffuseFraction) / light.pdf);
    const float4 contribution = path.throughput * local;
    if (all(contribution <= 0.0) || !isFiniteValue(contribution.xyz) || isnan(contribution.w) || isinf(contribution.w))
        return false;
    if (path.hasFlag(pathFlagCacheUpdate))
        setRadianceCacheDirect(frame.cache, wavelengths, slot, evaluated ? float4(0.0, 0.0, 0.0, 0.0) : local);
    E.queueShadow(frame, parity, slot, path, light, position, u, value, diffuseFraction, local, contribution, evaluated);
    return true;
}

//! The shadow ray of a light sample of the path tracer, which Shadow adds to the film.
void writeShadowRay(WavefrontFrame frame, uint parity, uint slot, SceneRecord scene, PathState path, LightSample light, float3 position, float diffuseFraction,
                    float4 contribution, bool evaluated) {
    const float distance = castsShadow(scene, light.light) ? shadowDistance(light.distance) : 0.0;
    frame.pool.shadowOrigin[slot] = float4(position, distance);
    //! w is the vertex depth, which picks the direct or the indirect clamp in Shadow.
    frame.pool.shadowDirection[slot] = float4(light.direction, float(path.depth()));
    frame.pool.shadowRadiance[slot] = contribution;
    if (evaluated)
        frame.pool.pathBin[slot] = pathBinEmissionLight | light.light;
    pushShadow(frame, parity, slot);
}

//! After Shade: a shadow ray to an evaluated light stores its light point as the hit of its slot and joins the bin of the material of the light.
void binEmissionLight(WavefrontFrame frame, uint parity, uint index) {
    const uint slot = shadowQueue(frame.queues, parity)[index];
    const uint marked = frame.pool.pathBin[slot];
    frame.pool.pathBin[slot] = invalidIndex;
    if ((marked & (pathBinEmissionLight | (pathBinEmissionLight >> 1))) != pathBinEmissionLight)
        return;
    const SceneRecord scene = SceneRecord(frame.scene);
    const LightRecord light = loadLight(scene, marked & ~pathBinEmissionLight, slotTime(frame, slot));
    const float4 origin = frame.pool.shadowOrigin[slot];
    const float distance = origin.w / (1.0 - 1e-4);
    const float3 local = origin.xyz + frame.pool.shadowDirection[slot].xyz * distance - light.position.xyz;
    const float3 e1 = light.tangent.xyz;
    const float3 e2 = light.bitangent.xyz;
    const float d00 = dot(e1, e1);
    const float d01 = dot(e1, e2);
    const float d11 = dot(e2, e2);
    const float d20 = dot(local, e1);
    const float d21 = dot(local, e2);
    const float denominator = d00 * d11 - d01 * d01;
    if (!(denominator > 0.0))
        return;
    float2 barycentrics = saturate(float2(d11 * d20 - d01 * d21, d00 * d21 - d01 * d20) / denominator);
    barycentrics /= max(barycentrics.x + barycentrics.y, 1.0);
    PathHit hit;
    hit.t = distance;
    hit.barycentrics = barycentrics;
    hit.primitive = light.meta.z;
    hit.kind = hitKindMesh;
    hit.instance = light.meta.y;
    storeHit(frame.pool, slot, hit);
    pushBin(frame, slot, surfaceBin(scene, hit.instance, hit.primitive));
}

//! Below the light tree depth a vertex picks its lights by the light tree, deeper ones by power alone; NEE and MIS read the choice from the same receiver.
LightReceiver depthReceiver(WavefrontFrame frame, PathState path, LightReceiver receiver) {
    receiver.byPower = path.depth() >= frame.lighting.x;
    return receiver;
}

float3 offsetAlong(float3 position, float3 normal, float3 direction) { return offsetRayOrigin(position, dot(direction, normal) >= 0.0 ? normal : -normal); }

//! The origin of a ray that leaves the surface: on the viewer side it starts from the lifted hit, so a coarse mesh shows no shadow terminator.
float3 spawnOrigin(Surface surface, float3 direction) {
    const float3 facing = surface.context.geometricNormal.xyz;
    if (dot(direction, facing) > 0.0)
        return offsetRayOrigin(surface.liftedPosition, facing);
    return offsetRayOrigin(surface.context.position.xyz, -facing);
}

//! The height of the lifted position over the triangle, on the viewer side.
float surfaceLift(Surface surface) { return max(dot(surface.liftedPosition - surface.context.position.xyz, surface.context.geometricNormal.xyz), 0.0); }

//! An octahedral normal with 12 bits per coordinate and a lift in the 4 low bits of each, on a log scale from a micrometre in steps of 2^(1/8).
uint packLiftedNormal(float3 normal, float lift) {
    const uint code = lift < 1e-6 ? 0u : uint(clamp(round(8.0 * log2(lift * 1e6)) + 1.0, 1.0, 255.0));
    return (packOctahedral(normal) & 0xfff0fff0u) | (code & 15u) | ((code >> 4) << 16);
}

float3 unpackLiftedNormal(uint packed, out float lift) {
    const uint code = (packed & 15u) | (((packed >> 16) & 15u) << 4);
    lift = code == 0u ? 0.0 : 1e-6 * exp2(float(code - 1u) / 8.0);
    return unpackOctahedral(packed & 0xfff0fff0u);
}

//! The Light Path event of a BSDF sample: Cycles counts a singular event as glossy.
uint bsdfLightPathEvent(uint flags) {
    const uint side = (flags & bsdfFlagTransmission) != 0 ? lightPathTransmission : 0u;
    if ((flags & bsdfFlagDiffuse) != 0)
        return side | lightPathDiffuse;
    return side | lightPathGlossy | ((flags & bsdfFlagDelta) != 0 ? lightPathSingular : 0u);
}

//! Ends the path or queues it for the next Extend, after Russian roulette.
void continueOrFinish(WavefrontFrame frame, uint parity, uint slot, inout PathState path, float roulette) {
    if (all(path.throughput <= 0.0) || !continuePath(frame, path, roulette)) {
        finishPath(frame.film, path);
        storePath(frame.pool, slot, path);
        pushFree(frame, slot);
        return;
    }
    path.advanceDepth();
    storePath(frame.pool, slot, path);
    pushActive(frame, parity, slot);
}

//! The fog opacity between the camera and the point at t on the ray of the first sample of a pixel, in the w of its specular guide. It starts at the
//! camera rather than at the ray origin, so a ray behind transparent hits writes the opacity of the whole camera ray.
void writeFogOpacity(WavefrontFrame frame, SceneRecord scene, PathState path, uint slot, float t) {
    const FilmRecord film = frame.film;
    if (film.splitsLighting == 0 || path.depth() != 0 || !path.hasFlag(pathFlagPrimarySample))
        return;
    const float offset = cameraRayDistance(frame, path, slot, 0.0);
    const float3 origin = path.origin - path.direction * offset;
    const MediumRange range = hasVolumes && scene.counts.w != 0 ? mediumRange(scene, origin, path.direction, offset + t) : (MediumRange)0;
    film.demodulation[path.pixel * 2 + 1].w = hasMedium(range) ? mediumOpacity(scene, range, origin, path.direction, offset + t) : 0.0;
}
