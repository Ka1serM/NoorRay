import NoorRHI;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.Queues;
import Wavefront.Media;
import Wavefront.RadianceCache;
import Common.Math;
import Common.Random;
import Common.LinkConstants;
import Common.RayCone;
import Materials.Material;
import Materials.Graph;
import Wavefront.PathEvents;
import Scene.Gaussians;
import Scene.SceneSurface;
import Spectral.Wavelengths;

//! Russian roulette on dim shadow rays: a light sample worth less than this on the film survives with the chance of its share of it and carries the
//! inverse, so the frame traces fewer shadow rays and stays unbiased.
static const float shadowRouletteLevel = 0.01;

//! The weight of a shadow ray worth value on the film: zero when the roulette ends it, else the inverse of its chance to survive.
float shadowRouletteWeight(float value, uint seed) {
    if (value >= shadowRouletteLevel)
        return 1.0;
    const float survival = max(value, 0.0) / shadowRouletteLevel;
    Random random = makeRandom(seed);
    return random.next() < survival ? 1.0 / survival : 0.0;
}

//! The ray type of a material graph: camera, shadow, diffuse and glossy, from the light path of the vertex that sends the ray.
float4 graphRayType(bool camera, bool shadow, uint lightPath) {
    return float4(camera ? 1.0 : 0.0, shadow ? 1.0 : 0.0, (lightPath & lightPathDiffuse) != 0 ? 1.0 : 0.0, (lightPath & lightPathGlossy) != 0 ? 1.0 : 0.0);
}

//! The random choice of an alpha-tested hit hashes the seed of the ray and the hit point, so that traversal may meet the hits in any order.
uint alphaHitSeed(uint seed, uint instance, uint primitive, float2 barycentrics) {
    return hashCombine(hashCombine(hashCombine(seed, instance), primitive), asuint(barycentrics.x) ^ (asuint(barycentrics.y) * 0x9e3779b9u));
}

//! The unfiltered opacity of an alpha-tested hit; a graph material runs its alpha graph, which the pipeline cache links into the kernel.
float alphaHitOpacity(WavefrontFrame frame, SceneRecord scene, MaterialRecord material, RayCandidate candidate, float3 direction, float4 rayType, uint seed,
                      float time) {
    const Surface surface =
        loadSurface(scene, candidate.instanceId, candidate.primitiveIndex, candidate.barycentrics, direction, candidate.t, makeRayCone(0.0, 0.0), time);
    if ((material.flags & materialFlagGraph) == 0)
        return fixedOpacity(material, alphaTestContext(surface.context));
    MaterialGraphCall call;
    call.context = alphaTestContext(surface.context);
    setCamera(call.context, frame.camera[0]);
    call.context.rayType = rayType;
    call.material = graphMaterial(scene.graphParameters + material.graph.y, material.textures);
    call.scene = frame.scene;
    call.instance = candidate.instanceId;
    call.primitive = candidate.primitiveIndex;
    call.seed = alphaHitSeed(seed, candidate.instanceId, candidate.primitiveIndex, candidate.barycentrics);
    call.output = neutralGraphOutput(call.context);
    return saturate(1.0 - runAlphaGraph(material.graph.z, call).output.transparency);
}

//! Whether a ray stops at an alpha-tested hit, by a random choice against its opacity, so the layers resolve in one traversal.
bool stopsAtAlphaHit(WavefrontFrame frame, SceneRecord scene, MaterialRecord material, RayCandidate candidate, float3 direction, float4 rayType, uint seed,
                     float time) {
    Random random = makeRandom(alphaHitSeed(seed, candidate.instanceId, candidate.primitiveIndex, candidate.barycentrics));
    return random.next() < alphaHitOpacity(frame, scene, material, candidate, direction, rayType, seed, time);
}

//! Opaque surfaces end the search, and so does an alpha-tested surface that the random choice of the hit finds opaque.
struct ShadowFilter : IHitFilter {
    WavefrontFrame frame;
    SceneRecord scene;
    float3 direction;
    float4 rayType;
    uint seed;
    float time;

    [mutating]
    HitVerdict filter(RayCandidate candidate) {
        const MaterialRecord material = scene.materials[triangleMaterial(scene, candidate.instanceId, candidate.primitiveIndex)];
        if (!hasAlphaTest || (material.flags & materialFlagAlphaTest) == 0)
            return HitVerdict.AcceptAndEnd;
        return stopsAtAlphaHit(frame, scene, material, candidate, direction, rayType, seed, time) ? HitVerdict.AcceptAndEnd : HitVerdict.Ignore;
    }
};

//! An accepted Gaussian ends the search. Back faces are culled, so the Gaussian that scatters the shadow ray from inside does not shadow itself.
struct GaussianShadowFilter : IHitFilter {
    SceneRecord scene;
    uint seed;
    float tMax;

    [mutating]
    HitVerdict filter(RayCandidate candidate) { return testGaussian(scene, candidate, 0.0, tMax, seed).accepted ? HitVerdict.AcceptAndEnd : HitVerdict.Ignore; }
};

//! The light goes to the film, as the path may have ended in Shade.
void traceShadow<E : IPathEvents>(WavefrontFrame frame, uint parity, uint index) {
    const uint slot = shadowQueue(frame.queues, parity)[index];
    const SceneRecord scene = SceneRecord(frame.scene);
    const float4 origin = frame.pool.shadowOrigin[slot];
    const float3 direction = frame.pool.shadowDirection[slot].xyz;
    PathState path = loadPath(frame.pool, slot);

    RayDesc ray;
    ray.Origin = origin.xyz;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = origin.w;
    ShadowFilter filter;
    filter.frame = frame;
    filter.scene = scene;
    filter.direction = direction;
    filter.rayType = graphRayType(false, true, frame.pool.lightPath[slot].y);
    filter.seed = raySeed(frame, path, 3);
    filter.time = pathTime(frame, path);
    RayHit hit;
    if (traceGeometry(scene.tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | meshRayFlags, instanceMaskShadow, ray, filter.time, filter, hit))
        return;
    if (litGaussians) {
        GaussianShadowFilter gaussians;
        gaussians.scene = scene;
        gaussians.seed = raySeed(frame, path, 4);
        gaussians.tMax = origin.w;
        if (traceRayInline(scene.gaussianTlas, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0xffu, ray, gaussians, hit))
            return;
    }
    if (path.hasFlag(pathFlagCacheUpdate))
        addRadianceCacheDirect(frame.cache, slot, pathWavelengths(scene, path).toFilm(frame.pool.shadowRadiance[slot]));
    E.arrive(frame, slot, path, origin, direction);
}

//! The light of a shadow ray of the path tracer that reached its light, on the film.
void addShadowLight(WavefrontFrame frame, uint slot, PathState path, float4 origin, float3 direction) {
    const SceneRecord scene = SceneRecord(frame.scene);
    const Wavelengths wavelengths = pathWavelengths(scene, path);
    float4 contribution = frame.pool.shadowRadiance[slot] * restirEarly(frame, path.pixel);
    if (hasVolumes && scene.counts.w != 0)
        contribution *= mediumTransmittance(scene, origin.xyz, direction, origin.w, wavelengths, raySeed(frame, path, 5));
    const float vertexDepth = frame.pool.shadowDirection[slot].w;
    const float3 value = filmValue(frame, wavelengths, contribution, vertexDepth > 0.5);
    splatRadiance(frame.film, path.pixel, value);
}
