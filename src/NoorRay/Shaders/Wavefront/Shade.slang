import NoorRHI;
import Lights.SgLighting;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.Queues;
import Wavefront.Direct;
import Wavefront.Media;
import Wavefront.SurfaceShading;
import Wavefront.Subsurface;
import Materials.GraphTrace;
import Wavefront.RadianceCache;
import Common.Math;
import Common.LinkConstants;
import Common.Random;
import Common.RayCone;
import Common.Sampling;
import Lights.Lights;
import Bsdf.EnergyLut;
import Bsdf.Principled;
import Materials.Closure;
import Scene.Camera;
import Scene.SceneSurface;
import Spectral.Wavelengths;
import Wavefront.PathEvents;

//! The surface BSDF, or the Lambert lobe of a subsurface exit.
struct VertexScatter : IScatterFunction {
    SurfaceScatter surface;
    LambertScatter lambert;
    bool exit;
    BsdfValue evaluateScatter(float3 wi, out float diffuseFraction) {
        return exit ? lambert.evaluateScatter(wi, diffuseFraction) : surface.evaluateScatter(wi, diffuseFraction);
    }
    float lightShare(uint hidden, float3 wi, float diffuseFraction) {
        return exit ? lambert.lightShare(hidden, wi, diffuseFraction) : surface.lightShare(hidden, wi, diffuseFraction);
    }
};

//! Keeps the NEE of a vertex for DirectLight in the shadow fields of its slot, which DirectLight fills with the shadow ray: the light code then
//! takes no registers of Shade. direction is the view, or the shading normal of a subsurface exit.
//! flags may carry a packTerminatorLift in their low bits.
void requestDirectLight(WavefrontFrame frame, uint slot, PathState lit, float3 origin, float3 direction, float3 normal, uint flags) {
    frame.pool.shadowOrigin[slot] = float4(origin, frame.pool.minRayPdf[slot]);
    frame.pool.shadowDirection[slot] = float4(direction, asfloat(packOctahedral(normal)));
    frame.pool.shadowRadiance[slot] = lit.throughput;
    frame.pool.directFlags[slot] = lit.flags;
    frame.pool.pathBin[slot] = pathBinDirectRequest | flags;
}

//! The NEE that Shade asked for at the vertex of a slot: it builds the scatter function of the vertex again and queues its shadow ray.
void directLightPath<E : IPathEvents>(WavefrontFrame frame, uint parity, uint slot) {
    const uint request = frame.pool.pathBin[slot];
    if ((request & (pathBinEmissionLight | pathBinDirectRequest)) != pathBinDirectRequest)
        return;
    frame.pool.pathBin[slot] = invalidIndex;
    const SceneRecord scene = SceneRecord(frame.scene);
    const float4 origin = frame.pool.shadowOrigin[slot];
    const float4 surface = frame.pool.shadowDirection[slot];
    const uint4 state = frame.pool.state[slot];
    PathState lit = (PathState)0;
    lit.throughput = frame.pool.shadowRadiance[slot];
    lit.pixel = state.x;
    lit.sampleIndex = state.y;
    lit.flags = frame.pool.directFlags[slot];
    lit.hero = state.w;
    lit.receiver = frame.pool.receiver[slot];
    const Wavelengths wavelengths = hasDispersion ? E.wavelengths(scene, lit) : rgbWavelengths();
    const float3 normal = unpackOctahedral(asuint(surface.w));
    VertexScatter lighting;
    lighting.exit = hasSubsurface && (request & directRequestExit) != 0;
    if (lighting.exit) {
        lighting.lambert.normal = surface.xyz;
        lighting.lambert.geometricNormal = normal;
    } else {
        const BsdfInputs inputs = blurGlossy(frame, unpackClosure(frame.pool.closures[slot]), origin.w);
        lighting.surface.bsdf = makePrincipled(inputs, surface.xyz, normal, (request & directRequestBackfacing) != 0, wavelengths, sceneEnergyLut(scene),
                                               E.film() && hasDispersion && !lit.hasFlag(pathFlagSecondaryTerminated));
        if (hasSubsurface && (request & directRequestOwnReceiver) != 0) {
            lit.setReceiver(depthReceiver(frame, lit, lighting.surface.bsdf.lightReceiver(surface.xyz)));
        }
    }
    //! A subsurface exit has no lift; a surface vertex lifts by its smooth normal, as Cycles' sd->N.
    const TerminatorLift lift = lighting.exit ? noTerminatorLift()
                                              : unpackTerminatorLift(request & directRequestLiftMask, lighting.surface.bsdf.smoothNormal, normal);
    queueDirectLight<VertexScatter, E>(frame, parity, slot, scene, lit, wavelengths, lighting, origin.xyz, lift, bouncePattern(frame, lit, 0));
}

//! The subsurface walk of a vertex that Shade sent on: it finds the exit, picks the vertex that DirectLight lights and scatters the path from the exit.
void shadeSubsurfacePath(WavefrontFrame frame, uint parity, uint slot) {
    const uint request = frame.pool.pathBin[slot];
    const uint walk = pathBinDirectRequest | directRequestSubsurface;
    if ((request & (pathBinEmissionLight | walk)) != walk)
        return;
    const SceneRecord scene = SceneRecord(frame.scene);
    PathState path = loadPath(frame.pool, slot);
    const float3 entryNormal = unpackOctahedral(asuint(frame.pool.shadowDirection[slot].w));
    const float4 radius = asfloat(frame.pool.hit[slot]);
    const uint instance = frame.pool.hitInstance[slot] & 0x3fffffffu;
    const float4 diskU = subsurfacePattern(frame, path);
    const float4 bsdfU = bouncePattern(frame, path, 1);
    const SubsurfaceExit exit =
        probeSubsurface(scene, instance, path.origin, entryNormal, (request & directRequestBackfacing) != 0, radius, diskU.xyz, raySeed(frame, path, 5));
    path.throughput *= exit.weight;
    LambertScatter lambert;
    lambert.normal = exit.normal;
    lambert.geometricNormal = exit.geometricNormal;
    const BsdfSample exitSample = lambert.sampleScatter(bsdfU.xy);
    const bool exits = exit.found && exitSample.pdf > 0.0;
    const float3 exitOrigin = offsetRayOrigin(exit.position, exit.geometricNormal);
    //! A slot has one shadow ray, so the path lights its entry or its exit by a coin flip; each light sample scales by the inverse of its chance.
    uint lit = request & ~directRequestSubsurface;
    if (diskU.w >= 0.5) {
        lit = exits ? pathBinDirectRequest | directRequestExit : invalidIndex;
        frame.pool.shadowOrigin[slot] = float4(exitOrigin, 0.0);
        frame.pool.shadowDirection[slot] = float4(exit.normal, asfloat(packOctahedral(exit.geometricNormal)));
        frame.pool.shadowRadiance[slot] = path.throughput * 2.0;
    } else if (exits)
        lit |= directRequestOwnReceiver;
    frame.pool.pathBin[slot] = lit;
    if (!exits) {
        finishPath(frame.film, path);
        storePath(frame.pool, slot, path);
        pushFree(frame, slot);
        return;
    }
    if (path.depth() == 0) {
        path.diffuseFraction = 1.0;
    }
    path.setFlag(pathFlagDelta, false);
    path.previousPdf = exitSample.pdf;
    recordScatterPdf(frame.pool, slot, exitSample.pdf);
    path.origin = exitOrigin;
    path.setReceiver(depthReceiver(frame, path, diffuseReceiver(exit.geometricNormal, exit.geometricNormal)));
    path.direction = exitSample.direction;
    path.cone = widenRayCone(path.cone, 1.0);
    recordLightPath(frame.pool, slot, lightPathDiffuse);
    continueOrFinish(frame, parity, slot, path, bsdfU.w);
}

void shadeSurfacePath<E : IPathEvents>(WavefrontFrame frame, uint parity, uint slot) {
    const SceneRecord scene = SceneRecord(frame.scene);
    PathState path = loadPath(frame.pool, slot);
    const PathHit hit = loadHit(frame.pool, slot);
    //! A scene without dispersion traces RGB paths only, so its variant drops the spectral code.
    Wavelengths wavelengths = hasDispersion ? E.wavelengths(scene, path) : rgbWavelengths();
    const RayCone cone = propagate(path.cone, hit.t);
    const float time = pathTime(frame, path);
    lightTime = time;
    graphTraceTime = time;
    const Surface surface = loadSurface(scene, hit.instance, hit.primitive, hit.barycentrics, path.direction, hit.t, cone, time);
    const ShadingContext context = surface.context;
    const float3 position = context.position.xyz;
    const PackedClosure closure = frame.pool.closures[slot];
    const float3 view = -path.direction;

    //! A partly transparent hit adds its emission every time; a closure without a BSDF lets the rest through, the others pass by a random choice.
    bool passes = false;
    float transmitted = 1.0;
    if (hasAlphaTest && path.hasFlag(pathFlagAlphaCandidate)) {
        path.setFlag(pathFlagAlphaCandidate, false);
        const float opacity = closureOpacity(closure);
        const bool scatters = any(unpackRgb9e5(closure.film.z) > 0.0);
        passes = scatters ? !passesOpacity(frame, path, opacity, opacitySalt(frame.pool, slot)) : true;
        if (E.film() && !passes)
            writeFogOpacity(frame, scene, path, slot, hit.t);
        if (!scatters)
            transmitted = 1.0 - opacity;
    }

    const bool updates = path.hasFlag(pathFlagCacheUpdate);
    if (updates && !passes)
        applyRadianceCachePending(frame.cache, slot);
    //! Events without a film hold out the camera hits only.
    if (!passes && isHoldout(closure, surface.instanceFlags) && (E.film() || path.depth() == 0)) {
        E.holdout(frame, slot, path, view, cameraRayDistance(frame, path, slot, hit.t), hit.instance);
        if (updates)
            stopRadianceCacheUpdate(frame.cache, slot);
        storePath(frame.pool, slot, path);
        pushFree(frame, slot);
        return;
    }
    if (!passes)
        E.reach(frame, slot, path, surface, hit);
    const BsdfInputs inputs = blurGlossy(frame, unpackClosure(closure), frame.pool.minRayPdf[slot]);
    float4 emission = emittedRadiance(inputs, wavelengths);
    float emissionWeight = 1.0;
    float emissionPdf = 0.0;
    //! Light linking: an emitter that does not reach the set of the previous vertex adds nothing there, but the camera sees it.
    if (any(emission > 0.0) && (path.depth() == 0 || reachesSet(scene, surface.light, path.lightSet()))) {
        if (!path.hasFlag(pathFlagDelta) && path.previousPdf > 0.0 && surface.light != invalidIndex) {
            emissionPdf = lightPdf(scene, path.lightSet(), surface.light, path.origin, path.lightReceiver(), path.direction, hit.t,
                                   dot(surface.worldNormal, path.direction));
            emissionWeight = powerHeuristic(path.previousPdf, emissionPdf);
        }
    } else
        emission = float4(0.0, 0.0, 0.0, 0.0);
    if (passes) {
        if (any(emission > 0.0))
            E.vertex(frame, slot, path, surface, hit, closure, wavelengths, emission, emissionWeight, emissionPdf, float4(0.0, 0.0, 0.0, 0.0), true);
        path.throughput *= transmitted;
        recordTransparentBounce(frame.pool, slot);
        path.origin = offsetAlong(position, surface.worldNormal, path.direction);
        path.cone = cone;
        storePath(frame.pool, slot, path);
        pushActive(frame, parity, slot);
        return;
    }
    const float4 emitted = emission * emissionWeight;
    bool ends = path.hasFlag(pathFlagFinalRay) || reachedKindBounces(frame, loadLightPath(frame.pool, slot));
    //! The cache holds the light that leaves the vertex without its emission, so the path ends there.
    float4 cached = float4(0.0, 0.0, 0.0, 0.0);
    float4 queried;
    if (!ends && mayEndInRadianceCache(frame.cache, path.depth() + 1, path.hasFlag(pathFlagDelta), frame.pool.minRayPdf[slot])
        && queryRadianceCache(frame.cache, wavelengths, position, context.geometricNormal.xyz, queried)) {
        cached = queried;
        ends = true;
    }
    if (!E.vertex(frame, slot, path, surface, hit, closure, wavelengths, emission, emissionWeight, emissionPdf, cached, ends)) {
        if (updates)
            updateRadianceCacheEnd(frame.cache, wavelengths, slot, emitted + cached);
        E.end(frame, path);
        storePath(frame.pool, slot, path);
        pushFree(frame, slot);
        return;
    }
    //! Shadow adds the NEE of the vertex when its ray arrives.
    if (updates)
        updateRadianceCacheHit(frame.cache, wavelengths, slot, position, context.geometricNormal.xyz, float4(0.0, 0.0, 0.0, 0.0), emitted, 0.5);

    const bool backfacing = isBackfacing(context);
    SurfaceScatter scatter;
    scatter.bsdf = makePrincipled(inputs, view, context.geometricNormal.xyz, backfacing, wavelengths, sceneEnergyLut(scene),
                                    E.film() && hasDispersion && !path.hasFlag(pathFlagSecondaryTerminated));
    if (E.film()) {
        const float3 albedo = saturate(wavelengths.toFilm(scatter.bsdf.albedo()));
        writePrimaryAovs(frame.film, path, albedo, safeNormalize(inputs.normalRotation.xyz), cameraRayDistance(frame, path, slot, hit.t), hit.instance);
        if (frame.film.splitsLighting != 0 && path.depth() == 0 && path.hasFlag(pathFlagPrimarySample)) {
            const DemodulationAlbedo demodulation = demodulationAlbedo(inputs, view, context.geometricNormal.xyz, backfacing, sceneEnergyLut(scene));
            writeDemodulation(frame.film, path, demodulation.diffuse, demodulation.specularGuide(frame.film.approximatesSpecular != 0), scatter.bsdf.roughness());
        }
    }

    path.setLightSet(surface.instanceFlags >> lightSetShift);
    const float4 bsdfU = E.bsdfPattern(frame, path);
    //! Events without a film sample the lights from the hit itself; with a film from the viewer side, which DirectLight lifts towards each light.
    const float3 shadowOrigin = E.film() ? offsetRayOrigin(position, context.geometricNormal.xyz) : position;
    const uint shadowLift = E.film() ? packTerminatorLift(surfaceTerminatorLift(surface)) : 0u;
    //! As Cycles' Christensen-Burley, subsurface scattering after a diffuse bounce stays diffuse.
    float subsurfaceProbability = 0.0;
    float4 subsurfaceWeights = float4(0.0, 0.0, 0.0, 0.0);
    float4 radius = float4(0.0, 0.0, 0.0, 0.0);
    if (hasSubsurface && E.film() && inputs.subsurface.w > 0.0 && lightPathCount(loadLightPath(frame.pool, slot), lightPathDiffuseShift) == 0) {
        radius = subsurfaceRadius(inputs.subsurface.xyz, wavelengths);
        const float4 weights = select(radius > 0.0, float4(1.0, 1.0, 1.0, 1.0) * inputs.subsurface.w, float4(0.0, 0.0, 0.0, 0.0));
        subsurfaceWeights = scatter.bsdf.splitSubsurface(weights, subsurfaceProbability);
        E.splitSubsurface(frame, path, subsurfaceProbability);
    }
    //! A slot has one shadow ray, so a subsurface path lights its entry or its exit by a coin flip; each light sample scales by the inverse of its chance.
    path.setReceiver(E.receiver(frame, path, scatter.bsdf, surface));
    PathState lit = path;
    lit.throughput /= 1.0 - 0.5 * subsurfaceProbability;
    const bool subsurface = hasSubsurface && bsdfU.z < subsurfaceProbability;
    if (subsurface && updates) {
        stopRadianceCacheUpdate(frame.cache, slot);
        path.setFlag(pathFlagCacheUpdate, false);
        lit.setFlag(pathFlagCacheUpdate, false);
    }
    //! A subsurface vertex asks for the light of its entry, which ShadeSubsurface may move to the exit by a coin flip.
    if (E.lights(frame, path))
        requestDirectLight(frame, slot, lit, shadowOrigin, view, context.geometricNormal.xyz,
                           (backfacing ? directRequestBackfacing : 0u) | (subsurface ? directRequestSubsurface : 0u) | shadowLift);
    //! ShadeSubsurface walks to the exit, so the ray queries of the walk take no registers of Shade; the hit field keeps the radius.
    if (subsurface) {
        path.throughput *= subsurfaceWeights / subsurfaceProbability;
        path.origin = position;
        path.cone = cone;
        frame.pool.hit[slot] = asuint(radius);
        storePath(frame.pool, slot, path);
        return;
    }

    float diffuseFraction;
    const BsdfSample sample = scatter.bsdf.sample(float3(bsdfU.xy, bsdfU.z - subsurfaceProbability), diffuseFraction);
    E.scatter(frame, parity, slot, path, surface, scatter.bsdf, wavelengths, sample, diffuseFraction, cone, bsdfU.w, updates);
}

//! The BSDF sample of a path tracer vertex: it ends the path or queues it for the next Extend after Russian roulette.
void scatterFilmPath(WavefrontFrame frame, uint parity, uint slot, PathState path, Surface surface, PrincipledBsdf bsdf, Wavelengths wavelengths,
                     BsdfSample sample, float diffuseFraction, RayCone cone, float roulette, bool updates) {
    if (sample.pdf <= 0.0 || all(sample.weight <= 0.0)) {
        finishPath(frame.film, path);
        storePath(frame.pool, slot, path);
        pushFree(frame, slot);
        return;
    }
    path.throughput *= sample.weight;
    if (updates)
        deferRadianceCacheThroughput(frame.cache, wavelengths, slot, sample.weight);
    if (path.depth() == 0) {
        path.diffuseFraction = diffuseFraction;
    }
    if ((sample.flags & bsdfFlagDispersive) != 0)
        path.setFlag(pathFlagSecondaryTerminated, true);
    const bool delta = (sample.flags & bsdfFlagDelta) != 0;
    path.setFlag(pathFlagDelta, delta);
    path.previousPdf = delta ? 0.0 : sample.pdf;
    if (!delta)
        recordScatterPdf(frame.pool, slot, sample.pdf);
    path.origin = spawnOrigin(surface, sample.direction);
    path.direction = sample.direction;
    const float roughness = bsdf.roughness();
    path.cone = delta ? cone : widenRayCone(cone, roughness * roughness);
    recordLightPath(frame.pool, slot, bsdfLightPathEvent(sample.flags));
    continueOrFinish(frame, parity, slot, path, roulette);
}

