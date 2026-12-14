import NoorRHI;
import Lights.SgLighting;
import Lights.Lights;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.PathEvents;
import Wavefront.Media;
import Wavefront.Direct;
import Wavefront.Extend;
import Wavefront.Shade;
import Wavefront.Shadow;
import Bsdf.Principled;
import Common.Math;
import Common.Random;
import Common.RayCone;
import Materials.Closure;
import Scene.SceneSurface;
import Spectral.Wavelengths;

//! The path tracer: every light that a path finds goes to the film.
struct FilmEvents : IPathEvents {
    static bool film() { return true; }
    static Wavelengths wavelengths(SceneRecord scene, PathState path) { return pathWavelengths(scene, path); }
    static MissLights rayLights(WavefrontFrame frame, uint slot, inout PathState path, uint lightPath, Wavelengths wavelengths, float tMax, bool misses) {
        MissLights lights;
        addRadiance(frame, path, wavelengths,
                    path.throughput * lightsAlongRay(SceneRecord(frame.scene), path, lightPath, wavelengths, tMax, misses, lights));
        return lights;
    }
    static void hitDistance(WavefrontFrame frame, PathState path, float t) { splitHitDistance(frame.film, path, t); }
    static void crossMedium(WavefrontFrame frame, PathState path, MediumRange range, float tEnd, Wavelengths wavelengths, bool scatters, float kept) {}
    static void miss(WavefrontFrame frame, uint slot, inout PathState path, Wavelengths wavelengths, MediumRange range, MissLights lights) {
        addMissLight(frame, slot, path, wavelengths, range, lights);
    }
    static void end(WavefrontFrame frame, PathState path) { finishPath(frame.film, path); }
    static void holdout(WavefrontFrame frame, uint slot, PathState path, float3 view, float distance, uint instance) {
        if (path.depth() == 0)
            countTransparentSample(frame.film, path.pixel);
        writePrimaryAovs(frame.film, path, float3(0.0, 0.0, 0.0), view, distance, instance);
        finishPath(frame.film, path);
    }
    static void reach(WavefrontFrame frame, uint slot, inout PathState path, Surface surface, PathHit hit) {}
    static bool vertex(WavefrontFrame frame, uint slot, inout PathState path, Surface surface, PathHit hit, PackedClosure closure, Wavelengths wavelengths,
                       float4 emission, float emissionWeight, float emissionPdf, float4 cached, bool ends) {
        if (any(emission > 0.0))
            addRadiance(frame, path, wavelengths, path.throughput * emission * emissionWeight);
        if (any(cached > 0.0))
            addRadiance(frame, path, wavelengths, path.throughput * cached);
        return !ends;
    }
    static void splitSubsurface(WavefrontFrame frame, PathState path, float probability) {}
    static float4 bsdfPattern(WavefrontFrame frame, PathState path) { return bouncePattern(frame, path, 1); }
    static LightReceiver receiver(WavefrontFrame frame, PathState path, PrincipledBsdf bsdf, Surface surface) {
        return depthReceiver(frame, path, bsdf.lightReceiver(-path.direction));
    }
    static bool lights(WavefrontFrame frame, PathState path) { return true; }
    static bool lastVertex(WavefrontFrame frame, PathState path) { return isLastVertex(frame, path); }
    static void scatter(WavefrontFrame frame, uint parity, uint slot, PathState path, Surface surface, PrincipledBsdf bsdf, Wavelengths wavelengths,
                        BsdfSample sample, float diffuseFraction, RayCone cone, float roulette, bool updates) {
        scatterFilmPath(frame, parity, slot, path, surface, bsdf, wavelengths, sample, diffuseFraction, cone, roulette, updates);
    }
    static void queueShadow(WavefrontFrame frame, uint parity, uint slot, PathState path, LightSample light, float3 position, float3 origin, float4 u,
                            BsdfValue value, float diffuseFraction, float4 local, float4 contribution, bool evaluated) {
        const SceneRecord scene = SceneRecord(frame.scene);
        float4 traced = contribution;
        if (!evaluated) {
            const float weight = shadowRouletteWeight(luminance(pathWavelengths(scene, path).toFilm(contribution)) * frame.film.exposure, raySeed(frame, path, 11));
            if (weight == 0.0)
                return;
            traced *= weight;
        }
        writeShadowRay(frame, parity, slot, scene, path, light, position, origin, diffuseFraction, traced, evaluated);
    }
    static void arrive(WavefrontFrame frame, uint slot, PathState path, float4 origin, float3 direction) { addShadowLight(frame, slot, path, origin, direction); }
};
