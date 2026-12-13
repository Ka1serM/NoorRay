import NoorRHI;
import Lights.SgLighting;
import Lights.Lights;
import Wavefront.Records;
import Wavefront.PathState;
import Wavefront.Media;
import Bsdf.Principled;
import Common.RayCone;
import Materials.Closure;
import Scene.SceneSurface;
import Spectral.Wavelengths;

//! The environment and the sun that a ray which leaves the scene sees, as radiance in xyz and light pdf in w, which rayLights finds with the lights along
//! the ray; zero radiance where the ray does not see them.
struct MissLights {
    float4 environment;
    float4 sun;
    uint directional;
};

//! What the wavefront kernels do with the light that a path finds: FilmEvents adds it to the film; path resampling can stream it into reservoirs
//! instead, while the kernels trace, shade and sample lights the same way.
interface IPathEvents {
    //! True when the path adds its light to the film and writes the guides of the denoiser.
    static bool film();
    static Wavelengths wavelengths(SceneRecord scene, PathState path);
    //! The analytic lights that the ray of the path passes before tMax and, when it misses, the lights that miss takes.
    static MissLights rayLights(WavefrontFrame frame, uint slot, inout PathState path, uint lightPath, Wavelengths wavelengths, float tMax, bool misses);
    //! The hit distance of the ray after the primary vertex, for the lighting split of the denoiser.
    static void hitDistance(WavefrontFrame frame, PathState path, float t);
    //! The ray of the path passed the media before tEnd without an event: kept is the mean share of the throughput that tracking left it.
    static void crossMedium(WavefrontFrame frame, PathState path, MediumRange range, float tEnd, Wavelengths wavelengths, bool scatters, float kept);
    static void miss(WavefrontFrame frame, uint slot, inout PathState path, Wavelengths wavelengths, MediumRange range, MissLights lights);
    static void end(WavefrontFrame frame, PathState path);
    static void holdout(WavefrontFrame frame, uint slot, PathState path, float3 view, float distance, uint instance);
    //! A surface hit that the path shades, before its emission.
    static void reach(WavefrontFrame frame, uint slot, inout PathState path, Surface surface, PathHit hit);
    //! The vertex at a surface hit with its emission, the MIS weight and NEE pdf of the emission, and the light of the radiance cache where the path ends in it.
    //! Returns true if the path goes on.
    static bool vertex(WavefrontFrame frame, uint slot, inout PathState path, Surface surface, PathHit hit, PackedClosure closure, Wavelengths wavelengths,
                       float4 emission, float emissionWeight, float emissionPdf, float4 cached, bool ends);
    //! The vertex may walk below its surface with this chance.
    static void splitSubsurface(WavefrontFrame frame, PathState path, float probability);
    //! The random numbers of the BSDF sample at the vertex, w for Russian roulette.
    static float4 bsdfPattern(WavefrontFrame frame, PathState path);
    static LightReceiver receiver(WavefrontFrame frame, PathState path, PrincipledBsdf bsdf, Surface surface);
    //! Whether the vertex takes a light sample.
    static bool lights(WavefrontFrame frame, PathState path);
    //! The vertex takes no BSDF sample after the light sample, which then has no MIS.
    static bool lastVertex(WavefrontFrame frame, PathState path);
    //! The BSDF sample that continues the path from the vertex; it ends the path or queues it for the next Extend.
    static void scatter(WavefrontFrame frame, uint parity, uint slot, PathState path, Surface surface, PrincipledBsdf bsdf, Wavelengths wavelengths,
                        BsdfSample sample, float diffuseFraction, RayCone cone, float roulette, bool updates);
    //! The light sample of a vertex at position, whose shadow ray starts at origin: local is the light that the vertex reflects, contribution that of
    //! the path.
    static void queueShadow(WavefrontFrame frame, uint parity, uint slot, PathState path, LightSample light, float3 position, float3 origin, float4 u,
                            BsdfValue value, float diffuseFraction, float4 local, float4 contribution, bool evaluated);
    //! The shadow ray of the slot reached its light.
    static void arrive(WavefrontFrame frame, uint slot, PathState path, float4 origin, float3 direction);
};
