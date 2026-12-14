import NoorRHI;
__exported import Denoise.Records;
import Common.Math;
import Scene.Camera;
import Scene.Motion;
import Wavefront.ShutterProbe;

//! The split sums are planes of one value for all pixels, so that neighbouring threads read neighbouring floats.
struct FilmSums {
    Ptr<float> base;
    uint planeSize;
    float get(uint value) { return base[value * planeSize]; }
    float3 get3(uint value) { return float3(get(value), get(value + 1), get(value + 2)); }
    void add(uint value, float amount, bool keeps) { base[value * planeSize] = (keeps ? base[value * planeSize] : 0.0) + amount; }
};

FilmSums filmSums(DenoiseArguments arguments, FilmRecord film, uint index) {
    FilmSums sums;
    sums.base = arguments.filmSums + index;
    sums.planeSize = film.width * film.height;
    return sums;
}

float3 loadFilm(AtomicPtr<float> target) { return float3(atomicLoad(target), atomicLoad(target + 1), atomicLoad(target + 2)); }

void storeFilm(AtomicPtr<float> target, float3 value) {
    atomicStore(target, value.x);
    atomicStore(target + 1, value.y);
    atomicStore(target + 2, value.z);
}

//! The primary surface of a pixel: of this frame, or the mean of the surfaces of the accumulated film; a depth of zero has no surface.
struct DenoiseSurface {
    float3 diffuseAlbedo;
    float roughness;
    float3 specularAlbedo;
    float3 normal;
    float depth;
};

DenoiseSurface loadSurface(DenoiseArguments arguments, FilmRecord film, uint index) {
    DenoiseSurface surface;
    if ((arguments.flags & denoiseFlagFilm) == 0) {
        const bool split = film.splitsLighting != 0;
        const float4 diffuse = split ? film.demodulation[index * 2] : float4(0.0, 0.0, 0.0, 0.0);
        const float4 normalDepth = film.normalDepth[index];
        surface.diffuseAlbedo = diffuse.xyz;
        surface.roughness = diffuse.w;
        surface.specularAlbedo = split ? film.demodulation[index * 2 + 1].xyz : float3(0.0, 0.0, 0.0);
        surface.normal = normalDepth.xyz;
        surface.depth = normalDepth.w;
        return surface;
    }
    const FilmSums sums = filmSums(arguments, film, index);
    const float surfaces = sums.get(denoiseFilmSurfaces);
    const float scale = surfaces > 0.0 ? 1.0 / surfaces : 0.0;
    surface.diffuseAlbedo = sums.get3(denoiseFilmDiffuseAlbedo) * scale;
    surface.roughness = sums.get(denoiseFilmDiffuseAlbedo + 3) * scale;
    surface.specularAlbedo = sums.get3(denoiseFilmSpecularAlbedo) * scale;
    surface.normal = safeNormalize(sums.get3(denoiseFilmNormalDepth));
    surface.depth = sums.get(denoiseFilmNormalDepth + 3) * scale;
    return surface;
}

//! Per pixel, before the first frame of an accumulation that denoises once: clears the lighting split, which then sums all its frames.
void clearDenoise(DenoiseClearArguments arguments, uint2 pixel) {
    if (pixel.x >= arguments.width || pixel.y >= arguments.height)
        return;
    const AtomicPtr<float> lighting = arguments.lighting + (pixel.y * arguments.width + pixel.x) * lightingStride;
    [unroll]
    for (uint i = 0; i < lightingStride; ++i)
        atomicStore(lighting + i, 0.0);
}

//! Per pixel, after the frame is traced: adds the primary surface of this frame to the guide sums of the film, or starts them on the first frame of an
//! accumulation.
void gatherDenoise(DenoiseArguments arguments, uint2 pixel) {
    const FilmRecord film = WavefrontFrame(arguments.frame).film;
    if (pixel.x >= film.width || pixel.y >= film.height)
        return;
    const uint index = pixel.y * film.width + pixel.x;
    const FilmSums sums = filmSums(arguments, film, index);
    const bool keeps = film.accumulate != 0;
    const float4 normalDepth = film.normalDepth[index];
    const bool surface = normalDepth.w > 0.0;
    const float4 zero = float4(0.0, 0.0, 0.0, 0.0);
    const float4 diffuse = surface ? film.demodulation[index * 2] : zero;
    const float4 specular = surface ? film.demodulation[index * 2 + 1] : zero;
    const float4 normal = surface ? normalDepth : zero;
    sums.add(denoiseFilmSurfaces, surface ? 1.0 : 0.0, keeps);
    sums.add(denoiseFilmFrames, 1.0, keeps);
    sums.add(denoiseFilmFogOpacity, film.splitsLighting != 0 ? film.demodulation[index * 2 + 1].w : 0.0, keeps);
    [unroll]
    for (uint i = 0; i < 4; ++i) {
        sums.add(denoiseFilmDiffuseAlbedo + i, diffuse[i], keeps);
        sums.add(denoiseFilmNormalDepth + i, normal[i], keeps);
    }
    [unroll]
    for (uint i = 0; i < 3; ++i)
        sums.add(denoiseFilmSpecularAlbedo + i, specular[i], keeps);
    //! The motion to the film before, from the first frame: the instances keep the transforms of that film only until the scene uploads them again.
    if (!keeps) {
        const WavefrontFrame frame = WavefrontFrame(arguments.frame);
        const CameraRecord camera = frame.camera[0];
        const CameraRay ray = pixelRay(frame, camera, pixel);
        const float3 world = ray.origin + ray.direction * (surface ? normalDepth.w : 1e5);
        const float3 previous = previousFilmPosition(SceneRecord(frame.scene), film, index, surface ? film.objectIds[index] : invalidIndex, world);
        const float2 motion = filmMotion(camera, arguments.previousCamera[0], world, previous, film);
        sums.add(denoiseFilmMotion, motion.x, false);
        sums.add(denoiseFilmMotion + 1, motion.y, false);
    }
}

//! Per pixel, before Accumulate clears the frame sums: writes the guides of DLSS-RR.
void prepareDenoise(DenoiseArguments arguments, uint2 pixel) {
    const WavefrontFrame frame = WavefrontFrame(arguments.frame);
    const FilmRecord film = frame.film;
    if (pixel.x >= film.width || pixel.y >= film.height)
        return;
    const uint index = pixel.y * film.width + pixel.x;
    const CameraRecord camera = frame.camera[0];
    const DenoiseSurface primary = loadSurface(arguments, film, index);
    const float depth = primary.depth;
    const CameraRay ray = pixelRay(frame, camera, pixel);
    const float3 origin = cameraPosition(camera);
    const float3 world = ray.origin + ray.direction * (depth > 0.0 ? depth : 1e5);
    const float viewZ = depth > 0.0 ? max(dot(world - origin, cameraForward(camera)), 1e-4) : denoiseSkyViewZ;
    const SceneRecord scene = SceneRecord(frame.scene);
    const CameraRecord before = arguments.previousCamera[0];
    const bool filmed = (arguments.flags & denoiseFlagFilm) != 0;
    //! A film takes the motion that its first frame kept, toward the film before it in an animation.
    const float2 motion = filmed ? float2(filmSums(arguments, film, index).get(denoiseFilmMotion), filmSums(arguments, film, index).get(denoiseFilmMotion + 1))
                                 : filmMotion(camera, before, world, previousFilmPosition(scene, film, index, depth > 0.0 ? film.objectIds[index] : invalidIndex, world), film);

    if ((arguments.flags & denoiseFlagReconstruct) != 0) {
        const AtomicPtr<float> lighting = film.lighting + index * lightingStride;
        const float2 specularHit = float2(atomicLoad(lighting + lightingSpecularHit), atomicLoad(lighting + lightingSpecularHit + 1));
        //! The split of a film holds the sums of all its frames.
        if (!filmed) {
            [unroll]
            for (uint i = 0; i < lightingStride; ++i)
                atomicStore(lighting + i, 0.0);
        }
        const bool surface = depth > 0.0;
        //! The sky values of the DLSS-RR guide; the demodulation of a pixel without a surface is from an earlier frame, but its fog opacity is of this frame.
        const float3 diffuseAlbedo = surface ? primary.diffuseAlbedo : float3(0.5, 0.5, 0.5);
        const float3 specularAlbedo = surface ? primary.specularAlbedo : float3(0.0, 0.0, 0.0);
        float opacity = film.demodulation[index * 2 + 1].w;
        if (filmed) {
            const FilmSums sums = filmSums(arguments, film, index);
            opacity = sums.get(denoiseFilmFogOpacity) / max(sums.get(denoiseFilmFrames), 1.0);
        }
        opacity = saturate(opacity);
        //! A motion blur streak is diffuse light of albedo one that faces the camera, like fog, at the depth and with the motion of its nearest surface.
        ShutterGuide shutter = { 0.0, viewZ, motion };
        if (!filmed && sceneMoves(scene) && !isNull(film.shutter)) {
            const float4 kept = film.shutter[index];
            shutter = { kept.x, kept.y, kept.zw };
        }
        opacity = max(opacity, shutter.change);
        //! Fog in front of the surface or the sky is diffuse light of albedo one that faces the camera: the guides fade to it by the fog opacity, with no edge.
        const float3 normal = surface ? primary.normal : float3(0.0, 0.0, 0.0);
        arguments.diffuseAlbedo[pixel] = float4(lerp(diffuseAlbedo, float3(1.0, 1.0, 1.0), opacity), 1.0);
        arguments.specularAlbedo[pixel] = float4(specularAlbedo * (1.0 - opacity), 1.0);
        arguments.normals[pixel] = float4(surface || opacity > 0.0 ? safeNormalize(lerp(normal, -ray.direction, opacity)) : float3(0.0, 0.0, 0.0), 0.0);
        arguments.roughness[pixel] = float4(lerp(surface ? saturate(primary.roughness) : 0.0, 1.0, opacity), 0.0, 0.0, 0.0);
        //! The depth along the view axis turns negative behind a panorama, so its pixels take the distance.
        const float primaryZ = surface && camera.meta.x >= cameraTypeEquirectangular ? depth : viewZ;
        arguments.depth[pixel] = float4(lerp(primaryZ, shutter.viewZ, shutter.change), 0.0, 0.0, 0.0);
        arguments.reconstructMotion[pixel] = float4(lerp(motion, shutter.motion, shutter.change), 0.0, 0.0);
        const float hitDistance = specularHit.y > 0.0 ? specularHit.x / specularHit.y : 0.0;
        arguments.specularHitDistance[pixel] = float4(surface ? min(hitDistance, denoiseSkyHitDistance) : denoiseSkyHitDistance, 0.0, 0.0, 0.0);
    }
}

//! Writes the film output and the shared output, or the colour that DLSS-RR reconstructs.
void writeDenoised(DenoiseArguments arguments, FilmRecord film, uint2 pixel, float3 color) {
    if (arguments.color.value != 0) {
        arguments.color[pixel] = float4(color, 1.0);
        return;
    }
    const uint index = pixel.y * film.width + pixel.x;
    const float4 value = float4(color, film.output[index].w);
    film.output[index] = value;
    if (film.shared.value != 0)
        film.shared[pixel] = value;
}

//! Per pixel, after Accumulate: writes the film output or the colour of DLSS-RR.
void compositeDenoise(DenoiseArguments arguments, uint2 pixel) {
    const FilmRecord film = WavefrontFrame(arguments.frame).film;
    if (pixel.x >= film.width || pixel.y >= film.height)
        return;
    writeDenoised(arguments, film, pixel, film.output[pixel.y * film.width + pixel.x].xyz);
}
