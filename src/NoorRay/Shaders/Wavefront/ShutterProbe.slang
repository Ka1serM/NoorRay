import NoorRHI;
import Denoise.Records;
import Common.Math;
import Common.Random;
import Scene.Camera;
import Scene.Motion;

//! The primary ray through the pixel centre, or through the fixed sub-pixel position of the frame.
CameraRay pixelRay(WavefrontFrame frame, CameraRecord camera, uint2 pixel) {
    const float2 jitter = frame.limits.z >= 0.0 ? frame.limits.zw : float2(0.5, 0.5);
    return generateCameraRay(camera, (float2(pixel) + jitter) / float2(frame.film.width, frame.film.height), float2(0.5, 0.5), 550.0);
}

float3 cameraForward(CameraRecord camera) { return -normalize(float3(camera.cameraToWorld[0].z, camera.cameraToWorld[1].z, camera.cameraToWorld[2].z)); }

//! The world position of a mesh surface point in the previous frame, from the motion of its instance.
float3 previousPosition(SceneRecord scene, uint objectId, float3 world) {
    if ((objectId & objectIdGaussian) != 0 || objectId >= scene.counts.x)
        return world;
    const InstanceData instance = scene.instances[objectId];
    return transformPoint(instance.previousObjectToWorld, transformPoint(instance.worldToObject, world));
}

//! The world position in the frame before of the point that the primary hit of a film pixel shows: from the offset that the hit wrote, which
//! follows a deforming mesh, or else from the motion of its instance.
float3 previousFilmPosition(SceneRecord scene, FilmRecord film, uint index, uint objectId, float3 world) {
    if ((objectId & objectIdGaussian) != 0 || objectId >= scene.counts.x)
        return world;
    if (!isNull(film.motion)) {
        const uint2 packed = film.motion[index];
        const float2 last = unpackHalf2(packed.y);
        if (last.y != 0.0)
            return world + float3(unpackHalf2(packed.x), last.x);
    }
    return previousPosition(scene, objectId, world);
}

//! The shutter times that the guides of a moving scene probe per pixel.
static const uint shutterProbes = 4;

//! What the camera ray of a pixel sees over the shutter: how much it changes from 0 to 1, and the depth and motion of its nearest hit.
struct ShutterGuide {
    float change;
    float viewZ;
    float2 motion;
};

//! The motion to the previous frame in film pixels of a point that the camera sees now.
float2 filmMotion(CameraRecord camera, CameraRecord before, float3 world, float3 previous, FilmRecord film) {
    float2 current;
    float2 last;
    if (!projectToFilm(camera, camera.worldToCamera, world, current) || !projectToFilm(before, before.worldToCamera, previous, last))
        return float2(0.0, 0.0);
    return (last - current) * float2(film.width, film.height);
}

float2 filmMotion(SceneRecord scene, CameraRecord camera, CameraRecord before, uint objectId, float3 world, FilmRecord film) {
    return filmMotion(camera, before, world, previousPosition(scene, objectId, world), film);
}

//! Traces the camera ray of the pixel at stratified times of the shutter. A pixel whose probes hit other instances or depths lies in a motion blur
//! streak, where the one time of the traced sample would give DLSS-RR guides that change from pixel to pixel; the streak then has smooth guides.
ShutterGuide probeShutter(WavefrontFrame frame, SceneRecord scene, CameraRecord camera, CameraRecord before, uint2 pixel) {
    ShutterGuide guide = { 0.0, 0.0, float2(0.0, 0.0) };
    const FilmRecord film = frame.film;
    const float offset = uintToFloat(hashCombine(hashCombine(pixel.x, pixel.y), frame.settings.z));
    uint instances[shutterProbes];
    float depths[shutterProbes];
    float nearest = 1e30;
    [unroll]
    for (uint k = 0; k < shutterProbes; ++k) {
        const float time = shutterTime(scene, (float(k) + offset) / float(shutterProbes));
        const CameraRecord moved = movedCamera(scene, camera, time);
        const CameraRay ray = pixelRay(frame, moved, pixel);
        RayDesc desc;
        desc.Origin = ray.origin;
        desc.Direction = ray.direction;
        desc.TMin = 0.0;
        desc.TMax = 1e30;
        RayHit hit;
        const bool found = ray.valid && traceRayInline(scene.tlas, meshRayFlags, instanceMaskCamera, desc, time, hit);
        instances[k] = found ? hit.instanceId : invalidIndex;
        depths[k] = found ? hit.t : 0.0;
        if (!found || hit.t >= nearest)
            continue;
        nearest = hit.t;
        const float3 world = ray.origin + ray.direction * hit.t;
        guide.viewZ = max(dot(world - cameraPosition(moved), cameraForward(moved)), 1e-4);
        guide.motion = filmMotion(scene, camera, before, hit.instanceId, world, film);
    }
    uint same = 0;
    [unroll]
    for (uint i = 0; i < shutterProbes; ++i) {
        uint count = 0;
        [unroll]
        for (uint j = 0; j < shutterProbes; ++j)
            count += instances[i] == instances[j] && abs(depths[i] - depths[j]) <= 0.02 * max(depths[i], depths[j]) ? 1u : 0u;
        same = max(same, count);
    }
    guide.change = saturate(2.0 * float(shutterProbes - same) / float(shutterProbes));
    if (nearest == 1e30)
        guide.viewZ = denoiseSkyViewZ;
    return guide;
}

//! The extra samples of a pixel in a motion blur streak, at other times of the shutter; DLSS-RR has no history of a streak that moved on.
static const uint streakSamples = 0u;

//! Probes the shutter of a pixel of a realtime frame of a moving scene before it traces, and keeps the guide for the DLSS-RR guides.
ShutterGuide keepShutterGuide(WavefrontFrame frame, uint pixel) {
    const FilmRecord film = frame.film;
    ShutterGuide guide = { 0.0, 0.0, float2(0.0, 0.0) };
    const SceneRecord scene = SceneRecord(frame.scene);
    if (isNull(film.shutter) || film.accumulate != 0 || !sceneMoves(scene))
        return guide;
    const CameraRecord camera = frame.camera[0];
    const CameraRecord before = isNull(frame.previousCamera) ? camera : frame.previousCamera[0];
    guide = probeShutter(frame, scene, camera, before, uint2(pixel % film.width, pixel / film.width));
    film.shutter[pixel] = float4(guide.change, guide.viewZ, guide.motion);
    return guide;
}
