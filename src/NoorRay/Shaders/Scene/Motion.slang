import NoorRHI;
import SceneRecords;
import Common.Math;

//! Whether anything in the scene has motion keys, so that rays take a time in the shutter.
bool sceneMoves(SceneRecord scene) { return scene.motion.z != 0; }

//! The time in [0, 1] of the shutter for u in [0, 1): the shutter curve, as its quantiles, spends more of the samples where the shutter is open wider.
float shutterTime(SceneRecord scene, float u) {
    const uint count = scene.motion.x;
    if (count < 2)
        return u;
    const float position = saturate(u) * float(count - 1);
    const uint index = min(uint(position), count - 2);
    return lerp(scene.shutter[index], scene.shutter[index + 1], position - float(index));
}

Ptr<MotionKey> motionKeysAt(SceneRecord scene, uint first) {
    const Ptr<float4> keys = scene.motionKeys + first * 4;
    Ptr<MotionKey> result;
    result.low = keys.low;
    result.high = keys.high;
    return result;
}

void writeRows(float3x4 matrix, out float4 rows[3]) {
    rows[0] = matrix[0];
    rows[1] = matrix[1];
    rows[2] = matrix[2];
}

//! The transforms of an instance at a time of the shutter, as InstanceData keeps them.
struct InstanceTransforms {
    float4 objectToWorld[3];
    float4 worldToObject[3];
};

InstanceTransforms instanceTransforms(SceneRecord scene, InstanceData instance, float time) {
    InstanceTransforms result;
    if (instance.motion.y < 2) {
        result.objectToWorld = instance.objectToWorld;
        result.worldToObject = instance.worldToObject;
        return result;
    }
    const float3x4 objectToWorld = interpolateMotion(motionKeysAt(scene, instance.motion.x), instance.motion.y, time);
    writeRows(objectToWorld, result.objectToWorld);
    writeRows(invertAffine(objectToWorld), result.worldToObject);
    return result;
}

//! The first key and the weight of the next for a time of the shutter, as NoorRHI interpolates the keys of a deforming BLAS.
float2 meshKey(MeshRecord mesh, float time) {
    const float position = saturate(time) * float(mesh.motionKeys - 1);
    const uint key = min(uint(position), mesh.motionKeys - 2);
    return float2(float(key), position - float(key));
}

float3 loadPosition(MeshRecord mesh, uint vertex) {
    const Ptr<float> positions = mesh.positions + vertex * 3;
    return float3(positions[0], positions[1], positions[2]);
}

//! The position of a vertex in the frame before, which differs only in the update after a position upload.
float3 loadPreviousPosition(MeshRecord mesh, uint vertex) {
    if (isNull(mesh.previousPositions))
        return loadPosition(mesh, vertex);
    const Ptr<float> positions = mesh.previousPositions + vertex * 3;
    return float3(positions[0], positions[1], positions[2]);
}

float3 loadPosition(MeshRecord mesh, uint vertex, float time) {
    if (mesh.motionKeys < 2)
        return loadPosition(mesh, vertex);
    const float2 key = meshKey(mesh, time);
    const Ptr<float> first = mesh.motionPositions + (uint(key.x) * mesh.vertexCount + vertex) * 3;
    const Ptr<float> second = first + mesh.vertexCount * 3;
    return lerp(float3(first[0], first[1], first[2]), float3(second[0], second[1], second[2]), key.y);
}

//! The normal of a normal stream element at a time of the shutter; the mesh must have normals.
float3 loadNormal(MeshRecord mesh, uint element, float time) {
    if (mesh.motionKeys < 2 || isNull(mesh.motionNormals))
        return unpackOctahedral(mesh.normals[element]);
    const uint count = (mesh.cornerStreams & meshCornerNormals) != 0 ? mesh.triangleCount * 3 : mesh.vertexCount;
    const float2 key = meshKey(mesh, time);
    const uint first = uint(key.x) * count + element;
    return safeNormalize(lerp(unpackOctahedral(mesh.motionNormals[first]), unpackOctahedral(mesh.motionNormals[first + count]), key.y));
}

//! A light record at a time of the shutter: a triangle light follows its instance and its mesh, an analytic light its motion keys.
LightRecord loadLight(SceneRecord scene, uint index, float time) {
    LightRecord light = scene.lights[index];
    if (!sceneMoves(scene))
        return light;
    if (light.meta.x == lightTypeTriangle) {
        const InstanceData instance = scene.instances[light.meta.y];
        const MeshRecord mesh = scene.meshes[instance.meta.x];
        if (instance.motion.y < 2 && mesh.motionKeys < 2)
            return light;
        const InstanceTransforms transforms = instanceTransforms(scene, instance, time);
        const Ptr<uint> indices = mesh.indices + light.meta.z * 3;
        const float3 p0 = transformPoint(transforms.objectToWorld, loadPosition(mesh, indices[0], time));
        const float3 p1 = transformPoint(transforms.objectToWorld, loadPosition(mesh, indices[1], time));
        const float3 p2 = transformPoint(transforms.objectToWorld, loadPosition(mesh, indices[2], time));
        light.position.xyz = p0;
        light.tangent.xyz = p1 - p0;
        light.bitangent.xyz = p2 - p0;
        light.radiance.w = 0.5 * length(cross(p1 - p0, p2 - p0));
        return light;
    }
    if (isNull(scene.lightMotion))
        return light;
    const LightMotion motion = scene.lightMotion[index];
    if (motion.keys.y < 2)
        return light;
    float4 lightToWorld[3];
    writeRows(interpolateMotion(motionKeysAt(scene, motion.keys.x), motion.keys.y, time), lightToWorld);
    const float3 position = transformPoint(lightToWorld, transformPoint(motion.referenceToLight, light.position.xyz));
    const float3 direction = transformVector(lightToWorld, transformVector(motion.referenceToLight, light.direction.xyz));
    float3 tangent = transformVector(lightToWorld, transformVector(motion.referenceToLight, light.tangent.xyz));
    float3 bitangent = transformVector(lightToWorld, transformVector(motion.referenceToLight, light.bitangent.xyz));
    //! The axes of a rect or a disk are its half extents; the other lights keep unit axes.
    if (light.meta.x != lightTypeRect && light.meta.x != lightTypeDisk) {
        tangent = safeNormalize(tangent);
        bitangent = safeNormalize(bitangent);
    }
    light.position.xyz = position;
    light.direction.xyz = safeNormalize(direction);
    light.tangent.xyz = tangent;
    light.bitangent.xyz = bitangent;
    return light;
}

//! The camera at a time of the shutter: the first keys of the scene are those of the camera.
CameraRecord movedCamera(SceneRecord scene, CameraRecord camera, float time) {
    if (scene.motion.y < 2)
        return camera;
    const float3x4 cameraToWorld = interpolateMotion(motionKeysAt(scene, scene.motion.w), scene.motion.y, time);
    writeRows(cameraToWorld, camera.cameraToWorld);
    writeRows(invertAffine(cameraToWorld), camera.worldToCamera);
    return camera;
}
