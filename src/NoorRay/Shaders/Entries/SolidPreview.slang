import NoorRHI;
import Common.Math;
import Raster.Records;
import Scene.Camera;
import Scene.Motion;
import Scene.SceneSurface;

//! The grey of Blender's solid view and its background, in linear sRGB.
static const float3 solidGrey = float3(0.6, 0.6, 0.6);
static const float3 solidBackground = float3(0.05, 0.05, 0.05);

//! A light from the upper left behind the viewer, and light from the view, as Blender's studio light in the solid view.
float3 shadeSolid(float3 normal, float3 direction, CameraRecord camera) {
    const float3 key = normalize(transformVector(camera.cameraToWorld, float3(-0.4, 0.6, 0.7)));
    const float lit = 0.2 + 0.55 * saturate(dot(normal, key)) + 0.25 * saturate(-dot(normal, direction));
    return solidGrey * lit;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void solidPreview(uint3 id : SV_DispatchThreadID) {
    const SolidPreviewArguments arguments = rootArguments<SolidPreviewArguments>();
    if (id.x >= arguments.width || id.y >= arguments.height)
        return;
    const SceneRecord scene = SceneRecord(arguments.scene);
    const CameraRecord camera = arguments.camera[0];
    const uint stored = arguments.visibility.Load(int2(id.xy)).x;
    if (stored == 0 || arguments.drawCount == 0) {
        arguments.destination[id.xy] = float4(solidBackground, 1.0);
        return;
    }
    //! The draw whose first triangle id is the largest one not above the stored id.
    uint low = 0;
    uint high = arguments.drawCount;
    while (high - low > 1) {
        const uint middle = (low + high) / 2;
        if (arguments.draws[middle].x <= stored - 1)
            low = middle;
        else
            high = middle;
    }
    const uint2 draw = arguments.draws[low];
    const uint primitive = stored - 1 - draw.x;
    const InstanceData instance = scene.instances[draw.y];
    const MeshRecord mesh = scene.meshes[instance.meta.x];
    const uint3 vertices = loadTriangle(mesh, primitive);
    const float3 p0 = transformPoint(instance.objectToWorld, loadPosition(mesh, vertices.x));
    const float3 e1 = transformPoint(instance.objectToWorld, loadPosition(mesh, vertices.y)) - p0;
    const float3 e2 = transformPoint(instance.objectToWorld, loadPosition(mesh, vertices.z)) - p0;
    const CameraRay ray = generateCameraRay(camera, (float2(id.xy) + 0.5) / float2(arguments.width, arguments.height), float2(0.5, 0.5), 550.0);
    float3 normal = safeNormalize(cross(e1, e2));
    //! The barycentrics of the ray on the triangle plane, clamped onto the triangle, weigh the smooth normals.
    const float3 p = cross(ray.direction, e2);
    const float determinant = dot(e1, p);
    if (!isNull(mesh.normals) && abs(determinant) > 1e-20) {
        const float3 s = ray.origin - p0;
        const float2 uv = saturate(float2(dot(s, p), dot(ray.direction, cross(s, e1))) / determinant);
        const float3 weights = float3(saturate(1.0 - uv.x - uv.y), uv.x, uv.y);
        const uint3 elements = streamElements(mesh, meshCornerNormals, primitive, vertices);
        const float3 smooth = interpolate(loadNormal(mesh, elements.x, 0.5), loadNormal(mesh, elements.y, 0.5), loadNormal(mesh, elements.z, 0.5), weights);
        const float3 world = safeNormalize(transformNormal(instance.worldToObject, smooth));
        if (dot(world, world) > 0.0)
            normal = world;
    }
    if (dot(normal, ray.direction) > 0.0)
        normal = -normal;
    arguments.destination[id.xy] = float4(shadeSolid(normal, ray.direction, camera), 1.0);
}
