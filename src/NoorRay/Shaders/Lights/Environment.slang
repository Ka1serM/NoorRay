import NoorRHI;
import SceneRecords;
import Common.Math;
import Common.Sampling;

bool hasEnvironmentTexture(SceneRecord scene) { return scene.environment.x != 0; }

//! Linear sRGB radiance seen along a world direction.
float3 environmentRadiance(SceneRecord scene, float3 direction) {
    const float strength = scene.environmentColor.w;
    if (!hasEnvironmentTexture(scene))
        return scene.environmentColor.xyz * strength;
    TextureHandle texture;
    texture.value = scene.environment.x;
    SamplerHandle sampler;
    sampler.value = scene.environment.y;
    const float2 uv = environmentUv(scene, direction);
    return max(texture.SampleLevel(sampler, uv, 0.0).xyz, 0.0) * strength;
}

//! What a camera ray that misses the scene sees: the environment, or black when it is hidden from the camera.
float3 backgroundRadiance(SceneRecord scene, float3 direction) {
    if (scene.sceneCenter.w != environmentVisible)
        return float3(0.0);
    if (scene.environmentCamera.x == 0)
        return environmentRadiance(scene, direction);
    TextureHandle texture;
    texture.value = scene.environmentCamera.x;
    SamplerHandle sampler;
    sampler.value = scene.environmentCamera.y;
    return max(texture.SampleLevel(sampler, environmentUv(scene, direction), 0.0).xyz, 0.0) * scene.environmentColor.w;
}

bool hasEnvironmentTable(SceneRecord scene) { return scene.environment.z != 0 && scene.environment.w != 0; }

//! The first cell of a level of the pyramid over 2^(k + 1) by 2^k cells, for a level up to k; the total follows the two cells of level k.
uint environmentLevelOffset(uint cells, uint level) { return (4u * cells - 4u * (cells >> (2u * level))) / 3u; }

float environmentTotal(SceneRecord scene) {
    const uint cells = scene.environment.z * scene.environment.w;
    return scene.environmentPyramid[environmentLevelOffset(cells, firstbithigh(scene.environment.w)) + 2u];
}

//! The weight of the environment against the lights: its mean luminance over the sphere times the factor of the host.
float environmentSelectionWeight(SceneRecord scene) {
    if (!hasEnvironmentTable(scene))
        return scene.environmentParams.y;
    //! The cells hold luminance times sin(theta), and the sines of the rows sum to 1 / sin(pi / (2 rows)) per column.
    const float rows = float(scene.environment.w);
    return scene.environmentParams.y * environmentTotal(scene) * sin(pi / (2.0 * rows)) / float(scene.environment.z);
}

//! The solid angle density of a cell chosen in proportion to its weight with the direction spread evenly over its rectangle of the map.
float environmentCellPdf(SceneRecord scene, uint2 cell, float2 uv) {
    const uint width = scene.environment.z;
    const uint height = scene.environment.w;
    const float sinTheta = sin(pi * uv.y);
    const float total = environmentTotal(scene);
    if (sinTheta <= 0.0 || total <= 0.0)
        return 0.0;
    const float discrete = scene.environmentPyramid[cell.y * width + cell.x] / total;
    return discrete * float(width * height) / (2.0 * pi * pi * sinTheta);
}

//! The solid angle density of sampleEnvironment, without the environment selection probability.
float environmentPdf(SceneRecord scene, float3 direction) {
    if (!hasEnvironmentTable(scene) || environmentTotal(scene) <= 0.0)
        return invFourPi;
    const float2 uv = environmentUv(scene, direction);
    const uint width = scene.environment.z;
    const uint height = scene.environment.w;
    const uint2 cell = uint2(min(uint(uv.x * float(width)), width - 1), min(uint(uv.y * float(height)), height - 1));
    return environmentCellPdf(scene, cell, uv);
}

float3 environmentDirection(SceneRecord scene, float2 uv) { return rotateY(equirectToDirection(uv), scene.environmentParams.x); }
float2 environmentUv(SceneRecord scene, float3 direction) { return directionToEquirect(rotateY(direction, -scene.environmentParams.x)); }

//! Picks the first of two weights with probability first / (first + second) and stretches u back over [0, 1).
uint pickHalf(float first, float second, inout float u) {
    const float split = first / (first + second);
    if (u < split) {
        u = min(u / split, oneMinusEpsilon);
        return 0u;
    }
    u = min((u - split) / (1.0 - split), oneMinusEpsilon);
    return 1u;
}

//! Walks down the pyramid, choosing a column half with u.x and then a row half with u.y; what is left of u places the direction within the cell.
float3 sampleEnvironment(SceneRecord scene, float3 u, out float pdf) {
    if (!hasEnvironmentTable(scene) || environmentTotal(scene) <= 0.0) {
        pdf = invFourPi;
        return sampleUniformSphere(u.xy);
    }
    const uint width = scene.environment.z;
    const uint height = scene.environment.w;
    const uint cells = width * height;
    const uint top = firstbithigh(height);
    float2 v = min(u.xy, oneMinusEpsilon);
    const uint topOffset = environmentLevelOffset(cells, top);
    uint2 cell = uint2(pickHalf(scene.environmentPyramid[topOffset], scene.environmentPyramid[topOffset + 1u], v.x), 0u);
    for (int level = int(top) - 1; level >= 0; --level) {
        const uint offset = environmentLevelOffset(cells, uint(level));
        const uint columns = width >> uint(level);
        const uint2 first = cell * 2u;
        const uint row0 = offset + first.y * columns + first.x;
        const uint row1 = row0 + columns;
        const float a = scene.environmentPyramid[row0];
        const float b = scene.environmentPyramid[row0 + 1u];
        const float c = scene.environmentPyramid[row1];
        const float d = scene.environmentPyramid[row1 + 1u];
        const uint x = pickHalf(a + c, b + d, v.x);
        const uint y = x == 0u ? pickHalf(a, c, v.y) : pickHalf(b, d, v.y);
        cell = first + uint2(x, y);
    }
    const float2 uv = (float2(cell) + v) / float2(width, height);
    pdf = environmentCellPdf(scene, cell, uv);
    return environmentDirection(scene, uv);
}
