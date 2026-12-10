#include "Cubemap.slang"
#include "MeshTexture.slang"

static const uint vertexChannels = MeshRasterizing::vertexChannels;
static const uint splitSumSize = MeshRasterizing::splitSumSize;
//! The bend of nvdiffrec turns normals that face away from the camera towards the face normal below this cosine.
static const float normalThreshold = 0.1;
//! The standard deviation of the uv jitter of the kd smoothness term.
static const float smoothJitter = 0.005;

float3 loadVector(Ptr<float> values, uint index) {
    return float3(values[index * 3], values[index * 3 + 1], values[index * 3 + 2]);
}

void storeVector(Ptr<float> values, uint index, float3 value) {
    values[index * 3] = value.x;
    values[index * 3 + 1] = value.y;
    values[index * 3 + 2] = value.z;
}

void addVector(AtomicPtr<float> values, uint index, float3 value) {
    atomicAdd(values + index * 3, value.x);
    atomicAdd(values + index * 3 + 1, value.y);
    atomicAdd(values + index * 3 + 2, value.z);
}

float3 loadAtomicVector(AtomicPtr<float> values, uint index) {
    return float3(atomicLoad(values + index * 3), atomicLoad(values + index * 3 + 1), atomicLoad(values + index * 3 + 2));
}

uint3 getTriangle(Arguments arguments, uint triangle) {
    return uint3(arguments.triangles[triangle * 3], arguments.triangles[triangle * 3 + 1], arguments.triangles[triangle * 3 + 2]);
}

float2 loadUv(Arguments arguments, uint corner) {
    return arguments.uvs[arguments.uvTriangles[corner]];
}

uint2 getSize(Arguments arguments) {
    return uint2(arguments.projection.width, arguments.projection.height);
}

uint getPixelCount(Arguments arguments) {
    return arguments.projection.width * arguments.projection.height;
}

uint getLayerPixel(Arguments arguments, uint layer, uint pixel) {
    return layer * getPixelCount(arguments) + pixel;
}

float2 getPixelCenter(Arguments arguments, uint2 pixel) {
    return (float2(pixel) * 2.0 + 1.0) / float2(getSize(arguments)) - 1.0;
}

[Differentiable] float4 project(float3 position, no_diff MeshRasterizing::Projection projection) {
    const float3 local = float3(dot(projection.row0.xyz, position) + projection.row0.w, dot(projection.row1.xyz, position) + projection.row1.w,
                                dot(projection.row2.xyz, position) + projection.row2.w);
    return float4(local.xy * projection.lens.xy + projection.lens.zw * local.z, projection.depth.x * local.z + projection.depth.y, local.z);
}

float3 getEdgeFunctions(float4 p0, float4 p1, float4 p2, float2 pixel) {
    const float2 q0 = p0.xy - pixel * p0.w;
    const float2 q1 = p1.xy - pixel * p1.w;
    const float2 q2 = p2.xy - pixel * p2.w;
    return float3(q1.x * q2.y - q1.y * q2.x, q2.x * q0.y - q2.y * q0.x, q0.x * q1.y - q0.y * q1.x);
}

[Differentiable] float cross2(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }

    //! The perspective-correct barycentrics u and v of the pixel centre, as dr.rasterize outputs them.
    [Differentiable] float2 getBarycentrics(float4 p0, float4 p1, float4 p2, no_diff float2 pixel) {
    const float2 q0 = p0.xy - pixel * p0.w;
    const float2 q1 = p1.xy - pixel * p1.w;
    const float2 q2 = p2.xy - pixel * p2.w;
    const float3 a = float3(cross2(q1, q2), cross2(q2, q0), cross2(q0, q1));
    return a.xy / (a.x + a.y + a.z);
}

//! The pixel derivatives of the barycentrics (du/dX, du/dY, dv/dX, dv/dY), as the rast_db output of dr.rasterize.
[Differentiable] float4 getBarycentricDerivatives(float4 p0, float4 p1, float4 p2, no_diff float2 pixel, no_diff float2 pixelStep) {
    const float2 q0 = p0.xy - pixel * p0.w;
    const float2 q1 = p1.xy - pixel * p1.w;
    const float2 q2 = p2.xy - pixel * p2.w;
    const float3 a = float3(cross2(q1, q2), cross2(q2, q0), cross2(q0, q1));
    const float3 ax = float3(q1.y * p2.w - p1.w * q2.y, q2.y * p0.w - p2.w * q0.y, q0.y * p1.w - p0.w * q1.y);
    const float3 ay = float3(p1.w * q2.x - q1.x * p2.w, p2.w * q0.x - q2.x * p0.w, p0.w * q1.x - q0.x * p1.w);
    const float sum = a.x + a.y + a.z;
    const float sumX = ax.x + ax.y + ax.z;
    const float sumY = ay.x + ay.y + ay.z;
    const float2 dx = (ax.xy * sum - a.xy * sumX) / (sum * sum) * pixelStep.x;
    const float2 dy = (ay.xy * sum - a.xy * sumY) / (sum * sum) * pixelStep.y;
    return float4(dx.x, dy.x, dx.y, dy.y);
}

    [Differentiable] float3 interpolate(float2 barycentrics, float3 c0, float3 c1, float3 c2) {
    return barycentrics.x * c0 + barycentrics.y * c1 + (1.0 - barycentrics.x - barycentrics.y) * c2;
}

//! safe_normalize of nvdiffrec: the length is at least 1e-10.
[Differentiable] float3 safeNormalize(float3 value) { return value / sqrt(max(dot(value, value), 1e-20)); }

    [Differentiable] float3 getAreaNormal(float3 p0, float3 p1, float3 p2) {
    return cross(p1 - p0, p2 - p0);
}

//! auto_normals of nvdiffrec: the normalized sum of the area weighted face normals, or +z for a vanishing sum.
[Differentiable] float3 finishNormal(float3 sum) {
    if (dot(sum, sum) > 1e-20)
        return safeNormalize(sum);
    return float3(0.0, 0.0, 1.0);
}

    //! compute_tangents of nvdiffrec: the uv tangent of a face, with the uv determinant kept away from zero.
    [Differentiable] float3 getFaceTangent(float3 p0, float3 p1, float3 p2, no_diff float2 uv0, no_diff float2 uv1, no_diff float2 uv2) {
    const float2 e1 = uv1 - uv0;
    const float2 e2 = uv2 - uv0;
    const float denominator = e1.x * e2.y - e1.y * e2.x;
    return ((p1 - p0) * e2.y - (p2 - p0) * e1.y) / (denominator > 0.0 ? max(denominator, 1e-6) : min(denominator, -1e-6));
}

//! The tangent of a vertex: the normalized tangent sum, made perpendicular to the vertex normal.
[Differentiable] float3 finishTangent(float3 sum, float3 normal) {
    const float3 tangent = safeNormalize(sum);
    return safeNormalize(tangent - dot(tangent, normal) * normal);
}

    [Differentiable] float srgbFromLinear(float value) {
    return value <= 0.0031308 ? value * 12.92 : pow(max(value, 0.0031308), 1.0 / 2.4) * 1.055 - 0.055;
}

[Differentiable] float3 srgbFromLinear(float3 value) { return float3(srgbFromLinear(value.x), srgbFromLinear(value.y), srgbFromLinear(value.z)); }

float linearFromSrgb(float value) {
    return value <= 0.04045 ? value / 12.92 : pow((max(value, 0.04045) + 0.055) / 1.055, 2.4);
}

float3 blendTaps(float2 fraction, float3 v00, float3 v10, float3 v01, float3 v11) {
    const float4 weights = getTapWeights(fraction);
    return weights.x * v00 + weights.y * v10 + weights.z * v01 + weights.w * v11;
}

void getBilinearSlopes(float2 fraction, float3 v00, float3 v10, float3 v01, float3 v11, out float3 alongX, out float3 alongY) {
    alongX = (1.0 - fraction.y) * (v10 - v00) + fraction.y * (v11 - v01);
    alongY = (1.0 - fraction.x) * (v01 - v00) + fraction.x * (v11 - v10);
}

float3 loadSpecular(Light light, uint index) {
    return light.specular[index].xyz;
}

float3 loadDiffuse(Light light, uint index) {
    return float3(light.diffuse[index * 3], light.diffuse[index * 3 + 1], light.diffuse[index * 3 + 2]);
}

//! The direction gradient of a bilinear cube lookup, through the face coordinates of the face that the lookup reads.
float3 getCubeDirectionGradient(float3 direction, CubeTaps taps, uint size, float3 v00, float3 v10, float3 v01, float3 v11, float3 gradient) {
    float3 alongX;
    float3 alongY;
    getBilinearSlopes(taps.fraction, v00, v10, v01, v11, alongX, alongY);
    var pair = diffPair(direction);
    bwd_diff(getFaceCoordinate)(pair, taps.face, size, float2(dot(gradient, alongX), dot(gradient, alongY)));
    return pair.d;
}

[Differentiable][BackwardDerivative(sampleSpecularLevelBackward)] float3 sampleSpecularLevel(no_diff Light light, no_diff uint level, float3 direction) {
    const uint size = getLevelSize(light, level);
    const uint offset = getLevelOffset(light, level);
    const CubeTaps taps = getCubeTaps(direction, size);
    return no_diff blendTaps(taps.fraction, loadSpecular(light, offset + taps.texels.x), loadSpecular(light, offset + taps.texels.y),
                             loadSpecular(light, offset + taps.texels.z), loadSpecular(light, offset + taps.texels.w));
}

void sampleSpecularLevelBackward(Light light, uint level, inout DifferentialPair<float3> direction, float3 gradient) {
    const uint size = getLevelSize(light, level);
    const uint offset = getLevelOffset(light, level);
    const CubeTaps taps = getCubeTaps(direction.p, size);
    const float4 weights = getTapWeights(taps.fraction);
    [ForceUnroll] for (uint index = 0; index < 4; ++index) addVector(light.specularGradient, offset + taps.texels[index], weights[index] * gradient);
    direction = diffPair(direction.p, getCubeDirectionGradient(direction.p, taps, size, loadSpecular(light, offset + taps.texels.x),
                                                               loadSpecular(light, offset + taps.texels.y), loadSpecular(light, offset + taps.texels.z),
                                                               loadSpecular(light, offset + taps.texels.w), gradient));
}

[Differentiable][BackwardDerivative(sampleDiffuseBackward)] float3 sampleDiffuse(no_diff Light light, float3 direction) {
    const uint size = getLevelSize(light, EnvironmentLight::levelCount - 1);
    const CubeTaps taps = getCubeTaps(direction, size);
    return no_diff blendTaps(taps.fraction, loadDiffuse(light, taps.texels.x), loadDiffuse(light, taps.texels.y), loadDiffuse(light, taps.texels.z),
                             loadDiffuse(light, taps.texels.w));
}

void sampleDiffuseBackward(Light light, inout DifferentialPair<float3> direction, float3 gradient) {
    const uint size = getLevelSize(light, EnvironmentLight::levelCount - 1);
    const CubeTaps taps = getCubeTaps(direction.p, size);
    const float4 weights = getTapWeights(taps.fraction);
    [ForceUnroll] for (uint index = 0; index < 4; ++index) addVector(light.diffuseGradient, taps.texels[index], weights[index] * gradient);
    direction = diffPair(direction.p, getCubeDirectionGradient(direction.p, taps, size, loadDiffuse(light, taps.texels.x), loadDiffuse(light, taps.texels.y),
                                                               loadDiffuse(light, taps.texels.z), loadDiffuse(light, taps.texels.w), gradient));
}

//! The mip level of a roughness, as get_mip of nvdiffrec: linear up to the maximum roughness, then one more level up to 1.
[Differentiable] float getMip(float roughness) {
    const float low = EnvironmentLight::minimumRoughness;
    const float high = EnvironmentLight::maximumRoughness;
    const float levels = float(EnvironmentLight::levelCount - 2);
    if (roughness < high)
        return (clamp(roughness, low, high) - low) / (high - low) * levels;
    return (clamp(roughness, high, 1.0) - high) / (1.0 - high) + levels;
}

    [Differentiable] float3 sampleSpecular(no_diff Light light, float3 direction, float mip) {
    const float level = clamp(mip, 0.0, float(EnvironmentLight::levelCount - 1));
    const uint low = min(uint(detach(level)), EnvironmentLight::levelCount - 2);
    const float blend = level - float(low);
    const float3 lower = sampleSpecularLevel(light, low, direction);
    return lower + (sampleSpecularLevel(light, low + 1, direction) - lower) * blend;
}

float2 loadSplitSum(Ptr<float2> table, int2 texel) {
    const int2 clamped = clamp(texel, int2(0), int2(int(splitSumSize) - 1));
    return table[uint(clamped.y) * splitSumSize + uint(clamped.x)];
}

//! A bilinear lookup with clamped taps, as dr.texture with boundary_mode clamp.
[Differentiable] float2 sampleSplitSum(no_diff Ptr<float2> table, float2 uv) {
    const float2 position = uv * float(splitSumSize) - 0.5;
    const int2 base = int2(floor(detach(position)));
    const float2 fraction = position - float2(base);
    const float2 v00 = loadSplitSum(table, base);
    const float2 v10 = loadSplitSum(table, base + int2(1, 0));
    const float2 v01 = loadSplitSum(table, base + int2(0, 1));
    const float2 v11 = loadSplitSum(table, base + int2(1, 1));
    return lerp(lerp(v00, v10, fraction.x), lerp(v01, v11, fraction.x), fraction.y);
}

//! The corners of the shaded triangle: everything the image depends on that the geometry moves.
struct Corners : IDifferentiable {
    float4 clip0;
    float4 clip1;
    float4 clip2;
    float3 position0;
    float3 position1;
    float3 position2;
    float3 normal0;
    float3 normal1;
    float3 normal2;
    float3 tangent0;
    float3 tangent1;
    float3 tangent2;
}

struct VertexMaterials : IDifferentiable {
    float3 kd0;
    float3 kd1;
    float3 kd2;
    float3 ks0;
    float3 ks1;
    float3 ks2;
}

//! One layer at one pixel: the linear colour with the kd alpha, and the kd gradient and the occlusion that the regularizers composite.
struct LayerSample : IDifferentiable {
    float4 color;
    float2 regularizers;
}

struct PixelContext {
    float2 center;
    float2 step;
    float2 jitter;
    float2 uv0;
    float2 uv1;
    float2 uv2;
}

    //! prepare_shading_normal of nvdiffrec: the normal map in the smooth tangent frame (OpenGL), two sided, bent towards the face normal at grazing views.
    [Differentiable] float3 getShadingNormal(float3 view, float3 perturbed, float3 smoothNormal, float3 smoothTangent, float3 geometric) {
    const float3 normal = safeNormalize(smoothNormal);
    const float3 tangent = safeNormalize(smoothTangent);
    const float3 bitangent = safeNormalize(cross(tangent, normal));
    float3 shading = safeNormalize(tangent * perturbed.x - bitangent * perturbed.y + normal * max(perturbed.z, 0.0));
    float3 facing = geometric;
    if (!(dot(geometric, view) > 0.0)) {
        shading = -shading;
        facing = -geometric;
    }
    const float bend = clamp(dot(view, shading) / normalThreshold, 0.0, 1.0);
    return lerp(facing, shading, bend);
}

//! EnvironmentLight.shade of nvdiffrec: the diffuse irradiance and the split-sum specular term, darkened by the occlusion in ks.x; linear.
[Differentiable] float3 shadeSurface(float3 kd, float3 ks, float3 perturbed, float2 barycentrics, Corners corners, no_diff Arguments arguments) {
    const float3 position = interpolate(barycentrics, corners.position0, corners.position1, corners.position2);
    const float3 geometric = safeNormalize(getAreaNormal(corners.position0, corners.position1, corners.position2));
    const float3 view = safeNormalize(arguments.cameraPosition.xyz - position);
    const float3 normal = getShadingNormal(view, perturbed, interpolate(barycentrics, corners.normal0, corners.normal1, corners.normal2),
                                           interpolate(barycentrics, corners.tangent0, corners.tangent1, corners.tangent2), geometric);
    const float roughness = ks.y;
    const float metallic = ks.z;
    const float3 specularColour = (1.0 - metallic) * 0.04 + kd * metallic;
    const float3 diffuseColour = kd * (1.0 - metallic);
    float3 colour = sampleDiffuse(arguments.light, normal) * diffuseColour;
    const float cosine = max(dot(view, normal), 1e-4);
    const float2 splitSum = sampleSplitSum(arguments.splitSum, float2(cosine, roughness));
    const float3 reflected = safeNormalize(2.0 * dot(view, normal) * normal - view);
    colour += sampleSpecular(arguments.light, reflected, getMip(roughness)) * (specularColour * splitSum.x + splitSum.y);
    return colour * (1.0 - ks.x);
}

    [Differentiable] float2 interpolateUv(float2 barycentrics, no_diff PixelContext context) {
    return barycentrics.x * context.uv0 + barycentrics.y * context.uv1 + (1.0 - barycentrics.x - barycentrics.y) * context.uv2;
}

//! The interpolated uv derivatives (ds/dX, ds/dY, dt/dX, dt/dY) of dr.interpolate with diff_attrs.
[Differentiable] float4 interpolateUvDerivatives(float4 db, no_diff PixelContext context) {
    const float2 a = context.uv0 - context.uv2;
    const float2 b = context.uv1 - context.uv2;
    return float4(a.x * db.x + b.x * db.z, a.x * db.y + b.x * db.w, a.y * db.x + b.y * db.z, a.y * db.y + b.y * db.w);
}

    //! shade of nvdiffrec with the kd, ks and normal textures, all sampled linear-mipmap-linear.
    [Differentiable] LayerSample shadeTextured(Corners corners, no_diff PixelContext context, no_diff Arguments arguments) {
    const float2 barycentrics = getBarycentrics(corners.clip0, corners.clip1, corners.clip2, context.center);
    const float4 db = getBarycentricDerivatives(corners.clip0, corners.clip1, corners.clip2, context.center, context.step);
    const float2 uv = interpolateUv(barycentrics, context);
    const float4 uvDerivatives = interpolateUvDerivatives(db, context);
    const float4 kd = sampleMipmapped(arguments, MeshRasterizing::kdOffset, arguments.translucent != 0 ? 4 : 3, uv, uvDerivatives);
    const float3 ks = sampleMipmapped(arguments, MeshRasterizing::ksOffset, 3, uv, uvDerivatives).xyz;
    const float3 perturbed = sampleMipmapped(arguments, MeshRasterizing::normalOffset, 3, uv, uvDerivatives).xyz;
    float kdGradient = 0.0;
    if (arguments.weights.smooth > 0.0) {
        const float3 jittered = sampleMipmapped(arguments, MeshRasterizing::kdOffset, 3, uv + context.jitter, uvDerivatives).xyz;
        const float3 difference = abs(jittered - kd.xyz);
        kdGradient = (difference.x + difference.y + difference.z) / 3.0;
    }
    LayerSample result;
    result.color = float4(shadeSurface(kd.xyz, ks, perturbed, barycentrics, corners, arguments), arguments.translucent != 0 ? kd.w : 1.0);
    result.regularizers = float2(kdGradient, ks.x);
    return result;
}

//! The first pass: kd and ks interpolated from the vertices, without a normal map, opaque.
[Differentiable] LayerSample shadeVertexColored(Corners corners, VertexMaterials materials, no_diff PixelContext context, no_diff Arguments arguments) {
    const float2 barycentrics = getBarycentrics(corners.clip0, corners.clip1, corners.clip2, context.center);
    const float3 kd = interpolate(barycentrics, materials.kd0, materials.kd1, materials.kd2);
    const float3 ks = interpolate(barycentrics, materials.ks0, materials.ks1, materials.ks2);
    LayerSample result;
    result.color = float4(shadeSurface(kd, ks, float3(0.0, 0.0, 1.0), barycentrics, corners, arguments), 1.0);
    result.regularizers = float2(0.0, ks.x);
    return result;
}

Corners loadCorners(Arguments arguments, uint3 vertices) {
    Corners corners;
    corners.clip0 = arguments.clip[vertices.x];
    corners.clip1 = arguments.clip[vertices.y];
    corners.clip2 = arguments.clip[vertices.z];
    corners.position0 = loadVector(arguments.positions, vertices.x);
    corners.position1 = loadVector(arguments.positions, vertices.y);
    corners.position2 = loadVector(arguments.positions, vertices.z);
    corners.normal0 = loadVector(arguments.normals, vertices.x);
    corners.normal1 = loadVector(arguments.normals, vertices.y);
    corners.normal2 = loadVector(arguments.normals, vertices.z);
    const bool textured = arguments.textureWidth > 0;
    corners.tangent0 = textured ? loadVector(arguments.tangents, vertices.x) : float3(0.0);
    corners.tangent1 = textured ? loadVector(arguments.tangents, vertices.y) : float3(0.0);
    corners.tangent2 = textured ? loadVector(arguments.tangents, vertices.z) : float3(0.0);
    return corners;
}

float3 loadMaterial(Ptr<float> values, uint vertex, uint offset) {
    const uint base = vertex * vertexChannels + offset;
    return float3(values[base], values[base + 1], values[base + 2]);
}

void addMaterial(AtomicPtr<float> values, uint vertex, uint offset, float3 value) {
    const uint base = vertex * vertexChannels + offset;
    atomicAdd(values + base, value.x);
    atomicAdd(values + base + 1, value.y);
    atomicAdd(values + base + 2, value.z);
}

VertexMaterials loadVertexMaterials(Arguments arguments, uint3 vertices) {
    VertexMaterials materials;
    materials.kd0 = loadMaterial(arguments.vertexMaterials, vertices.x, 0);
    materials.kd1 = loadMaterial(arguments.vertexMaterials, vertices.y, 0);
    materials.kd2 = loadMaterial(arguments.vertexMaterials, vertices.z, 0);
    materials.ks0 = loadMaterial(arguments.vertexMaterials, vertices.x, 3);
    materials.ks1 = loadMaterial(arguments.vertexMaterials, vertices.y, 3);
    materials.ks2 = loadMaterial(arguments.vertexMaterials, vertices.z, 3);
    return materials;
}

uint hashValue(uint value) {
    const uint state = value * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float2 getGaussianPair(uint index, uint seed) {
    const uint first = hashValue(index ^ hashValue(seed + 0x9e3779b9u));
    const uint second = hashValue(first);
    const float u = max(float(first >> 8) / 16777216.0, 1e-7);
    const float v = float(second >> 8) / 16777216.0;
    return sqrt(-2.0 * log(u)) * float2(cos(2.0 * pi * v), sin(2.0 * pi * v));
}

PixelContext makeContext(Arguments arguments, uint2 pixel, uint layerPixel, uint triangle) {
    PixelContext context;
    context.center = getPixelCenter(arguments, pixel);
    context.step = 2.0 / float2(getSize(arguments));
    context.jitter = getGaussianPair(layerPixel, arguments.seed) * smoothJitter;
    const bool textured = arguments.textureWidth > 0;
    context.uv0 = textured ? loadUv(arguments, triangle * 3) : float2(0.0);
    context.uv1 = textured ? loadUv(arguments, triangle * 3 + 1) : float2(0.0);
    context.uv2 = textured ? loadUv(arguments, triangle * 3 + 2) : float2(0.0);
    return context;
}
