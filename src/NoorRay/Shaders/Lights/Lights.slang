import NoorRHI;
import SceneRecords;
import Common.Math;
import Common.Sampling;
import Common.Frame;
import Lights.Environment;
import Lights.SgLighting;
import Scene.Motion;

//! The shutter time of the path that samples or hits the lights; a kernel sets it before it reads lights.
static float lightTime = 0.5;

//! A light record at lightTime.
LightRecord sceneLight(SceneRecord scene, uint index) { return loadLight(scene, index, lightTime); }

//! radiance is linear sRGB for the caller to weight and divide by pdf; pdf is per solid angle with the selection, a delta light's is the selection.
struct LightSample {
    float3 direction;
    float distance;
    float3 radiance;
    float pdf;
    //! The chance that sampleLights picked the light, which pdf takes in already.
    float selection;
    uint light;
    bool delta;
};

LightSample emptyLightSample() {
    LightSample sample;
    sample.direction = float3(0.0, 0.0, 1.0);
    sample.distance = 0.0;
    sample.radiance = float3(0.0, 0.0, 0.0);
    sample.pdf = 0.0;
    sample.selection = 1.0;
    sample.light = invalidIndex;
    sample.delta = false;
    return sample;
}

static const uint environmentLight = lightNodeEnvironment;

uint sceneFlags(SceneRecord scene) { return asuint(scene.environmentParams.z); }

float spotMask(LightRecord light, float3 toReceiver) {
    const float cosAngle = dot(light.direction.xyz, toReceiver);
    return smoothstep(light.direction.w, light.direction.w + light.tangent.w, cosAngle);
}

float3 lightTexel(Ptr<uint> texels, uint resolution, int2 texel) {
    const int2 clamped = clamp(texel, int2(0, 0), int2(int(resolution) - 1, int(resolution) - 1));
    const uint index = uint(clamped.y) * resolution + uint(clamped.x);
    return unpackRgb9e5(texels[index]);
}

//! The light shader at uv: the bilinear texel of the light texture of meta.yzw, or one for a light without a texture.
float3 lightTexture(LightRecord light, float2 uv) {
    const uint resolution = light.meta.w;
    if (resolution == 0)
        return float3(1.0, 1.0, 1.0);
    Ptr<uint> texels;
    texels.low = light.meta.y;
    texels.high = light.meta.z;
    const float2 position = saturate(uv) * float(resolution) - 0.5;
    const int2 base = int2(floor(position));
    const float2 f = position - float2(base);
    const float3 top = lerp(lightTexel(texels, resolution, base), lightTexel(texels, resolution, base + int2(1, 0)), f.x);
    const float3 bottom = lerp(lightTexel(texels, resolution, base + int2(0, 1)), lightTexel(texels, resolution, base + int2(1, 1)), f.x);
    return lerp(top, bottom, f.y);
}

//! The spot UV of Cycles about the light axes: 0.5 + local.xy * 0.5 / (tan(half angle) * local.z), with leaving the unit direction from the light.
float2 spotUv(LightRecord light, float3 leaving) {
    const float z = max(dot(leaving, light.direction.xyz), 1e-6);
    return 0.5 + float2(dot(leaving, light.tangent.xyz), dot(leaving, light.bitangent.xyz)) * (light.bitangent.w / z);
}

//! Cycles' map_to_sphere of a unit vector in the local axes of the light, whose +Z is the opposite of direction.
float2 sphereUv(LightRecord light, float3 normal) {
    const float3 local = float3(dot(normal, normalize(light.tangent.xyz)), dot(normal, normalize(light.bitangent.xyz)), -dot(normal, light.direction.xyz));
    return float2(0.5 - atan2(local.x, local.y) * (0.5 / pi), 1.0 - acos(clamp(local.z, -1.0, 1.0)) / pi);
}

//! The light shader of a sphere, rect or disk at a point with normal and uv, seen along leaving; a texture over the leaving direction skips the point.
float3 surfaceTexture(LightRecord light, float2 uv, float3 leaving) {
    return lightTexture(light, (light.linking.z & lightFlagLeavingTexture) != 0 ? sphereUv(light, leaving) : uv);
}

//! The radiance of a point or spot light of radius r toward the receiver: the intensity over the area of a disk of radius r, as Cycles' eval_fac,
//! with the shader, the gobo and the cone seen from the emitting point.
float3 shapeRadiance(LightRecord light, float3 toReceiver) {
    const float radius = light.position.w;
    const bool spot = light.meta.x == lightTypeSpot;
    const float3 shader = lightTexture(light, spot ? spotUv(light, toReceiver) : sphereUv(light, toReceiver));
    return light.radiance.xyz * shader * ((spot ? spotMask(light, toReceiver) : 1.0) / (pi * radius * radius));
}

bool isSphereShape(LightRecord light) { return (light.linking.z & lightFlagSphere) != 0; }

//! Whether rays other than camera rays hit the light; else next event estimation alone takes it, at full weight.
bool lightTakesMis(SceneRecord scene, uint light) { return light >= scene.counts.y || (scene.lights[light].linking.z & lightFlagNoMis) == 0; }

//! The distance to the sphere of radius r around center along a unit direction from origin outside it, or -1.
float sphereDistance(float3 toCenter, float radius, float3 direction) {
    const float b = dot(toCenter, direction);
    const float discriminant = b * b - (dot(toCenter, toCenter) - radius * radius);
    return discriminant < 0.0 || b <= 0.0 ? -1.0 : b - sqrt(discriminant);
}

//! The attenuation of a rect or disk light of limited spread for the cosine of the leaving direction: direction.w is the tangent of the half spread.
float spreadAttenuation(LightRecord light, float cosine) {
    if (light.direction.w <= 0.0)
        return 1.0;
    return max(1.0 - safeSqrt(1.0 - cosine * cosine) / (max(cosine, 1e-6) * light.direction.w), 0.0);
}

//! The offsets of a rect or disk light with a spread that can light origin, as Cycles' area_light_spread_clamp_light: the square around the spread cone
//! of origin on the light, so that samples land where the light reaches; false when no point reaches origin.
bool spreadBounds(LightRecord light, float3 origin, out float2 low, out float2 high) {
    low = float2(-1.0, -1.0);
    high = float2(1.0, 1.0);
    if (light.direction.w <= 0.0)
        return true;
    const float3 local = origin - light.position.xyz;
    const float height = dot(local, light.direction.xyz);
    if (height <= 0.0)
        return false;
    const float2 extents = float2(length(light.tangent.xyz), length(light.bitangent.xyz));
    const float2 centre = float2(dot(local, light.tangent.xyz), dot(local, light.bitangent.xyz)) / (extents * extents);
    const float2 reach = height * light.direction.w / extents;
    low = max(centre - reach, -1.0);
    high = min(centre + reach, 1.0);
    return all(high > low);
}

bool isSpreadClamped(float2 low, float2 high) { return any(low > -1.0) || any(high < 1.0); }

//! The area that a rect or disk light samples between the offsets low and high: all of the light, or the clamped rectangle.
float spreadArea(LightRecord light, float2 low, float2 high) {
    if (!isSpreadClamped(low, high))
        return light.radiance.w;
    return (high.x - low.x) * length(light.tangent.xyz) * (high.y - low.y) * length(light.bitangent.xyz);
}

//! offset is the point of a rect or disk light in its half extents, from -1 to 1.
float2 areaUv(float2 offset) { return 0.5 + 0.5 * offset; }

//! The solid angle pdf of an area light point seen from origin, from its area pdf.
float areaToSolidAngle(float areaPdf, float distanceSquared, float cosine) { return cosine > 0.0 ? areaPdf * distanceSquared / cosine : 0.0; }

//! The light shader of a light that reads only the Ray Length, linear in the octaves of the distance; one for any other light.
float3 lightDistanceTable(LightRecord light, float distance) {
    if ((light.linking.z & lightFlagDistanceTable) == 0)
        return float3(1.0, 1.0, 1.0);
    Ptr<float4> table;
    table.low = light.meta.y;
    table.high = light.meta.z;
    const float last = float(lightDistanceTableSize - 1);
    const float position = clamp(log2(max(distance, 1e-30) / lightDistanceTableNear) * (last / lightDistanceTableOctaves), 0.0, last);
    const uint low = min(uint(position), lightDistanceTableSize - 2);
    return lerp(table[low].xyz, table[low + 1].xyz, saturate(position - float(low)));
}

//! The Light Falloff of the light shader at distance, as Cycles: d^power, times d^2 / (smooth + d^2) when smooth is set.
float3 lightFalloff(LightRecord light, float distance) {
    const uint power = (light.linking.z & lightFalloffMask) >> lightFalloffShift;
    const float smooth = asfloat(light.linking.w);
    const float squared = distance * distance;
    const float scale = power == 0u ? 1.0 : (power == 1u ? distance : squared);
    return (smooth > 0.0 ? scale * squared / (smooth + squared) : scale) * lightDistanceTable(light, distance);
}

//! The light flag of the face of a triangle light that a receiver sees, from the cosine of cross(tangent, bitangent) with the direction to the light.
uint triangleFace(float facing) { return facing < 0.0 ? lightFlagNoFront : lightFlagNoBack; }

//! Below this solid angle the spherical samplers lose precision, and near a hemisphere area sampling is as good; the bounds of PBRT-v4.
static const float sphericalSampleMin = 3e-4;
static const float sphericalSampleMax = 6.22;

bool sphericalSampled(float solidAngle) { return solidAngle >= sphericalSampleMin && solidAngle <= sphericalSampleMax; }

//! The angle between two unit vectors, exact also near 0 and pi.
float unitAngle(float3 a, float3 b) {
    return dot(a, b) < 0.0 ? pi - 2.0 * asin(min(length(a + b) * 0.5, 1.0)) : 2.0 * asin(min(length(b - a) * 0.5, 1.0));
}

//! A rectangle seen from a point, as Urena et al. 2013: the frame of the rectangle with z away from the point, and its solid angle.
struct SphericalRect {
    float3 x;
    float3 y;
    float3 z;
    float4 bounds;
    float z0;
    float b0;
    float b1;
    float k;
    float solidAngle;
};

SphericalRect sphericalRect(float3 origin, float3 corner, float3 ex, float3 ey) {
    SphericalRect rect;
    const float width = length(ex);
    const float height = length(ey);
    rect.x = ex / width;
    rect.y = ey / height;
    rect.z = cross(rect.x, rect.y);
    rect.solidAngle = 0.0;
    const float3 toCorner = corner - origin;
    rect.z0 = dot(toCorner, rect.z);
    if (rect.z0 > 0.0) {
        rect.z = -rect.z;
        rect.z0 = -rect.z0;
    }
    rect.bounds.xy = float2(dot(toCorner, rect.x), dot(toCorner, rect.y));
    rect.bounds.zw = rect.bounds.xy + float2(width, height);
    if (!(rect.z0 < 0.0) || abs(dot(rect.x, rect.y)) > 1e-3)
        return rect;
    const float3 v00 = float3(rect.bounds.x, rect.bounds.y, rect.z0);
    const float3 v01 = float3(rect.bounds.x, rect.bounds.w, rect.z0);
    const float3 v10 = float3(rect.bounds.z, rect.bounds.y, rect.z0);
    const float3 v11 = float3(rect.bounds.z, rect.bounds.w, rect.z0);
    const float3 n0 = normalize(cross(v00, v10));
    const float3 n1 = normalize(cross(v10, v11));
    const float3 n2 = normalize(cross(v11, v01));
    const float3 n3 = normalize(cross(v01, v00));
    const float g0 = acos(clamp(-dot(n0, n1), -1.0, 1.0));
    const float g1 = acos(clamp(-dot(n1, n2), -1.0, 1.0));
    const float g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0));
    const float g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    rect.b0 = n0.z;
    rect.b1 = n2.z;
    rect.k = twoPi - g2 - g3;
    rect.solidAngle = g0 + g1 - rect.k;
    return rect;
}

//! The point of the rectangle in a uniformly sampled direction from origin.
float3 sampleSphericalRect(SphericalRect rect, float3 origin, float2 u) {
    const float au = u.x * rect.solidAngle + rect.k;
    const float fu = (cos(au) * rect.b0 - rect.b1) / sin(au);
    const float cu = clamp((fu > 0.0 ? 1.0 : -1.0) * rsqrt(fu * fu + rect.b0 * rect.b0), -1.0, 1.0);
    const float xu = clamp(-(cu * rect.z0) / max(sqrt(1.0 - cu * cu), 1e-7), rect.bounds.x, rect.bounds.z);
    const float d2 = xu * xu + rect.z0 * rect.z0;
    const float h0 = rect.bounds.y * rsqrt(d2 + rect.bounds.y * rect.bounds.y);
    const float h1 = rect.bounds.w * rsqrt(d2 + rect.bounds.w * rect.bounds.w);
    const float hv = h0 + u.y * (h1 - h0);
    const float yv = hv * hv < 1.0 - 1e-6 ? hv * sqrt(d2) * rsqrt(1.0 - hv * hv) : rect.bounds.w;
    return origin + xu * rect.x + yv * rect.y + rect.z0 * rect.z;
}

//! The solid angle of the triangle of the unit directions a, b and c, as Van Oosterom and Strackee 1983.
float sphericalTriangleArea(float3 a, float3 b, float3 c) { return 2.0 * atan2(abs(dot(a, cross(b, c))), 1.0 + dot(a, b) + dot(b, c) + dot(c, a)); }

//! A uniform direction in the spherical triangle of the unit directions a, b and c, as Arvo 1995 in the form of PBRT-v4.
float3 sampleSphericalTriangle(float3 a, float3 b, float3 c, float2 u) {
    const float3 nab = normalize(cross(a, b));
    const float3 nbc = normalize(cross(b, c));
    const float3 nca = normalize(cross(c, a));
    const float alpha = unitAngle(nab, -nca);
    const float beta = unitAngle(nbc, -nab);
    const float gamma = unitAngle(nca, -nbc);
    const float areaPi = lerp(pi, alpha + beta + gamma, u.x);
    const float cosAlpha = cos(alpha);
    const float sinAlpha = sin(alpha);
    const float sinPhi = sin(areaPi) * cosAlpha - cos(areaPi) * sinAlpha;
    const float cosPhi = cos(areaPi) * cosAlpha + sin(areaPi) * sinAlpha;
    const float k1 = cosPhi + cosAlpha;
    const float k2 = sinPhi - sinAlpha * dot(a, b);
    const float cosB = clamp((k2 + (k2 * cosPhi - k1 * sinPhi) * cosAlpha) / ((k2 * sinPhi + k1 * cosPhi) * sinAlpha), -1.0, 1.0);
    const float3 cPrime = cosB * a + safeSqrt(1.0 - cosB * cosB) * normalize(c - dot(c, a) * a);
    const float cosTheta = 1.0 - u.y * (1.0 - dot(cPrime, b));
    return cosTheta * b + safeSqrt(1.0 - cosTheta * cosTheta) * normalize(cPrime - dot(cPrime, b) * b);
}

//! The solid angle of a rect or triangle light from origin when sampleLightShape samples it by solid angle, else 0.
float sphericalSolidAngle(LightRecord light, float3 origin) {
    if (light.meta.x == lightTypeRect) {
        if (dot(light.direction.xyz, origin - light.position.xyz) <= 0.0 || light.direction.w > 0.0)
            return 0.0;
        const float solidAngle = sphericalRect(origin, light.position.xyz - light.tangent.xyz - light.bitangent.xyz, 2.0 * light.tangent.xyz,
                                               2.0 * light.bitangent.xyz).solidAngle;
        return sphericalSampled(solidAngle) ? solidAngle : 0.0;
    }
    if (light.meta.x != lightTypeTriangle)
        return 0.0;
    const float3 a = normalize(light.position.xyz - origin);
    const float3 b = normalize(light.position.xyz + light.tangent.xyz - origin);
    const float3 c = normalize(light.position.xyz + light.bitangent.xyz - origin);
    const float solidAngle = sphericalTriangleArea(a, b, c);
    return sphericalSampled(solidAngle) ? solidAngle : 0.0;
}

//! spherical samples rect and triangle lights by solid angle where sphericalSolidAngle allows it, else by area.
LightSample sampleLightShape(LightRecord light, float3 origin, float2 u, bool spherical) {
    LightSample sample = emptyLightSample();
    const uint type = light.meta.x;
    switch (type) {
    case lightTypePoint:
    case lightTypeSpot: {
        const float3 toCenter = light.position.xyz - origin;
        const float centerSquared = dot(toCenter, toCenter);
        if (centerSquared <= 0.0)
            return sample;
        const float3 leaving = -toCenter * rsqrt(centerSquared);
        //! A light of radius r is a disk that faces the receiver, as Cycles' Soft Falloff, or a sphere, and BSDF rays hit it too.
        const float radius = light.position.w;
        const bool area = radius > 0.0;
        if (area && isSphereShape(light)) {
            if (centerSquared <= radius * radius)
                return sample;
            const float cosThetaMax = safeSqrt(1.0 - radius * radius / centerSquared);
            sample.direction = makeFrame(-leaving).toWorld(sampleUniformCone(u, cosThetaMax));
            sample.distance = max(sphereDistance(toCenter, radius, sample.direction), 0.0);
            sample.radiance = shapeRadiance(light, -sample.direction);
            sample.pdf = uniformConePdf(cosThetaMax);
            return sample;
        }
        const float2 disk = sampleConcentricDisk(u) * radius;
        const float3 toLight = toCenter + (area ? makeFrame(leaving).toWorld(float3(disk, 0.0)) : float3(0.0, 0.0, 0.0));
        const float distanceSquared = dot(toLight, toLight);
        sample.distance = sqrt(distanceSquared);
        sample.direction = toLight / sample.distance;
        //! As in Cycles, the gobo and the cone of a spot are seen from the sampled point, which blurs them with the radius.
        const float3 sampled = -sample.direction;
        if (area) {
            const float cosine = dot(leaving, sampled);
            sample.radiance = shapeRadiance(light, sampled);
            sample.pdf = areaToSolidAngle(1.0 / (pi * radius * radius), distanceSquared, cosine);
            return sample;
        }
        const float3 shader = lightTexture(light, type == lightTypeSpot ? spotUv(light, sampled) : sphereUv(light, leaving));
        const float mask = type == lightTypeSpot ? spotMask(light, sampled) : 1.0;
        sample.radiance = light.radiance.xyz * shader * (mask / distanceSquared);
        sample.pdf = 1.0;
        sample.delta = true;
        return sample;
    }
    case lightTypeSphere: {
        const float3 toCenter = light.position.xyz - origin;
        const float distanceSquared = dot(toCenter, toCenter);
        const float radius = light.position.w;
        if (distanceSquared <= radius * radius)
            return sample;
        const float distance = sqrt(distanceSquared);
        const float sinThetaMaxSquared = radius * radius / distanceSquared;
        const float cosThetaMax = safeSqrt(1.0 - sinThetaMaxSquared);
        const Frame frame = makeFrame(toCenter / distance);
        sample.direction = frame.toWorld(sampleUniformCone(u, cosThetaMax));
        const float b = dot(toCenter, sample.direction);
        const float c = distanceSquared - radius * radius;
        sample.distance = b - safeSqrt(b * b - c);
        const float2 uv = sphereUv(light, normalize(sample.direction * sample.distance - toCenter));
        sample.radiance = light.radiance.xyz * surfaceTexture(light, uv, -sample.direction);
        sample.pdf = uniformConePdf(cosThetaMax);
        return sample;
    }
    case lightTypeRect:
    case lightTypeDisk: {
        float2 low;
        float2 high;
        if (!spreadBounds(light, origin, low, high))
            return emptyLightSample();
        const bool clamped = isSpreadClamped(low, high);
        const float solidAngle = spherical ? sphericalSolidAngle(light, origin) : 0.0;
        float2 offset = clamped ? lerp(low, high, u) : type == lightTypeRect ? 2.0 * u - 1.0 : sampleConcentricDisk(u);
        if (clamped && type == lightTypeDisk && dot(offset, offset) > 1.0)
            return emptyLightSample();
        float3 point = light.position.xyz + light.tangent.xyz * offset.x + light.bitangent.xyz * offset.y;
        if (solidAngle > 0.0) {
            point = sampleSphericalRect(sphericalRect(origin, light.position.xyz - light.tangent.xyz - light.bitangent.xyz, 2.0 * light.tangent.xyz,
                                                      2.0 * light.bitangent.xyz), origin, u);
            const float3 local = point - light.position.xyz;
            offset = clamp(float2(dot(local, light.tangent.xyz) / dot(light.tangent.xyz, light.tangent.xyz),
                                  dot(local, light.bitangent.xyz) / dot(light.bitangent.xyz, light.bitangent.xyz)), -1.0, 1.0);
        }
        const float3 toLight = point - origin;
        const float distanceSquared = dot(toLight, toLight);
        sample.distance = sqrt(distanceSquared);
        sample.direction = toLight / sample.distance;
        const float cosine = dot(light.direction.xyz, -sample.direction);
        if (cosine <= 0.0 || light.radiance.w <= 0.0)
            return emptyLightSample();
        sample.radiance = light.radiance.xyz * surfaceTexture(light, areaUv(offset), -sample.direction) * spreadAttenuation(light, cosine);
        sample.pdf = solidAngle > 0.0 ? 1.0 / solidAngle : areaToSolidAngle(1.0 / spreadArea(light, low, high), distanceSquared, cosine);
        return sample;
    }
    case lightTypeDirectional: {
        const float cosThetaMax = light.direction.w;
        sample.distance = floatMax;
        if (cosThetaMax >= 1.0 - 1e-7) {
            sample.direction = -light.direction.xyz;
            sample.radiance = light.radiance.xyz;
            sample.pdf = 1.0;
            sample.delta = true;
            return sample;
        }
        sample.direction = makeFrame(-light.direction.xyz).toWorld(sampleUniformCone(u, cosThetaMax));
        sample.radiance = light.radiance.xyz / (pi * (1.0 - cosThetaMax * cosThetaMax));
        sample.pdf = uniformConePdf(cosThetaMax);
        return sample;
    }
    default: {
        const float3 normal = normalize(cross(light.tangent.xyz, light.bitangent.xyz));
        const float side = dot(normal, light.position.xyz - origin);
        if (light.radiance.w <= 0.0 || (light.linking.z & triangleFace(side)) != 0)
            return emptyLightSample();
        const float solidAngle = spherical ? sphericalSolidAngle(light, origin) : 0.0;
        if (solidAngle > 0.0) {
            sample.direction = sampleSphericalTriangle(normalize(light.position.xyz - origin), normalize(light.position.xyz + light.tangent.xyz - origin),
                                                       normalize(light.position.xyz + light.bitangent.xyz - origin), u);
            const float facing = dot(normal, sample.direction);
            if (!(side / facing > 0.0))
                return emptyLightSample();
            sample.distance = side / facing;
            sample.radiance = facing < 0.0 ? light.radiance.xyz : float3(light.position.w, light.tangent.w, light.bitangent.w);
            sample.pdf = 1.0 / solidAngle;
            return sample;
        }
        const float3 b = sampleTriangleBarycentrics(u);
        const float3 point = light.position.xyz + light.tangent.xyz * b.y + light.bitangent.xyz * b.z;
        const float3 toLight = point - origin;
        const float distanceSquared = dot(toLight, toLight);
        sample.distance = sqrt(distanceSquared);
        sample.direction = toLight / sample.distance;
        const float facing = dot(normal, sample.direction);
        sample.radiance = facing < 0.0 ? light.radiance.xyz : float3(light.position.w, light.tangent.w, light.bitangent.w);
        sample.pdf = areaToSolidAngle(1.0 / light.radiance.w, distanceSquared, abs(facing));
        return sample;
    }
    }
}

LightSample sampleLightRecord(LightRecord light, float3 origin, float2 u, bool spherical = false) {
    LightSample sample = sampleLightShape(light, origin, u, spherical);
    if (light.meta.x != lightTypeDirectional && light.meta.x != lightTypeTriangle
        && ((light.linking.z & (lightFalloffMask | lightFlagDistanceTable)) != 0 || light.linking.w != 0u))
        sample.radiance *= lightFalloff(light, sample.distance);
    return sample;
}

//! Whether NEE at a vertex of bounce samples the light, as Cycles' per-light Max Bounces; as in Cycles, BSDF rays that hit a light ignore the limit,
//! so a vertex within it gets both MIS strategies. The environment and the emitters have no limit.
bool lightReachesBounce(SceneRecord scene, uint light, uint bounce) {
    if (light == environmentLight || light == invalidIndex)
        return true;
    return bounce <= ((scene.lights[light].linking.z >> lightBouncesShift) & lightBouncesUnlimited);
}

//! The lightHidden bits of the rays that do not see the light or the environment.
uint hiddenRays(SceneRecord scene, uint light) {
    if (light == invalidIndex)
        return 0u;
    return (light == environmentLight ? sceneFlags(scene) >> sceneHiddenShift : scene.lights[light].linking.z >> lightHiddenShift) & lightHiddenMask;
}

//! The share of the light of a BSDF value that a light with these hidden rays gives.
float visibleShare(uint hidden, float diffuseFraction, bool transmitted) {
    const float diffuse = (hidden & lightHiddenDiffuse) != 0 ? 0.0 : diffuseFraction;
    const float other = (hidden & (transmitted ? lightHiddenTransmission : lightHiddenGlossy)) != 0 ? 0.0 : 1.0 - diffuseFraction;
    return diffuse + other;
}

//! Whether objects occlude the light, as Cycles' Cast Shadow; a shadow ray of a light without shadows traces no distance.
bool castsShadow(SceneRecord scene, uint light) {
    return light == environmentLight || light == invalidIndex || (scene.lights[light].linking.z & lightFlagNoShadow) == 0;
}

//! The length of the shadow ray toward a light sample, which stops just before the light.
float shadowDistance(float distance) { return distance >= floatMax ? floatMax : distance * (1.0 - 1e-4); }

//! Whether the light reaches a point of the light set, as Cycles' light linking; the environment reaches every point.
bool reachesSet(SceneRecord scene, uint light, uint set) {
    if (light == environmentLight || light == invalidIndex)
        return true;
    const uint2 mask = scene.lights[light].linking.xy;
    return ((set < 32u ? mask.x >> set : mask.y >> (set - 32u)) & 1u) != 0;
}

//! The SG lighting of the cluster of a node at a receiver, as Tokuyoshi et al. 2024, Eq. 6; zero only behind the plane of a planar node.
float nodeImportance(LightTreeNode node, float3 position, ReceiverLobes lobes) {
    if ((node.meta.y & lightNodePlanar) != 0 && dot(node.axis.xyz, position) <= node.power.z)
        return 0.0;
    const float3 toLight = node.mean.xyz - position;
    const float distanceSquared = dot(toLight, toLight);
    const float3 direction = distanceSquared > 0.0 ? toLight * rsqrt(distanceSquared) : lobes.frame.normal;
    //! Supplement Eq. 6: a cluster whose centre is below the surface takes the variance of its bounding sphere, so that outliers above it count.
    const float below = lobes.medium ? 0.0 : max(-dot(lobes.normal, direction), 0.0);
    const float variance = max(lerp(node.mean.w, 0.5 * node.power.y * node.power.y, below), max(distanceSquared / lightSharpnessMax, sgFloatMin));
    const SgLobe lobe = sgProduct(-node.axis.xyz, node.axis.w, direction, distanceSquared / variance);
    return node.power.x / variance * exp(lobe.logAmplitude) * receiverResponse(lobes, lobe.axis, lobe.sharpness);
}

//! The SG lighting of the disk of a distant light of irradiance power.x at a receiver.
float distantImportance(LightTreeNode node, ReceiverLobes lobes) {
    return node.power.x * receiverResponse(lobes, node.axis.xyz, node.axis.w) / sgIntegral(node.axis.w);
}

//! True when the lights are picked by their power alone, as Cycles without its light tree, or for a receiver that asks for it.
bool picksByPower(SceneRecord scene, ReceiverLobes lobes) { return (sceneFlags(scene) & sceneFlagByPower) != 0 || lobes.byPower; }

//! Without the light tree, a cluster weighs its flux spread over a sphere of the scene radius, so that it compares to the irradiance of distant lights.
float clusterImportance(SceneRecord scene, LightTreeNode node, float3 position, ReceiverLobes lobes) {
    if (!picksByPower(scene, lobes))
        return nodeImportance(node, position, lobes);
    const float radius = max(scene.environmentParams.w, 1e-3);
    return node.power.x * sgIntegral(node.axis.w) / (2.0 * radius * radius);
}

//! The point of the segment of a segment receiver at position nearest to a point.
float3 nearestSegmentPoint(float3 position, ReceiverLobes lobes, float3 target) {
    return position + lobes.segmentDirection * clamp(dot(target - position, lobes.segmentDirection), lobes.segmentRange.x, lobes.segmentRange.y);
}

//! The importance of a cluster for the receiver at position. For a segment, as Cycles' light tree in a volume segment, it is the most that the point
//! nearest the centre of the cluster or an end of the segment receives, so that a light which the ray passes near takes its share.
float receivedImportance(SceneRecord scene, LightTreeNode node, float3 position, ReceiverLobes lobes) {
    if (!lobes.segment)
        return clusterImportance(scene, node, position, lobes);
    const float3 start = position + lobes.segmentDirection * lobes.segmentRange.x;
    const float3 end = position + lobes.segmentDirection * lobes.segmentRange.y;
    const float ends = max(clusterImportance(scene, node, start, lobes), clusterImportance(scene, node, end, lobes));
    return max(clusterImportance(scene, node, nearestSegmentPoint(position, lobes, node.mean.xyz), lobes), ends);
}

//! The first choices of a light set: the environment, then the nodes of the cut of its tree, then its distant lights.
static const uint lightChoiceEnvironment = 0u;
static const uint lightChoiceCut = 1u;
static const uint lightChoiceDistant = lightChoiceCut + lightTreeCutSize;

//! The importance of the distant light at index of a light set as a first choice.
float distantChoice(SceneRecord scene, uint firstDistant, uint index, ReceiverLobes lobes) {
    const LightTreeNode node = scene.lightNodes[firstDistant + index];
    return picksByPower(scene, lobes) ? node.power.x : distantImportance(node, lobes);
}

//! The first choice of a light set: the environment, its distant lights or a node of the cut; it keeps no array, because a GPU puts an indexed array in slow memory.
struct LightTreeTop {
    uint set;
    uint root;
    uint firstDistant;
    uint distantCount;
    //! The cut of the tree at lightTreeCutDepth.
    uint treeCutCount;
    float environment;
};

LightTreeTop lightTreeTop(SceneRecord scene, uint set, ReceiverLobes lobes) {
    const LightTreeSet tree = scene.lightSets[set];
    LightTreeTop top;
    top.set = set;
    top.root = tree.root;
    top.firstDistant = tree.firstDistant;
    top.distantCount = tree.distantCount;
    top.treeCutCount = tree.cutCount;
    const float response = picksByPower(scene, lobes) ? 1.0 : uniformResponse(lobes);
    top.environment = environmentSelectionWeight(scene) * response;
    return top;
}

//! The number of cut slots that can hold a node.
uint cutSlots(LightTreeTop top) { return min(top.treeCutCount, lightTreeCutSize); }

//! The cut of LightTreeSet starts after its first four words.
static const uint lightTreeSetCutWord = 4u;

uint cutNode(SceneRecord scene, LightTreeTop top, uint index) {
    if (index >= top.treeCutCount)
        return invalidIndex;
    Ptr<uint> words;
    words.low = scene.lightSets.low;
    words.high = scene.lightSets.high;
    return words[top.set * (sizeof(LightTreeSet) / 4) + lightTreeSetCutWord + index];
}

float cutChoice(SceneRecord scene, uint node, float3 position, ReceiverLobes lobes) {
    return receivedImportance(scene, scene.lightNodes[node], position, lobes);
}

//! The sum of the importances of all first choices, in the order of the choices.
float firstChoiceTotal(SceneRecord scene, LightTreeTop top, float3 position, ReceiverLobes lobes) {
    float total = top.environment;
    for (uint index = 0; index < cutSlots(top); ++index) {
        const uint node = cutNode(scene, top, index);
        if (node != invalidIndex)
            total += cutChoice(scene, node, position, lobes);
    }
    for (uint index = 0; index < top.distantCount; ++index)
        total += distantChoice(scene, top.firstDistant, index, lobes);
    return total;
}

//! One weighted choice of a single pass: it keeps the candidate with the probability weight over the running total, and remaps u to a new uniform number.
struct ChoiceStream {
    float total;
    float u;
    float weight;
    uint choice;
    uint node;

    [mutating]
    void add(float candidate, uint candidateChoice, uint candidateNode) {
        total += candidate;
        if (!(candidate > 0.0))
            return;
        const float p = candidate / total;
        if (u < p) {
            u = min(u / p, oneMinusEpsilon);
            weight = candidate;
            choice = candidateChoice;
            node = candidateNode;
        } else
            u = min((u - p) / (1.0 - p), oneMinusEpsilon);
    }
};

//! The share of the bounding sphere of a planar node in the view of the receiver under which its children differ no more than their powers do.
static const float powerDescentSpread = 0.01;

//! True when the children of a node are below one plane and far for the lobes of the receiver, so that their power alone splits the node well.
bool descendsByPower(SceneRecord scene, LightTreeNode node, float3 position, ReceiverLobes lobes) {
    const float3 toLight = node.mean.xyz - (lobes.segment ? nearestSegmentPoint(position, lobes, node.mean.xyz) : position);
    const float spread = node.power.y * node.power.y * max(1.0, lobes.glossy * length(lobes.reflection));
    return spread < powerDescentSpread * dot(toLight, toLight);
}

//! The way down from a node of the cut to a leaf, with the uniform number v and the probability of the first choice; selection gets the probability of the leaf.
uint descendLightTree(SceneRecord scene, uint index, float v, float probability, float3 position, ReceiverLobes lobes, out float selection) {
    selection = 0.0;
    bool byPower = picksByPower(scene, lobes);
    for (uint depth = 0; depth < lightTreeMaxDepth; ++depth) {
        const LightTreeNode node = scene.lightNodes[index];
        if ((node.meta.y & lightNodeLeaf) != 0) {
            selection = probability;
            return node.meta.x;
        }
        float p = asfloat(node.meta.w);
        byPower = byPower || descendsByPower(scene, node, position, lobes);
        if (!byPower) {
            const float first = receivedImportance(scene, scene.lightNodes[index + 1], position, lobes);
            const float sum = first + receivedImportance(scene, scene.lightNodes[node.meta.x], position, lobes);
            if (!(sum > 0.0))
                return invalidIndex;
            p = first / sum;
        }
        if (v < p) {
            v = min(v / p, oneMinusEpsilon);
            probability *= p;
            index = index + 1;
        } else {
            v = min((v - p) / (1.0 - p), oneMinusEpsilon);
            probability *= 1.0 - p;
            index = node.meta.x;
        }
    }
    return invalidIndex;
}

//! The first choices of selectLight at one receiver: RIS NEE draws many lights there, and an array read costs less than the importance of each cut node again.
struct LightCut {
    ReceiverLobes lobes;
    LightTreeTop top;
    float weights[lightTreeCutSize];
    uint nodes[lightTreeCutSize];
    //! The environment and the cut, then the distant lights unless the caller samples them apart.
    float cutTotal;
    float total;
};

LightCut prepareLightCut(SceneRecord scene, uint set, float3 position, LightReceiver receiver, bool splitDistant = false) {
    LightCut cut;
    cut.lobes = prepareReceiver(receiver);
    cut.top = lightTreeTop(scene, set, cut.lobes);
    cut.cutTotal = cut.top.environment;
    for (uint index = 0; index < lightTreeCutSize; ++index) {
        const uint node = index < cutSlots(cut.top) ? cutNode(scene, cut.top, index) : invalidIndex;
        cut.nodes[index] = node;
        cut.weights[index] = node != invalidIndex ? cutChoice(scene, node, position, cut.lobes) : 0.0;
        cut.cutTotal += cut.weights[index];
    }
    cut.total = cut.cutTotal;
    for (uint index = 0; index < cut.top.distantCount && !splitDistant; ++index)
        cut.total += distantChoice(scene, cut.top.firstDistant, index, cut.lobes);
    return cut;
}

//! Picks a light as selectLight does, with the same probabilities, from the first choices of a prepared cut.
uint selectCutLight(SceneRecord scene, LightCut cut, float3 position, float u, out float selection) {
    selection = 0.0;
    if (!(cut.total > 0.0))
        return invalidIndex;
    float rest = u * cut.total;
    if (rest < cut.top.environment) {
        selection = cut.top.environment / cut.total;
        return environmentLight;
    }
    rest -= cut.top.environment;
    if (rest < cut.cutTotal - cut.top.environment) {
        for (uint index = 0; index < lightTreeCutSize; ++index) {
            const float weight = cut.weights[index];
            if (!(weight > 0.0))
                continue;
            if (rest < weight) {
                return descendLightTree(scene, cut.nodes[index], min(rest / weight, oneMinusEpsilon), weight / cut.total, position, cut.lobes, selection);
            }
            rest -= weight;
        }
        return invalidIndex;
    }
    rest -= cut.cutTotal - cut.top.environment;
    for (uint index = 0; index < cut.top.distantCount; ++index) {
        const float weight = distantChoice(scene, cut.top.firstDistant, index, cut.lobes);
        if (weight > 0.0 && rest < weight) {
            selection = weight / cut.total;
            return scene.lightNodes[cut.top.firstDistant + index].meta.x;
        }
        rest -= weight;
    }
    return invalidIndex;
}

//! Picks one of the distant lights of a set by its first choice weight, for a caller that samples them apart from the light tree.
uint selectDistantLight(SceneRecord scene, uint set, LightReceiver receiver, float u, out float selection) {
    selection = 0.0;
    const ReceiverLobes lobes = prepareReceiver(receiver);
    const LightTreeTop top = lightTreeTop(scene, set, lobes);
    float total = 0.0;
    for (uint index = 0; index < top.distantCount; ++index)
        total += distantChoice(scene, top.firstDistant, index, lobes);
    if (!(total > 0.0))
        return invalidIndex;
    float rest = u * total;
    for (uint index = 0; index < top.distantCount; ++index) {
        const float weight = distantChoice(scene, top.firstDistant, index, lobes);
        if (weight > 0.0 && rest < weight) {
            selection = weight / total;
            return scene.lightNodes[top.firstDistant + index].meta.x;
        }
        rest -= weight;
    }
    return invalidIndex;
}

//! Picks a light for a receiver by the light tree of its set, with the probability in selection.
uint selectLight(SceneRecord scene, uint set, float3 position, LightReceiver receiver, float u, out float selection) {
    selection = 0.0;
    const ReceiverLobes lobes = prepareReceiver(receiver);
    const LightTreeTop top = lightTreeTop(scene, set, lobes);
    ChoiceStream stream;
    stream.total = 0.0;
    stream.u = u;
    stream.weight = 0.0;
    stream.choice = invalidIndex;
    stream.node = invalidIndex;
    stream.add(top.environment, lightChoiceEnvironment, environmentLight);
    for (uint index = 0; index < cutSlots(top); ++index) {
        const uint node = cutNode(scene, top, index);
        if (node != invalidIndex)
            stream.add(cutChoice(scene, node, position, lobes), lightChoiceCut + index, node);
    }
    for (uint index = 0; index < top.distantCount; ++index)
        stream.add(distantChoice(scene, top.firstDistant, index, lobes), lightChoiceDistant + index, top.firstDistant + index);
    if (!(stream.total > 0.0) || stream.choice == invalidIndex)
        return invalidIndex;
    float probability = stream.weight / stream.total;
    if (stream.choice == lightChoiceEnvironment) {
        selection = probability;
        return environmentLight;
    }
    if (stream.choice >= lightChoiceDistant) {
        selection = probability;
        return scene.lightNodes[stream.node].meta.x;
    }
    return descendLightTree(scene, stream.node, stream.u, probability, position, lobes, selection);
}

//! The probability with which selectLight picks the light for the receiver: the cut node whose subtree holds the leaf of the light, then the way down.
float lightSelection(SceneRecord scene, uint set, uint light, float3 position, LightReceiver receiver, bool splitDistant = false) {
    const ReceiverLobes lobes = prepareReceiver(receiver);
    const LightTreeTop top = lightTreeTop(scene, set, lobes);
    const bool directional = light != environmentLight && scene.lights[light].meta.x == lightTypeDirectional;
    const uint leaf = light == environmentLight || directional ? invalidIndex : scene.lightTrails[set * scene.counts.y + light].x;
    float total = top.environment;
    float chosen = light == environmentLight ? top.environment : 0.0;
    uint cut = invalidIndex;
    for (uint index = 0; index < cutSlots(top); ++index) {
        const uint node = cutNode(scene, top, index);
        if (node == invalidIndex)
            continue;
        const float weight = cutChoice(scene, node, position, lobes);
        total += weight;
        if (leaf != invalidIndex && node <= leaf && leaf < scene.lightNodes[node].meta.z) {
            chosen = weight;
            cut = node;
        }
    }
    float distantTotal = 0.0;
    for (uint index = 0; index < top.distantCount; ++index) {
        const float weight = distantChoice(scene, top.firstDistant, index, lobes);
        distantTotal += weight;
        if (directional && scene.lightNodes[top.firstDistant + index].meta.x == light)
            chosen = weight;
    }
    //! With splitDistant the distant lights form a choice of their own, as selectDistantLight picks them.
    total = !splitDistant ? total + distantTotal : directional ? distantTotal : total;
    if (!(total > 0.0) || !(chosen > 0.0))
        return 0.0;
    float probability = chosen / total;
    if (light == environmentLight || directional)
        return probability;
    //! A light outside the tree, without power or light set, has no leaf, or a leaf of the set that holds another light.
    if (cut == invalidIndex || scene.lightNodes[leaf].meta.x != light)
        return 0.0;
    uint index = cut;
    for (uint depth = 0; depth < lightTreeMaxDepth && index != leaf; ++depth) {
        const LightTreeNode node = scene.lightNodes[index];
        if (depth == 0 && picksByPower(scene, lobes) || descendsByPower(scene, node, position, lobes)) {
            const float share = node.power.w;
            return share > 0.0 ? probability * scene.lightNodes[leaf].power.w / share : 0.0;
        }
        const float first = receivedImportance(scene, scene.lightNodes[index + 1], position, lobes);
        const float sum = first + receivedImportance(scene, scene.lightNodes[node.meta.x], position, lobes);
        if (!(sum > 0.0))
            return 0.0;
        const bool second = leaf >= node.meta.x;
        probability *= second ? 1.0 - first / sum : first / sum;
        index = second ? node.meta.x : index + 1;
    }
    return index == leaf ? probability : 0.0;
}

LightSample sampleLight(SceneRecord scene, uint light, float3 origin, float3 u) {
    if (light != environmentLight) {
        LightSample sample = sampleLightRecord(sceneLight(scene, light), origin, u.xy, true);
        sample.light = light;
        return sample;
    }
    LightSample sample = emptyLightSample();
    sample.direction = sampleEnvironment(scene, u, sample.pdf);
    sample.distance = floatMax;
    sample.radiance = environmentRadiance(scene, sample.direction);
    sample.light = environmentLight;
    return sample;
}

//! A point of a light that selectLight picked with the probability selection.
LightSample sampleSelectedLight(SceneRecord scene, uint light, float selection, float3 origin, float3 u) {
    LightSample sample = sampleLight(scene, light, origin, u);
    sample.pdf *= selection;
    sample.selection = selection;
    return sample;
}

//! One light sample for a receiver at origin, by the light tree.
LightSample sampleLights(SceneRecord scene, uint set, float3 origin, LightReceiver receiver, float4 u) {
    float selection;
    const uint light = selectLight(scene, set, origin, receiver, u.w, selection);
    if (light == invalidIndex)
        return emptyLightSample();
    return sampleSelectedLight(scene, light, selection, origin, u.xyz);
}

//! The pdf with which sampleLights from origin for the receiver picks a direction that reaches a point of a light at distance with the given emitter cosine;
//! spherical false gives the pdf of the area sampling of sampleLightRecord.
float lightPdf(SceneRecord scene, uint set, uint index, float3 origin, LightReceiver receiver, float3 direction, float distance, float emitterCosine,
               bool spherical = true, bool splitDistant = false) {
    return lightSelection(scene, set, index, origin, receiver, splitDistant) * lightShapePdf(scene, index, origin, direction, distance, emitterCosine, spherical);
}

//! lightPdf once the light tree picked the light: the pdf of the direction within the light.
float lightShapePdf(SceneRecord scene, uint index, float3 origin, float3 direction, float distance, float emitterCosine, bool spherical = true) {
    if (index == environmentLight)
        return environmentPdf(scene, direction);
    const LightRecord light = sceneLight(scene, index);
    switch (light.meta.x) {
    case lightTypeSphere: {
        const float3 toCenter = light.position.xyz - origin;
        const float distanceSquared = dot(toCenter, toCenter);
        const float radius = light.position.w;
        if (distanceSquared <= radius * radius)
            return 0.0;
        return uniformConePdf(safeSqrt(1.0 - radius * radius / distanceSquared));
    }
    case lightTypeDirectional:
        return light.direction.w >= 1.0 - 1e-7 ? 0.0 : uniformConePdf(light.direction.w);
    case lightTypePoint:
    case lightTypeSpot: {
        const float radius = light.position.w;
        if (radius <= 0.0)
            return 0.0;
        if (isSphereShape(light)) {
            const float3 toCenter = light.position.xyz - origin;
            const float distanceSquared = dot(toCenter, toCenter);
            return distanceSquared <= radius * radius ? 0.0 : uniformConePdf(safeSqrt(1.0 - radius * radius / distanceSquared));
        }
        return areaToSolidAngle(1.0 / (pi * radius * radius), distance * distance, abs(emitterCosine));
    }
    default:
        if (light.radiance.w <= 0.0 || (light.linking.z & triangleFace(dot(cross(light.tangent.xyz, light.bitangent.xyz), direction))) != 0)
            return 0.0;
        const float solidAngle = spherical ? sphericalSolidAngle(light, origin) : 0.0;
        if (solidAngle > 0.0)
            return 1.0 / solidAngle;
        float2 low;
        float2 high;
        if (light.meta.x != lightTypeTriangle && !spreadBounds(light, origin, low, high))
            return 0.0;
        const float area = light.meta.x == lightTypeTriangle ? light.radiance.w : spreadArea(light, low, high);
        return areaToSolidAngle(1.0 / area, distance * distance, abs(emitterCosine));
    }
}

struct LightHit {
    float distance;
    uint light;
    float3 radiance;
    float emitterCosine;
    //! Whether the ray passes another light before tMax, so that a search behind the hit can find one.
    bool more;
};

//! Whether a light at t becomes the nearest hit; a light at another distance before tMax sets more.
bool isNearer(inout LightHit hit, float t, float tMax) {
    if (!(t > 0.0) || t >= tMax)
        return false;
    if (t >= hit.distance) {
        hit.more = true;
        return false;
    }
    hit.more = hit.more || hit.light != invalidIndex;
    return true;
}

//! The nearest analytic area light (rect, disk, sphere, point or spot with a radius) along a ray before tMax; triangle lights are not intersected here.
//! Other rays than camera rays skip the lights without Multiple Importance.
LightHit intersectLights(SceneRecord scene, uint set, float3 origin, float3 direction, float tMax, bool camera = false) {
    LightHit hit;
    hit.distance = tMax;
    hit.light = invalidIndex;
    hit.radiance = float3(0.0, 0.0, 0.0);
    hit.emitterCosine = 0.0;
    hit.more = false;
    uint next = 0;
    for (uint node = 0; node < scene.lightSphereCount.x; node = next) {
        //! A ray that misses the sphere of a node skips its subtree, so it loads the records of the few lights along it. Until more is known, the
        //! lights behind the nearest one count too.
        const LightSphereNode entry = scene.lightSpheres[node];
        next = entry.skip;
        const float3 toCentre = entry.sphere.xyz - origin;
        const float along = dot(toCentre, direction);
        const float padded = entry.sphere.w * 1.001 + 1e-4;
        const float reach = hit.more ? hit.distance : tMax;
        if (along + padded < 0.0 || along - padded > reach || dot(toCentre, toCentre) - along * along > padded * padded + 1e-6 * dot(toCentre, toCentre))
            continue;
        next = node + 1;
        const uint index = entry.light;
        if (index == invalidIndex)
            continue;
        const LightRecord light = sceneLight(scene, index);
        const uint type = light.meta.x;
        if (!reachesSet(scene, index, set) || (!camera && (light.linking.z & lightFlagNoMis) != 0))
            continue;
        if ((type == lightTypePoint || type == lightTypeSpot) && light.position.w > 0.0 && isSphereShape(light)) {
            const float t = sphereDistance(light.position.xyz - origin, light.position.w, direction);
            if (isNearer(hit, t, tMax)) {
                hit.distance = t;
                hit.light = index;
                hit.radiance = shapeRadiance(light, -direction);
                hit.emitterCosine = 1.0;
            }
            continue;
        }
        if (type == lightTypeSphere) {
            const float3 toOrigin = origin - light.position.xyz;
            const float b = dot(toOrigin, direction);
            const float c = dot(toOrigin, toOrigin) - light.position.w * light.position.w;
            const float discriminant = b * b - c;
            if (discriminant < 0.0 || c <= 0.0)
                continue;
            const float t = -b - sqrt(discriminant);
            if (isNearer(hit, t, tMax)) {
                hit.distance = t;
                hit.light = index;
                hit.radiance = light.radiance.xyz * surfaceTexture(light, sphereUv(light, normalize(toOrigin + direction * t)), -direction);
                hit.emitterCosine = 1.0;
            }
            continue;
        }
        if (type == lightTypeSpot || type == lightTypePoint) {
            const float3 toOrigin = origin - light.position.xyz;
            const float originDistance = length(toOrigin);
            if (light.position.w <= 0.0 || originDistance <= 0.0)
                continue;
            //! The disk faces the origin, as the disk that sampleLightRecord samples from there.
            const float denominator = dot(toOrigin, direction) / originDistance;
            if (denominator >= 0.0)
                continue;
            const float t = -originDistance / denominator;
            const float3 local = toOrigin + direction * t;
            if (dot(local, local) > light.position.w * light.position.w || !isNearer(hit, t, tMax))
                continue;
            hit.distance = t;
            hit.light = index;
            hit.radiance = shapeRadiance(light, -direction);
            hit.emitterCosine = -denominator;
            continue;
        }
        if (type != lightTypeRect && type != lightTypeDisk)
            continue;
        const float3 normal = light.direction.xyz;
        const float denominator = dot(normal, direction);
        if (denominator >= 0.0)
            continue;
        const float t = dot(light.position.xyz - origin, normal) / denominator;
        if (t <= 0.0 || t >= tMax)
            continue;
        const float3 local = origin + direction * t - light.position.xyz;
        const float x = dot(local, light.tangent.xyz) / dot(light.tangent.xyz, light.tangent.xyz);
        const float y = dot(local, light.bitangent.xyz) / dot(light.bitangent.xyz, light.bitangent.xyz);
        const bool inside = type == lightTypeRect ? (abs(x) <= 1.0 && abs(y) <= 1.0) : (x * x + y * y <= 1.0);
        if (!inside || !isNearer(hit, t, tMax))
            continue;
        hit.distance = t;
        hit.light = index;
        hit.radiance = light.radiance.xyz * surfaceTexture(light, areaUv(float2(x, y)), -direction) * spreadAttenuation(light, -denominator);
        hit.emitterCosine = -denominator;
    }
    if (hit.light != invalidIndex)
        hit.radiance *= lightFalloff(sceneLight(scene, hit.light), hit.distance);
    return hit;
}

//! The u with which sampleLightRecord picks point of a rect, disk, sphere, point or spot light from origin; false for the other lights.
bool lightSampleUv(LightRecord light, float3 origin, float3 point, out float2 uv) {
    uv = float2(0.0, 0.0);
    const uint type = light.meta.x;
    const float3 toCenter = light.position.xyz - origin;
    const float radius = light.position.w;
    if (type == lightTypeRect || type == lightTypeDisk) {
        const float3 local = point - light.position.xyz;
        const float2 offset = float2(dot(local, light.tangent.xyz) / dot(light.tangent.xyz, light.tangent.xyz),
                                     dot(local, light.bitangent.xyz) / dot(light.bitangent.xyz, light.bitangent.xyz));
        float2 low;
        float2 high;
        if (!spreadBounds(light, origin, low, high))
            return false;
        uv = isSpreadClamped(low, high) ? saturate((offset - low) / (high - low)) : type == lightTypeRect ? areaUv(offset) : inverseConcentricDisk(offset);
        return true;
    }
    if (type == lightTypeSphere || ((type == lightTypePoint || type == lightTypeSpot) && radius > 0.0 && isSphereShape(light))) {
        const float distanceSquared = dot(toCenter, toCenter);
        if (distanceSquared <= radius * radius)
            return false;
        const float cosThetaMax = safeSqrt(1.0 - radius * radius / distanceSquared);
        const float3 local = makeFrame(toCenter * rsqrt(distanceSquared)).toLocal(normalize(point - origin));
        const float phi = atan2(local.y, local.x);
        uv = float2((1.0 - local.z) / (1.0 - cosThetaMax), (phi < 0.0 ? phi + twoPi : phi) / twoPi);
        return true;
    }
    if (type == lightTypeDirectional) {
        const float cosThetaMax = light.direction.w;
        const float3 local = makeFrame(-light.direction.xyz).toLocal(normalize(point - origin));
        if (cosThetaMax >= 1.0 - 1e-7 || local.z < cosThetaMax)
            return false;
        const float phi = atan2(local.y, local.x);
        uv = float2(saturate((1.0 - local.z) / (1.0 - cosThetaMax)), (phi < 0.0 ? phi + twoPi : phi) / twoPi);
        return true;
    }
    if ((type != lightTypeSpot && type != lightTypePoint) || radius <= 0.0 || dot(toCenter, toCenter) <= 0.0)
        return false;
    uv = inverseConcentricDisk(makeFrame(-normalize(toCenter)).toLocal(point - light.position.xyz).xy / radius);
    return true;
}

//! Radiance from directional lights with a finite angle that a ray leaving the scene sees.
float3 directionalRadiance(SceneRecord scene, uint set, float3 direction, out uint light) {
    light = invalidIndex;
    float3 total = float3(0.0, 0.0, 0.0);
    for (uint index = 0; index < scene.counts.y; ++index) {
        if (scene.lights[index].meta.x == lightTypeTriangle)
            break;
        const LightRecord record = sceneLight(scene, index);
        if (record.meta.x != lightTypeDirectional || record.direction.w >= 1.0 - 1e-7 || !reachesSet(scene, index, set))
            continue;
        if (dot(-record.direction.xyz, direction) >= record.direction.w) {
            total += record.radiance.xyz / (pi * (1.0 - record.direction.w * record.direction.w));
            light = index;
        }
    }
    return total;
}
