#pragma once

#include "SurfaceGrid.slang"

//! Burley 2012, disney.brdf of the BRDF Explorer, with specular 0.5 and without tint, sheen, clearcoat, subsurface or anisotropy.
static const float dielectricReflectance = 0.04;
static const float minimumAlpha = 0.001;

[Differentiable]
float getSchlickWeight(float cosine) {
    const float complement = clamp(1.0 - cosine, 0.0, 1.0);
    const float square = complement * complement;
    return square * square * complement;
}

[Differentiable]
float getGtr2(float cosineHalf, float alpha) {
    const float alphaSquared = alpha * alpha;
    const float term = 1.0 + (alphaSquared - 1.0) * cosineHalf * cosineHalf;
    return alphaSquared / (pi * term * term);
}

[Differentiable]
float getSmithGgx(float cosine, float alpha) {
    const float alphaSquared = alpha * alpha;
    const float cosineSquared = cosine * cosine;
    return 1.0 / (cosine + sqrt(alphaSquared + cosineSquared - alphaSquared * cosineSquared));
}

[Differentiable]
float getSpecularAlpha(float roughness) {
    return max(minimumAlpha, roughness * roughness);
}

//! The BSDF times the cosine of the incoming direction; zero below the surface on either side.
[Differentiable]
float3 evaluateBsdf(Material material, float3 normal, no_diff float3 outgoing, no_diff float3 incoming) {
    const float cosineIncoming = dot(normal, incoming);
    const float cosineOutgoing = dot(normal, outgoing);
    if (cosineIncoming <= 0.0 || cosineOutgoing <= 0.0)
        return float3(0.0);
    const float3 halfway = normalize(incoming + outgoing);
    const float cosineHalf = dot(normal, halfway);
    const float cosineDifference = dot(incoming, halfway);
    const float retroReflection = 0.5 + 2.0 * cosineDifference * cosineDifference * material.roughness;
    const float diffuse = (1.0 + (retroReflection - 1.0) * getSchlickWeight(cosineIncoming)) *
                          (1.0 + (retroReflection - 1.0) * getSchlickWeight(cosineOutgoing));
    const float3 specularColour = lerp(float3(dielectricReflectance), material.albedo, material.metallic);
    const float3 fresnel = lerp(specularColour, float3(1.0), getSchlickWeight(cosineDifference));
    const float distribution = getGtr2(cosineHalf, getSpecularAlpha(material.roughness));
    const float geometryAlpha = (0.5 + 0.5 * material.roughness) * (0.5 + 0.5 * material.roughness);
    const float geometry = getSmithGgx(cosineIncoming, geometryAlpha) * getSmithGgx(cosineOutgoing, geometryAlpha);
    return (diffuse / pi * material.albedo * (1.0 - material.metallic) + geometry * distribution * fresnel) * cosineIncoming;
}

float3x3 getTangentFrame(float3 normal) {
    const float orientation = normal.z >= 0.0 ? 1.0 : -1.0;
    const float a = -1.0 / (orientation + normal.z);
    const float b = normal.x * normal.y * a;
    return float3x3(float3(1.0 + orientation * normal.x * normal.x * a, orientation * b, -orientation * normal.x), float3(b, orientation + normal.y * normal.y * a, -normal.y),
                    normal);
}

float3 toWorld(float3x3 frame, float3 local) {
    return local.x * frame[0] + local.y * frame[1] + local.z * frame[2];
}

//! Half of the samples take a cosine-weighted direction for the diffuse lobe and half a GGX half vector for the specular lobe.
float3 sampleBsdf(Material material, float3 normal, float3 outgoing, float choice, float2 square) {
    const float3x3 frame = getTangentFrame(normal);
    const float angle = 2.0 * pi * square.y;
    if (choice < 0.5) {
        const float radius = sqrt(square.x);
        return toWorld(frame, float3(radius * cos(angle), radius * sin(angle), sqrt(max(0.0, 1.0 - square.x))));
    }
    const float alpha = getSpecularAlpha(material.roughness);
    const float cosine = sqrt((1.0 - square.x) / (1.0 + (alpha * alpha - 1.0) * square.x));
    const float sine = sqrt(max(0.0, 1.0 - cosine * cosine));
    const float3 halfway = toWorld(frame, float3(sine * cos(angle), sine * sin(angle), cosine));
    return reflect(-outgoing, halfway);
}

float getBsdfPdf(Material material, float3 normal, float3 outgoing, float3 incoming) {
    const float cosineIncoming = dot(normal, incoming);
    if (cosineIncoming <= 0.0)
        return 0.0;
    const float3 halfway = normalize(incoming + outgoing);
    const float cosineHalf = dot(normal, halfway);
    const float cosineDifference = dot(incoming, halfway);
    const float specular = cosineHalf > 0.0 && cosineDifference > 0.0
                               ? getGtr2(cosineHalf, getSpecularAlpha(material.roughness)) * cosineHalf / (4.0 * cosineDifference)
                               : 0.0;
    return 0.5 * cosineIncoming / pi + 0.5 * specular;
}
