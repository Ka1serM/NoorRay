#pragma once

#include "TracingScene.slang"

//! Mitsuba derives eta = 2 / (1 - sqrt(0.08 specular)) - 1 from the default specular 0.5.
static const float specularEta = 1.5;
static const float specularInverseEta = 1.0 / 1.5;
static const float minimumAlpha = 0.001;

struct Material : IDifferentiable {
    float3 baseColor;
    float specTrans;
    float roughness;
    float metallic;
}

struct MaterialTaps : IDifferentiable {
    float3 colors[4];
    float3 shapes[4];
}

[Differentiable]
Material blendMaterial(MaterialTaps taps, float4 weights) {
    float3 color = float3(0.0);
    float3 shape = float3(0.0);
    [ForceUnroll]
    for (uint tap = 0; tap < 4; ++tap) {
        color += weights[tap] * taps.colors[tap];
        shape += weights[tap] * taps.shapes[tap];
    }
    Material material;
    material.baseColor = color;
    material.specTrans = shape.x;
    material.roughness = shape.y;
    material.metallic = shape.z;
    return material;
}

struct Fresnel : IDifferentiable {
    float reflectance;
    float cosThetaT;
    float etaIt;
    float etaTi;
}

[Differentiable]
Fresnel evaluateFresnel(float cosThetaI) {
    const bool outside = cosThetaI >= 0.0;
    Fresnel result;
    result.etaIt = outside ? specularEta : specularInverseEta;
    result.etaTi = outside ? specularInverseEta : specularEta;
    const float cosThetaTSquared = 1.0 - (1.0 - cosThetaI * cosThetaI) * result.etaTi * result.etaTi;
    const float cosI = abs(cosThetaI);
    const float cosT = sqrt(max(cosThetaTSquared, 0.0));
    const float perpendicular = (cosI - result.etaIt * cosT) / (cosI + result.etaIt * cosT);
    const float parallel = (cosT - result.etaIt * cosI) / (cosT + result.etaIt * cosI);
    result.reflectance = cosI == 0.0 ? 1.0 : 0.5 * (perpendicular * perpendicular + parallel * parallel);
    result.cosThetaT = cosThetaI >= 0.0 ? -cosT : cosT;
    return result;
}

[Differentiable]
float schlickWeight(float cosine) {
    const float m = clamp(1.0 - cosine, 0.0, 1.0);
    return m * m * m * m * m;
}

[Differentiable]
float getAlpha(float roughness) {
    return max(minimumAlpha, roughness * roughness);
}

[Differentiable]
float evaluateGgx(float alpha, float3 m) {
    const float scaled = (m.x * m.x + m.y * m.y) / (alpha * alpha) + m.z * m.z;
    const float result = 1.0 / (pi * alpha * alpha * scaled * scaled);
    return result * m.z > 1e-20 ? result : 0.0;
}

[Differentiable]
float smithG1(float alpha, float3 v, float3 m) {
    const float xyAlpha = alpha * alpha * (v.x * v.x + v.y * v.y);
    if (dot(v, m) * v.z <= 0.0)
        return 0.0;
    if (xyAlpha == 0.0)
        return 1.0;
    return 2.0 / (1.0 + sqrt(1.0 + xyAlpha / (v.z * v.z)));
}

[Differentiable]
float3 principledFresnel(Material material, float fresnelDielectric, float cosThetaI, float cosThetaT, float etaIt, bool frontSide, float transmissive) {
    const float weight = etaIt > 1.0 ? schlickWeight(abs(cosThetaI)) : schlickWeight(cosThetaT);
    const float3 r0 = material.metallic * material.baseColor;
    const float3 front = (1.0 - material.metallic) * fresnelDielectric + r0 + weight * (material.metallic - r0);
    return frontSide ? front : float3(transmissive * fresnelDielectric);
}

struct PrincipledParameters : IDifferentiable {
    float brdf;
    float bsdf;
    float albedo;
    float transWeight;
    float alpha;
    float specularWeight;
    float diffuseWeight;
}

[Differentiable]
PrincipledParameters getParameters(Material material, float cosThetaI) {
    PrincipledParameters parameters;
    parameters.bsdf = (1.0 - material.metallic) * material.specTrans;
    parameters.brdf = (1.0 - material.metallic) - parameters.bsdf;
    parameters.albedo = (material.baseColor.x + material.baseColor.y + material.baseColor.z) / 3.0;
    parameters.transWeight = parameters.bsdf * sqrt(max(parameters.albedo, 0.0));
    parameters.alpha = getAlpha(material.roughness);
    const Fresnel fresnel = evaluateFresnel(cosThetaI);
    const float3 f = principledFresnel(material, fresnel.reflectance, cosThetaI, abs(fresnel.cosThetaT), fresnel.etaIt, true, parameters.bsdf);
    parameters.specularWeight = parameters.transWeight * (1.0 - fresnel.reflectance) + (f.x + f.y + f.z) / 3.0;
    parameters.diffuseWeight = parameters.brdf * parameters.albedo;
    return parameters;
}

struct LobeProbabilities {
    float diffuse;
    float specReflect;
    float specTrans;
}

LobeProbabilities getLobeProbabilities(PrincipledParameters parameters, float reflectedEnergy, float fresnelDielectric, bool frontSide) {
    const float budget = frontSide ? parameters.specularWeight : 1.0;
    const float transmittedEnergy = parameters.transWeight * (1.0 - fresnelDielectric);
    const float energy = reflectedEnergy + transmittedEnergy;
    const float tau = energy > 0.0 ? transmittedEnergy / energy : 0.0;
    LobeProbabilities probabilities;
    probabilities.specTrans = budget * tau;
    probabilities.specReflect = budget - probabilities.specTrans;
    probabilities.diffuse = frontSide ? parameters.diffuseWeight : 0.0;
    const float total = probabilities.specReflect + probabilities.specTrans + probabilities.diffuse;
    const float inverse = total > 0.0 ? 1.0 / total : 0.0;
    probabilities.specReflect *= inverse;
    probabilities.specTrans *= inverse;
    probabilities.diffuse *= inverse;
    return probabilities;
}

struct BsdfValue : IDifferentiable {
    float3 value;
    float pdf;
}

[Differentiable]
BsdfValue evaluatePrincipled(Material material, float3 wi, float3 wo, no_diff bool radiance) {
    const PrincipledParameters parameters = getParameters(material, wi.z);
    const float cosThetaI = wi.z;
    const float cosThetaO = wo.z;
    const float cosThetaIo = cosThetaI * cosThetaO;
    const bool frontSide = cosThetaI > 0.0;
    const bool reflect = cosThetaIo > 0.0;
    const bool refract = cosThetaIo < 0.0;
    const float etaPath = frontSide ? specularEta : specularInverseEta;
    const float inverseEtaPath = frontSide ? specularInverseEta : specularEta;
    float3 wh = normalize(wo * (reflect ? 1.0 : etaPath) + wi);
    wh = wh.z < 0.0 ? -wh : wh;
    const float dotWiH = dot(wi, wh);
    const float dotWoH = dot(wo, wh);
    const Fresnel fresnel = evaluateFresnel(dotWiH);
    const float d = evaluateGgx(parameters.alpha, wh);
    const float g1i = smithG1(parameters.alpha, wi, wh);
    const float g1o = smithG1(parameters.alpha, wo, wh);
    const float jacobian = reflect ? 0.25 : abs(dotWiH * dotWoH) * etaPath * etaPath / ((etaPath * dotWoH + dotWiH) * (etaPath * dotWoH + dotWiH));
    const float pdfSpecular = d * g1i / abs(cosThetaI) * jacobian;
    const float weightSpecular = g1o * pdfSpecular;
    const float3 f =
        principledFresnel(material, fresnel.reflectance, dotWiH, abs(fresnel.cosThetaT), fresnel.etaIt, frontSide, parameters.bsdf);
    const LobeProbabilities probabilities = no_diff getLobeProbabilities(detach(parameters), detach((f.x + f.y + f.z) / 3.0),
                                                                          detach(fresnel.reflectance), frontSide);
    BsdfValue result;
    result.value = float3(0.0);
    result.pdf = 0.0;
    if (reflect) {
        result.value += f * weightSpecular;
        result.pdf += probabilities.specReflect * pdfSpecular;
    }
    if (refract && dotWoH * cosThetaO > 0.0) {
        const float scale = radiance ? inverseEtaPath * inverseEtaPath : 1.0;
        result.value += sqrt(max(material.baseColor, 0.0)) * (parameters.bsdf * scale * (1.0 - fresnel.reflectance) * weightSpecular);
        result.pdf += probabilities.specTrans * pdfSpecular;
    }
    if (reflect && frontSide) {
        const float fo = schlickWeight(cosThetaO);
        const float fi = schlickWeight(cosThetaI);
        const float diffuse = (1.0 - 0.5 * fi) * (1.0 - 0.5 * fo);
        const float rr = 2.0 * material.roughness * dotWoH * dotWoH;
        const float retro = rr * (fo * fi * (rr - 1.0) + fo + fi);
        result.value += material.baseColor * (parameters.brdf * invPi * (diffuse + retro) * cosThetaO);
        result.pdf += probabilities.diffuse * invPi * cosThetaO;
    }
    if (!isfinite(result.value.x + result.value.y + result.value.z))
        result.value = float3(0.0);
    return result;
}

float2 sampleVisibleSlope(float cosThetaI, float2 sample) {
    float2 p = squareToDiskConcentric(sample);
    const float s = 0.5 * (1.0 + cosThetaI);
    p.y = lerp(sqrt(max(1.0 - p.x * p.x, 0.0)), p.y, s);
    const float z = sqrt(max(1.0 - dot(p, p), 0.0));
    const float sinThetaI = sqrt(max(1.0 - cosThetaI * cosThetaI, 0.0));
    const float norm = 1.0 / (sinThetaI * p.y + cosThetaI * z);
    return float2(cosThetaI * p.y - sinThetaI * z, p.x) * norm;
}

float3 sampleGgxVisible(float alpha, float3 wi, float2 sample) {
    const float3 stretched = normalize(float3(alpha * wi.x, alpha * wi.y, wi.z));
    const float sinThetaSquared = max(1.0 - stretched.z * stretched.z, 0.0);
    const float inverseSine = rsqrt(sinThetaSquared);
    const bool vertical = abs(sinThetaSquared) <= 4.0 * floatEpsilon;
    const float cosPhi = vertical ? 1.0 : clamp(stretched.x * inverseSine, -1.0, 1.0);
    const float sinPhi = vertical ? 0.0 : clamp(stretched.y * inverseSine, -1.0, 1.0);
    float2 slope = sampleVisibleSlope(stretched.z, sample);
    slope = float2(cosPhi * slope.x - sinPhi * slope.y, sinPhi * slope.x + cosPhi * slope.y) * alpha;
    return normalize(float3(-slope.x, -slope.y, 1.0));
}

struct BsdfSample {
    bool valid;
    float3 wo;
    float pdf;
    float eta;
    float3 weight;
}

float3 reflectAround(float3 wi, float3 m) {
    return 2.0 * dot(wi, m) * m - wi;
}

float3 refractAround(float3 wi, float3 m, float cosThetaT, float etaTi) {
    return m * (dot(wi, m) * etaTi + cosThetaT) - wi * etaTi;
}

BsdfSample samplePrincipled(Material material, float3 wi, float sample1, float2 sample2, bool radiance) {
    BsdfSample result = {};
    const float cosThetaI = wi.z;
    const bool frontSide = cosThetaI > 0.0;
    const PrincipledParameters parameters = getParameters(material, cosThetaI);
    bool active = frontSide || parameters.bsdf > 0.0;
    const float3 m = sampleGgxVisible(parameters.alpha, cosThetaI >= 0.0 ? wi : -wi, sample2);
    const float dotWiM = dot(wi, m);
    const Fresnel fresnel = evaluateFresnel(dotWiM);
    const float3 f = principledFresnel(material, fresnel.reflectance, dotWiM, abs(fresnel.cosThetaT), fresnel.etaIt, frontSide, parameters.bsdf);
    const LobeProbabilities probabilities = getLobeProbabilities(parameters, meanComponent(f), fresnel.reflectance, frontSide);
    result.eta = 1.0;
    if (sample1 < probabilities.diffuse) {
        result.wo = squareToCosineHemisphere(sample2);
    } else if (sample1 < probabilities.diffuse + probabilities.specTrans) {
        result.wo = refractAround(wi, m, fresnel.cosThetaT, fresnel.etaTi);
        result.eta = fresnel.etaIt;
        active = active && cosThetaI * result.wo.z < 0.0;
    } else {
        result.wo = reflectAround(wi, m);
        active = active && cosThetaI * result.wo.z > 0.0;
    }
    const BsdfValue value = evaluatePrincipled(material, wi, result.wo, radiance);
    result.pdf = value.pdf;
    result.valid = active && value.pdf > 0.0;
    result.weight = result.valid ? value.value / value.pdf : float3(0.0);
    return result;
}
