#pragma once

#include "EnvironmentSampling.slang"
#include "PrincipledBsdf.slang"

//! Wang et al. 2024 trace without a step limit; a GPU thread needs one.
static const uint maximumSteps = 4096;
//! num_grz in the configuration of Wang et al. 2024.
static const uint grazingBisections = 20;
//! sdf_deriv_eps in the configuration of Wang et al. 2024.
static const float maximumGrazingSlope = 0.1;
static const uint lightStrategies = 2;

struct Ray {
    float3 origin;
    float3 direction;
    float near;
    float far;

    float3 at(float distance) {
        return origin + distance * direction;
    }
}

//! The ray starts at the bounds plus the ray offset, or at its origin inside the bounds, as in the sphere tracing of Wang et al. 2024.
Ray clipRay(Arguments arguments, float3 origin, float3 direction) {
    Ray ray;
    ray.origin = origin;
    ray.direction = direction;
    const float3 inverse = 1.0 / direction;
    const float3 near = (arguments.grid.origin.xyz - origin) * inverse;
    const float3 far = (getUpperBound(arguments.grid) - origin) * inverse;
    const float entry = max(max(min(near.x, far.x), min(near.y, far.y)), min(near.z, far.z));
    ray.far = min(min(max(near.x, far.x), max(near.y, far.y)), max(near.z, far.z));
    ray.near = isInside(arguments.grid, origin) ? 0.0 : entry + arguments.rayOffset;
    return ray;
}

Ray getCameraRay(Arguments arguments, float2 film) {
    const float2 camera = (film - arguments.intrinsics.zw) / arguments.intrinsics.xy;
    const float3 direction = normalize(arguments.cameraForward.xyz + camera.x * arguments.cameraRight.xyz + camera.y * arguments.cameraDown.xyz);
    return clipRay(arguments, arguments.cameraPosition.xyz, direction);
}

Ray getShadowRay(Arguments arguments, float3 position, float3 direction) {
    return clipRay(arguments, position + direction * arguments.rayOffset, direction);
}

float2 getFilm(Arguments arguments, uint2 pixel, uint sample, inout Random random) {
    const float2 stratum = float2(float(sample % arguments.samplesPerSide), float(sample / arguments.samplesPerSide));
    return float2(pixel) + (stratum + random.next2()) / float(arguments.samplesPerSide);
}

//! The first hit of the sphere tracing and the relaxed silhouette point y* of equation 10 before it.
struct Trace {
    bool hit;
    float distance;
    bool grazing;
    float3 grazingPoint;
}

//! The bisection on the sign of the directional derivative between the points distance -+ value around the candidate, as in the code of Wang et al. 2024.
float3 findGrazingPoint(Arguments arguments, Ray ray, float distance, float value) {
    float3 lower = ray.at(distance - value);
    float3 upper = ray.at(distance + value);
    for (uint bisection = 0; bisection < grazingBisections; ++bisection) {
        const float3 middle = 0.5 * (lower + upper);
        const float slope = getDirectionalSlope(arguments, getCell(arguments.grid, middle), ray.direction);
        if (slope < 0.0)
            lower = middle;
        if (slope > 0.0)
            upper = middle;
    }
    return lower;
}

bool isRelaxedSilhouette(Arguments arguments, Ray ray, float3 point) {
    const Cell cell = getCell(arguments.grid, point);
    const float value = sampleScalar(arguments.sdf, cell);
    return value < arguments.sdfThreshold && value > arguments.hitThreshold && abs(getDirectionalSlope(arguments, cell, ray.direction)) < maximumGrazingSlope;
}

//! The relaxed silhouette candidate of Wang et al. 2024 is the lowest step where the directional derivative turns from negative to positive.
Trace traceSurface(Arguments arguments, Ray ray, bool findGrazing) {
    Trace trace;
    trace.hit = false;
    trace.distance = ray.far;
    trace.grazing = false;
    trace.grazingPoint = float3(0.0);
    float distance = ray.near;
    bool rising = true;
    bool found = false;
    float candidate = 0.0;
    float lowest = 0.0;
    for (uint count = 0; count < maximumSteps; ++count) {
        const float3 position = ray.at(distance);
        const Cell cell = getCell(arguments.grid, position);
        const float value = sampleScalar(arguments.sdf, cell);
        const float slope = findGrazing ? getDirectionalSlope(arguments, cell, ray.direction) : 0.0;
        if (findGrazing && !rising && slope > 0.0 && (!found || value < lowest) && value > arguments.hitThreshold) {
            found = true;
            candidate = distance;
            lowest = value;
        }
        distance += value;
        rising = slope > 0.0;
        const bool inRange = isInside(arguments.grid, position) && distance < ray.far;
        if (value <= arguments.hitThreshold) {
            trace.hit = inRange;
            trace.distance = distance;
            break;
        }
        if (!inRange)
            break;
    }
    if (!found)
        return trace;
    const float3 point = findGrazingPoint(arguments, ray, candidate, lowest);
    trace.grazing = isRelaxedSilhouette(arguments, ray, point);
    trace.grazingPoint = point;
    return trace;
}

bool isVisible(Arguments arguments, float3 position, float3 direction) {
    return !traceSurface(arguments, getShadowRay(arguments, position, direction), false).hit;
}

//! One direction of the direct light: from the environment map or from the BSDF, with its power heuristic weight over its density.
struct LightSample {
    float3 direction;
    float weight;
    EnvironmentLookup environment;
    bool grazing;
    float3 grazingPoint;
}

float getPowerHeuristic(float chosen, float other) {
    return chosen * chosen / (chosen * chosen + other * other);
}

//! Mitsuba's direct integrator: one emitter sample and one BSDF sample, each with a shadow ray and the power heuristic.
void sampleDirectLight(Arguments arguments, inout Random random, float3 position, float3 normal, float3 outgoing, Material material, bool findGrazing,
                       out LightSample samples[lightStrategies]) {
    const float4 environmentRandom = float4(random.next2(), random.next2());
    const float bsdfChoice = random.next();
    const float2 bsdfRandom = random.next2();
    float3 directions[lightStrategies];
    const bool environmentValid = sampleEnvironment(arguments, environmentRandom, directions[0]);
    directions[1] = sampleBsdf(material, normal, outgoing, bsdfChoice, bsdfRandom);
    [ForceUnroll]
    for (uint strategy = 0; strategy < lightStrategies; ++strategy) {
        LightSample light;
        light.direction = directions[strategy];
        light.weight = 0.0;
        light.environment = EnvironmentLookup(arguments, light.direction);
        light.grazing = false;
        light.grazingPoint = float3(0.0);
        samples[strategy] = light;
        if ((strategy == 0 && !environmentValid) || dot(normal, light.direction) <= 0.0)
            continue;
        const float environmentPdf = getEnvironmentPdf(arguments, light.direction);
        const float bsdfPdf = getBsdfPdf(material, normal, outgoing, light.direction);
        const float chosen = strategy == 0 ? environmentPdf : bsdfPdf;
        const float other = strategy == 0 ? bsdfPdf : environmentPdf;
        if (chosen <= 0.0)
            continue;
        const Trace shadow = traceSurface(arguments, getShadowRay(arguments, position, light.direction), findGrazing);
        samples[strategy].grazing = shadow.grazing;
        samples[strategy].grazingPoint = shadow.grazingPoint;
        if (!shadow.hit)
            samples[strategy].weight = getPowerHeuristic(chosen, other) / chosen;
    }
}

float3 getLightContribution(Material material, float3 normal, float3 outgoing, LightSample light) {
    if (light.weight == 0.0)
        return float3(0.0);
    return evaluateBsdf(material, normal, outgoing, light.direction) * light.environment.radiance * light.weight;
}

float3 shadePoint(Arguments arguments, inout Random random, float3 position, float3 direction) {
    const Cell cell = getCell(arguments.grid, position);
    const Material material = sampleMaterial(arguments, cell);
    const float3 normal = sampleNormal(arguments, cell);
    LightSample samples[lightStrategies];
    sampleDirectLight(arguments, random, position, normal, -direction, material, false, samples);
    float3 radiance = float3(0.0);
    [ForceUnroll]
    for (uint strategy = 0; strategy < lightStrategies; ++strategy)
        radiance += getLightContribution(material, normal, -direction, samples[strategy]);
    return radiance;
}

//! One camera ray with its shading, the light samples of its hit and, for the gradients, the relaxed silhouette points of the camera and shadow rays.
struct PixelSample {
    Ray ray;
    Trace trace;
    Cell cell;
    LightSample lights[lightStrategies];
    float3 radiance;
    float3 grazingRadiance;
}

PixelSample samplePixel(Arguments arguments, uint2 pixel, uint sample, bool findGrazing) {
    const uint pixelIndex = pixel.y * arguments.width + pixel.x;
    Random random = Random(pixelIndex, arguments.seed ^ (sample * 0x85ebca6bu));
    PixelSample result;
    result.ray = getCameraRay(arguments, getFilm(arguments, pixel, sample, random));
    result.trace = traceSurface(arguments, result.ray, findGrazing);
    result.grazingRadiance = float3(0.0);
    if (!result.trace.hit) {
        result.radiance = getBackground(arguments, result.ray.direction);
    } else {
        const float3 position = result.ray.at(result.trace.distance);
        result.cell = getCell(arguments.grid, position);
        const Material material = sampleMaterial(arguments, result.cell);
        const float3 normal = sampleNormal(arguments, result.cell);
        sampleDirectLight(arguments, random, position, normal, -result.ray.direction, material, findGrazing, result.lights);
        result.radiance = float3(0.0);
        [ForceUnroll]
        for (uint strategy = 0; strategy < lightStrategies; ++strategy)
            result.radiance += getLightContribution(material, normal, -result.ray.direction, result.lights[strategy]);
    }
    if (!result.trace.grazing)
        return result;
    Random grazingRandom = Random(pixelIndex, arguments.seed ^ (sample * 0x85ebca6bu) ^ 0x68e31da4u);
    result.grazingRadiance = shadePoint(arguments, grazingRandom, result.trace.grazingPoint, result.ray.direction);
    return result;
}

float toSrgb(float value) {
    return value <= 0.0031308 ? 12.92 * value : 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

float toLinear(float value) {
    return value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4);
}

float getSrgbSlope(float value) {
    return value <= 0.0031308 ? 12.92 : 1.055 / 2.4 * pow(value, 1.0 / 2.4 - 1.0);
}

uint getPixelIndex(Arguments arguments, uint2 pixel) {
    return (pixel.y * arguments.width + pixel.x) * 3;
}

void renderPixel(Arguments arguments, uint2 pixel) {
    const uint samples = arguments.samplesPerSide * arguments.samplesPerSide;
    float3 sum = float3(0.0);
    for (uint sample = 0; sample < samples; ++sample)
        sum += samplePixel(arguments, pixel, sample, false).radiance;
    const float3 linear = sum / float(samples);
    const uint index = getPixelIndex(arguments, pixel);
    arguments.image[index] = toSrgb(linear.x);
    arguments.image[index + 1] = toSrgb(linear.y);
    arguments.image[index + 2] = toSrgb(linear.z);
}
