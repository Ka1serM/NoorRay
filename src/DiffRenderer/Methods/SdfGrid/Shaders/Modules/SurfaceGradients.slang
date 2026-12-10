#pragma once

#include "SurfaceTracing.slang"

struct LightRadiance : IDifferentiable {
    float3 values[lightStrategies];
}

struct HitFrame {
    float3 fraction;
    float3 direction;
    float voxel;
    float3 lightDirections[lightStrategies];
    float lightWeights[lightStrategies];
}

//! The hit moves along the fixed ray by dt = -dSDF / (grad SDF . d); the light samples, their densities and their visibility stay fixed.
[Differentiable]
float3 shadeHit(CellValues values, LightRadiance radiance, no_diff HitFrame frame) {
    const float value = interpolateSdf(values, frame.fraction);
    const float3 slope = interpolateSdfSlope(values, frame.fraction, frame.voxel);
    const float shift = (value - detach(value)) / detach(dot(slope, frame.direction));
    const float3 fraction = frame.fraction - frame.direction * (shift / frame.voxel);
    const float3 normal = normalize(interpolateSdfSlope(values, fraction, frame.voxel));
    const Material material = interpolateMaterial(values, fraction);
    float3 result = float3(0.0);
    [ForceUnroll]
    for (uint strategy = 0; strategy < lightStrategies; ++strategy)
        result += evaluateBsdf(material, normal, -frame.direction, frame.lightDirections[strategy]) * radiance.values[strategy] * frame.lightWeights[strategy];
    return result;
}

void addHitGradient(Arguments arguments, PixelSample sample, float3 gradient, inout PendingCell pending) {
    HitFrame frame;
    frame.fraction = sample.cell.fraction;
    frame.direction = sample.ray.direction;
    frame.voxel = arguments.grid.origin.w;
    LightRadiance radiance;
    [ForceUnroll]
    for (uint strategy = 0; strategy < lightStrategies; ++strategy) {
        frame.lightDirections[strategy] = sample.lights[strategy].direction;
        frame.lightWeights[strategy] = sample.lights[strategy].weight;
        radiance.values[strategy] = sample.lights[strategy].environment.radiance;
    }
    var values = diffPair(loadCell(arguments, sample.cell));
    var lights = diffPair(radiance);
    bwd_diff(shadeHit)(values, lights, frame, gradient);
    pending.add(arguments, sample.cell, values.d);
    [ForceUnroll]
    for (uint strategy = 0; strategy < lightStrategies; ++strategy)
        sample.lights[strategy].environment.addGradient(arguments, lights.d.values[strategy]);
}

//! Equation 16 of Wang et al. 2024 with the normal velocity v = -dSDF(y*) of their code, without the division by |grad SDF|.
void addRelaxedBoundary(Arguments arguments, float3 point, float3 gradient, float3 difference) {
    addScalarGradient(arguments.sdfGradient, getCell(arguments.grid, point), -dot(gradient, difference) / arguments.sdfThreshold);
}

void addBoundaryGradient(Arguments arguments, PixelSample sample, float3 gradient) {
    if (sample.trace.grazing)
        addRelaxedBoundary(arguments, sample.trace.grazingPoint, gradient, sample.grazingRadiance - sample.radiance);
    if (!sample.trace.hit)
        return;
    const float3 position = sample.ray.at(sample.trace.distance);
    const Cell cell = getCell(arguments.grid, position);
    const Material material = sampleMaterial(arguments, cell);
    const float3 normal = sampleNormal(arguments, cell);
    [ForceUnroll]
    for (uint strategy = 0; strategy < lightStrategies; ++strategy) {
        const LightSample light = sample.lights[strategy];
        if (light.grazing)
            addRelaxedBoundary(arguments, light.grazingPoint, gradient, -getLightContribution(material, normal, -sample.ray.direction, light));
    }
}

void backwardPixel(Arguments arguments, uint2 pixel) {
    const uint index = getPixelIndex(arguments, pixel);
    const float3 imageGradient =
        float3(arguments.imageGradient[index], arguments.imageGradient[index + 1], arguments.imageGradient[index + 2]) * arguments.gradientScale;
    if (all(imageGradient == 0.0))
        return;
    const float3 linear = float3(toLinear(arguments.image[index]), toLinear(arguments.image[index + 1]), toLinear(arguments.image[index + 2]));
    const uint samples = arguments.samplesPerSide * arguments.samplesPerSide;
    const float3 gradient = imageGradient * float3(getSrgbSlope(linear.x), getSrgbSlope(linear.y), getSrgbSlope(linear.z)) / float(samples);
    const bool boundary = arguments.boundaryTerm != 0;
    PendingCell pending = PendingCell();
    for (uint sample = 0; sample < samples; ++sample) {
        const PixelSample pixelSample = samplePixel(arguments, pixel, sample, boundary);
        if (pixelSample.trace.hit)
            addHitGradient(arguments, pixelSample, gradient, pending);
        else
            addBackgroundGradient(arguments, pixelSample.ray.direction, gradient);
        if (boundary)
            addBoundaryGradient(arguments, pixelSample, gradient);
    }
    pending.flush(arguments);
}

//! The Laplacian loss of Wang et al. 2024: the sum of (value - mean of the six neighbours clamped to the grid)^2.
void addLaplacianGradient(Arguments arguments, uint index) {
    const Grid grid = arguments.grid;
    const int3 node = getNodePosition(grid, index);
    uint neighbours[6];
    float mean = 0.0;
    [ForceUnroll]
    for (uint neighbour = 0; neighbour < 6; ++neighbour) {
        neighbours[neighbour] = getNodeIndex(grid, clamp(node + getNeighbourOffset(neighbour), int3(0), int3(grid.size.xyz) - 1));
        mean += arguments.sdf[neighbours[neighbour]] / 6.0;
    }
    const float gradient = arguments.laplacianScale * (arguments.sdf[index] - mean);
    atomicAdd(arguments.sdfGradient + index, gradient);
    [ForceUnroll]
    for (uint neighbour = 0; neighbour < 6; ++neighbour)
        atomicAdd(arguments.sdfGradient + neighbours[neighbour], -gradient / 6.0);
}

void resampleNode(Arguments arguments, uint index) {
    const Grid grid = arguments.grid;
    const Cell cell = getCell(arguments.source, grid.origin.xyz + float3(getNodePosition(grid, index)) * grid.origin.w);
    arguments.sdf[index] = sampleScalar(arguments.sourceSdf, cell);
    for (uint channel = 0; channel < materialChannels; ++channel) {
        float value = 0.0;
        [ForceUnroll]
        for (uint corner = 0; corner < 8; ++corner)
            value += cell.getWeight(corner) * arguments.sourceMaterial[cell.getCorner(corner) * materialChannels + channel];
        arguments.material[index * materialChannels + channel] = value;
    }
}
