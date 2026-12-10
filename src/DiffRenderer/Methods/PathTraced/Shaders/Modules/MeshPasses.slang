#pragma once

#include "Silhouettes.slang"

struct CornerNormals : IDifferentiable {
    float3 values[3];
}

[Differentiable]
CornerNormals getCornerNormals(float3 p0, float3 p1, float3 p2) {
    const float3 p[3] = { p0, p1, p2 };
    const float3 product = cross(p1 - p0, p2 - p0);
    const float lengthSquared = dot(product, product);
    CornerNormals result;
    [ForceUnroll]
    for (uint corner = 0; corner < 3; ++corner)
        result.values[corner] = float3(0.0);
    if (lengthSquared <= 0.0)
        return result;
    const float3 normal = product * rsqrt(lengthSquared);
    [ForceUnroll]
    for (uint corner = 0; corner < 3; ++corner)
        result.values[corner] = normal * unitAngle(normalize(p[(corner + 1) % 3] - p[corner]), normalize(p[(corner + 2) % 3] - p[corner]));
    return result;
}

[Differentiable]
float3 normalizeSum(float3 sum) {
    const float lengthSquared = dot(sum, sum);
    return lengthSquared > 0.0 ? sum * rsqrt(lengthSquared) : float3(1.0, 0.0, 0.0);
}

void addCornerNormals(Arguments arguments, uint triangle) {
    if (triangle >= arguments.triangleCount)
        return;
    const uint3 vertices = loadTriangle(arguments, triangle);
    const CornerNormals normals =
        getCornerNormals(loadPosition(arguments, vertices.x), loadPosition(arguments, vertices.y), loadPosition(arguments, vertices.z));
    for (uint corner = 0; corner < 3; ++corner)
        addFloat3(arguments.normalAccumulator, vertices[corner], normals.values[corner]);
}

void finishNormal(Arguments arguments, uint vertex) {
    if (vertex >= arguments.vertexCount)
        return;
    float3 sum;
    for (uint channel = 0; channel < 3; ++channel) {
        sum[channel] = atomicLoad(arguments.normalAccumulator + 3 * vertex + channel);
        atomicStore(arguments.normalAccumulator + 3 * vertex + channel, 0.0);
    }
    storeFloat3(arguments.normalSums, vertex, sum);
    storeFloat3(arguments.normals, vertex, normalizeSum(sum));
}

void backpropagateNormal(Arguments arguments, uint vertex) {
    if (vertex >= arguments.vertexCount)
        return;
    float3 gradient;
    for (uint channel = 0; channel < 3; ++channel) {
        gradient[channel] = atomicLoad(arguments.normalGradients + 3 * vertex + channel);
        atomicStore(arguments.normalGradients + 3 * vertex + channel, 0.0);
    }
    var pair = diffPair(loadFloat3(arguments.normalSums, vertex));
    bwd_diff(normalizeSum)(pair, gradient);
    storeFloat3(arguments.normalSumGradients, vertex, pair.d);
}

void backpropagateCorners(Arguments arguments, uint triangle) {
    if (triangle >= arguments.triangleCount)
        return;
    const uint3 vertices = loadTriangle(arguments, triangle);
    var p0 = diffPair(loadPosition(arguments, vertices.x));
    var p1 = diffPair(loadPosition(arguments, vertices.y));
    var p2 = diffPair(loadPosition(arguments, vertices.z));
    CornerNormals gradient;
    for (uint corner = 0; corner < 3; ++corner)
        gradient.values[corner] = loadFloat3(arguments.normalSumGradients, vertices[corner]);
    bwd_diff(getCornerNormals)(p0, p1, p2, gradient);
    addFloat3(arguments.positionGradients, vertices.x, p0.d);
    addFloat3(arguments.positionGradients, vertices.y, p1.d);
    addFloat3(arguments.positionGradients, vertices.z, p2.d);
}

void buildEnvironmentRow(Arguments arguments, uint row) {
    if (row >= arguments.environmentHeight)
        return;
    const uint columns = arguments.environmentWidth;
    const uint base = row * (columns + 1);
    float sum = 0.0;
    float previous = getEnvironmentWeight(arguments, 0, row);
    arguments.environmentRows[base] = 0.0;
    for (uint column = 0; column < columns; ++column) {
        const float next = getEnvironmentWeight(arguments, column + 1, row);
        sum += 0.5 * (previous + next) / float(columns);
        arguments.environmentRows[base + column + 1] = sum;
        previous = next;
    }
    arguments.environmentRowIntegrals[row] = sum;
}

void buildMarginal(Arguments arguments, uint index) {
    if (index != 0)
        return;
    const uint rows = arguments.environmentHeight;
    float sum = 0.0;
    arguments.environmentMarginal[0] = 0.0;
    for (uint row = 0; row + 1 < rows; ++row) {
        sum += 0.5 * (arguments.environmentRowIntegrals[row] + arguments.environmentRowIntegrals[row + 1]) / float(rows - 1);
        arguments.environmentMarginal[row + 1] = sum;
    }
}

[Differentiable]
float toSrgb(float value) {
    return value <= 0.0031308 ? value * 12.92 : pow(max(value, 0.0031308), 1.0 / 2.4) * 1.055 - 0.055;
}

[Differentiable]
float3 toSrgb(float3 value) {
    return float3(toSrgb(value.x), toSrgb(value.y), toSrgb(value.z));
}

uint getSampleIndex(Arguments arguments, uint3 id) {
    return (id.y * arguments.width + id.x) * arguments.samplesPerPixel + id.z;
}

bool isPixel(Arguments arguments, uint3 id) {
    return id.x < arguments.width && id.y < arguments.height && id.z < arguments.samplesPerPixel;
}

CameraRay makePixelRay(Arguments arguments, uint3 id, inout Random random) {
    return makeCameraRay(arguments, float2(id.xy) + random.next2());
}

void renderSample(Arguments arguments, uint3 id) {
    if (!isPixel(arguments, id))
        return;
    const uint index = getSampleIndex(arguments, id);
    Random random = Random(index, arguments.seed, 0x85ebca6bu);
    const CameraRay ray = makePixelRay(arguments, id, random);
    storeFloat3(arguments.sampleRadiance, index, tracePath(arguments, random, makePathState(ray.origin, ray.direction, ray.tMax, 0)));
}

void resolvePixel(Arguments arguments, uint3 id) {
    if (id.x >= arguments.width || id.y >= arguments.height)
        return;
    const uint pixel = id.y * arguments.width + id.x;
    float3 sum = float3(0.0);
    for (uint sample = 0; sample < arguments.samplesPerPixel; ++sample)
        sum += loadFloat3(arguments.sampleRadiance, pixel * arguments.samplesPerPixel + sample);
    const float3 mean = sum / float(arguments.samplesPerPixel);
    storeFloat3(arguments.radiance, pixel, mean);
    storeFloat3(arguments.image, pixel, toSrgb(mean));
}

void computeAdjoint(Arguments arguments, uint3 id) {
    if (id.x >= arguments.width || id.y >= arguments.height)
        return;
    const uint pixel = id.y * arguments.width + id.x;
    var pair = diffPair(loadFloat3(arguments.radiance, pixel));
    bwd_diff(toSrgb)(pair, loadFloat3(arguments.imageGradient, pixel));
    storeFloat3(arguments.adjoint, pixel, pair.d);
}

void replaySample(Arguments arguments, uint3 id) {
    if (!isPixel(arguments, id))
        return;
    const uint index = getSampleIndex(arguments, id);
    const float3 adjoint = loadFloat3(arguments.adjoint, id.y * arguments.width + id.x) / float(arguments.samplesPerPixel);
    if (all(adjoint == 0.0))
        return;
    Random random = Random(index, arguments.seed, 0x85ebca6bu);
    const CameraRay ray = makePixelRay(arguments, id, random);
    replayPath(arguments, random, ray, loadFloat3(arguments.sampleRadiance, index), adjoint);
}

void writePrimaryWeight(Arguments arguments, uint edge) {
    if (edge >= getEdgeCount(arguments))
        return;
    arguments.scanInput[edge] = getPrimarySilhouetteWeight(arguments, edge);
}

void writeIndirectWeight(Arguments arguments, uint edge) {
    if (edge >= getEdgeCount(arguments))
        return;
    arguments.scanInput[edge] = getIndirectEdgeWeight(arguments, edge);
}

void sampleBoundary(Arguments arguments, uint index) {
    if (index >= arguments.sampleCount)
        return;
    estimatePrimaryBoundary(arguments, index);
}

void gatherValues(Arguments arguments, uint index) {
    if (index >= arguments.valueCount)
        return;
    arguments.values[index] = atomicLoad(arguments.atomicValues + index);
    atomicStore(arguments.atomicValues + index, 0.0);
}

void clampValues(Arguments arguments, uint index) {
    if (index >= arguments.valueCount)
        return;
    arguments.values[index] = clamp(arguments.values[index], arguments.lowValue, arguments.highValue);
}
