#include "SoftRasterizing.h"
#include "Triangles.slang"

typealias Arguments = SoftRasterizing::Arguments;

static const uint vertexCount = SoftRasterizing::vertexCount;
static const uint triangleCount = SoftRasterizing::triangleCount;
static const float sigmoidLimit = 40.0;

struct SoftSample : IDifferentiable {
    float coverage;
    float depth;
    float3 color;
};

struct Corners {
    float2 uv0;
    float2 uv1;
    float2 uv2;
};

struct Blend {
    float maxDepth;
    float sum;
    float3 color;
};

float cross2(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }

bool isInside(float2 v0, float2 v1, float2 v2, float2 pixel) {
    const float3 sides = float3(cross2(v1 - v0, pixel - v0), cross2(v2 - v1, pixel - v1), cross2(v0 - v2, pixel - v2));
    return all(sides > 0.0) || all(sides < 0.0);
}

[Differentiable]
float getSquaredEdgeDistance(float2 point, float2 a, float2 b) {
    const float2 edge = b - a;
    const float along = clamp(dot(point - a, edge) / dot(edge, edge), 0.0, 1.0);
    const float2 offset = point - (a + along * edge);
    return dot(offset, offset);
}

[Differentiable]
SoftSample sampleTriangle(float4 p0, float4 p1, float4 p2, no_diff Corners corners, no_diff TexelBuffer texture, no_diff float2 pixel,
                          no_diff Arguments arguments) {
    const float2 v0 = p0.xy / p0.w;
    const float2 v1 = p1.xy / p1.w;
    const float2 v2 = p2.xy / p2.w;
    const float distance = min(min(getSquaredEdgeDistance(pixel, v0, v1), getSquaredEdgeDistance(pixel, v1, v2)), getSquaredEdgeDistance(pixel, v2, v0));
    const float side = no_diff isInside(detach(v0), detach(v1), detach(v2), pixel) ? 1.0 : -1.0;
    const float2 perspective = getBarycentrics(p0, p1, p2, pixel);
    float3 barycentrics = max(float3(perspective, 1.0 - perspective.x - perspective.y), 0.0);
    barycentrics /= barycentrics.x + barycentrics.y + barycentrics.z;
    SoftSample sample;
    sample.coverage = 1.0 / (1.0 + exp(-clamp(side * distance / arguments.sigma, -sigmoidLimit, sigmoidLimit)));
    sample.depth = (arguments.farDepth - dot(barycentrics, float3(p0.w, p1.w, p2.w))) / (arguments.farDepth - arguments.nearDepth);
    sample.color = sampleBilinear(texture, barycentrics.x * corners.uv0 + barycentrics.y * corners.uv1 + barycentrics.z * corners.uv2);
    return sample;
}

uint3 getTriangle(Arguments arguments, uint triangle) {
    return uint3(arguments.triangles[triangle * 3], arguments.triangles[triangle * 3 + 1], arguments.triangles[triangle * 3 + 2]);
}

Corners getCorners(Arguments arguments, uint triangle) {
    Corners corners;
    corners.uv0 = arguments.uvs[arguments.uvTriangles[triangle * 3]];
    corners.uv1 = arguments.uvs[arguments.uvTriangles[triangle * 3 + 1]];
    corners.uv2 = arguments.uvs[arguments.uvTriangles[triangle * 3 + 2]];
    return corners;
}

TexelBuffer getTexture(Arguments arguments) {
    return {arguments.texture, int2(arguments.textureWidth, arguments.textureHeight)};
}

float2 getPixelCenter(Arguments arguments, uint2 pixel) {
    return (float2(pixel) * 2.0 + 1.0) / float2(arguments.width, arguments.height) - 1.0;
}

SoftSample getSample(Arguments arguments, uint triangle, float2 pixel) {
    const uint3 vertices = getTriangle(arguments, triangle);
    return sampleTriangle(arguments.positions[vertices.x], arguments.positions[vertices.y], arguments.positions[vertices.z], getCorners(arguments, triangle),
                          getTexture(arguments), pixel, arguments);
}

float getWeight(Arguments arguments, SoftSample sample, float maxDepth) {
    return sample.coverage * exp((sample.depth - maxDepth) / arguments.gamma);
}

Blend blend(Arguments arguments, float2 pixel) {
    SoftSample samples[triangleCount];
    Blend result;
    result.maxDepth = arguments.epsilon;
    for (uint triangle = 0; triangle < triangleCount; ++triangle) {
        samples[triangle] = getSample(arguments, triangle, pixel);
        result.maxDepth = max(result.maxDepth, samples[triangle].depth);
    }
    result.sum = exp((arguments.epsilon - result.maxDepth) / arguments.gamma);
    result.color = result.sum * arguments.background.xyz;
    for (uint triangle = 0; triangle < triangleCount; ++triangle) {
        const float weight = getWeight(arguments, samples[triangle], result.maxDepth);
        result.sum += weight;
        result.color += weight * samples[triangle].color;
    }
    result.color /= result.sum;
    return result;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void render(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (any(id.xy >= uint2(arguments.width, arguments.height)))
        return;
    const float3 color = blend(arguments, getPixelCenter(arguments, id.xy)).color;
    const uint pixel = id.y * arguments.width + id.x;
    arguments.image[pixel * 3] = color.x;
    arguments.image[pixel * 3 + 1] = color.y;
    arguments.image[pixel * 3 + 2] = color.z;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clearGradients(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x < vertexCount * 4)
        atomicStore(arguments.positionGradient + id.x, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void backward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    const bool inside = all(id.xy < uint2(arguments.width, arguments.height));
    float4 gradients[vertexCount];
    [ForceUnroll]
    for (uint vertex = 0; vertex < vertexCount; ++vertex)
        gradients[vertex] = float4(0.0);
    if (inside) {
        const uint pixel = id.y * arguments.width + id.x;
        const float3 imageGradient = float3(arguments.imageGradient[pixel * 3], arguments.imageGradient[pixel * 3 + 1], arguments.imageGradient[pixel * 3 + 2]);
        const float2 center = getPixelCenter(arguments, id.xy);
        const Blend result = blend(arguments, center);
        for (uint triangle = 0; triangle < triangleCount; ++triangle) {
            const uint3 vertices = getTriangle(arguments, triangle);
            var p0 = diffPair(arguments.positions[vertices.x]);
            var p1 = diffPair(arguments.positions[vertices.y]);
            var p2 = diffPair(arguments.positions[vertices.z]);
            const SoftSample sample = getSample(arguments, triangle, center);
            const float share = exp((sample.depth - result.maxDepth) / arguments.gamma) / result.sum;
            const float weight = sample.coverage * share;
            const float difference = dot(imageGradient, sample.color - result.color);
            SoftSample.Differential sampleGradient;
            sampleGradient.coverage = share * difference;
            sampleGradient.depth = weight / arguments.gamma * difference;
            sampleGradient.color = weight * imageGradient;
            bwd_diff(sampleTriangle)(p0, p1, p2, getCorners(arguments, triangle), getTexture(arguments), center, arguments, sampleGradient);
            gradients[vertices.x] += p0.d;
            gradients[vertices.y] += p1.d;
            gradients[vertices.z] += p2.d;
        }
    }
    [ForceUnroll]
    for (uint vertex = 0; vertex < vertexCount; ++vertex) {
        [ForceUnroll]
        for (uint component = 0; component < 4; ++component) {
            const float sum = WaveActiveSum(gradients[vertex][component]);
            if (WaveIsFirstLane() && sum != 0.0)
                atomicAdd(arguments.positionGradient + vertex * 4 + component, sum);
        }
    }
}
