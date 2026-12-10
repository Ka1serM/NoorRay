#include "MeshShading.slang"

void addClip(Arguments arguments, uint vertex, float4 value) {
    const AtomicPtr<float> target = arguments.clipGradient + vertex * 4;
    atomicAdd(target, value.x);
    atomicAdd(target + 1, value.y);
    atomicAdd(target + 2, value.z);
    atomicAdd(target + 3, value.w);
}

[Differentiable] float getEdgeCrossing(float4 p1, float4 p2, no_diff float2 center, no_diff float2 halfSize, no_diff bool down) {
    float2 a = p1.xy / p1.w;
    float2 b = p2.xy / p2.w;
    float2 scale = halfSize;
    float2 offset = center;
    if (down) {
        a = a.yx;
        b = b.yx;
        scale = scale.yx;
        offset = offset.yx;
    }
    const float2 v1 = a * scale - offset;
    const float2 v2 = b * scale - offset;
    const float2 delta = v2 - v1;
    return (v1.x * delta.y - v1.y * delta.x) / delta.y;
}

bool isSameSign(float a, float b) {
    return (asint(a) ^ asint(b)) >= 0;
}

bool isRationalGreater(float n0, float n1, float d0, float d1) {
    return (n0 * d1 > n1 * d0) == isSameSign(d0, d1);
}

uint getMaximumIndex(float3 numerators, float3 denominators) {
    const bool greater10 = isRationalGreater(numerators.y, numerators.x, denominators.y, denominators.x);
    const bool greater20 = isRationalGreater(numerators.z, numerators.x, denominators.z, denominators.x);
    const bool greater21 = isRationalGreater(numerators.z, numerators.y, denominators.z, denominators.y);
    if (greater20 && greater21)
        return 2;
    return greater10 ? 1 : 0;
}

//! A silhouette edge of dr.antialias between a pixel and its right or lower neighbour; the pixels index the layer.
struct Edge {
    bool found;
    float alpha;
    uint triangle;
    uint index;
    uint pixel0;
    uint pixel1;
    float2 center;

    uint getTarget() { return alpha > 0.0 ? pixel0 : pixel1; }
};

Edge findEdge(Arguments arguments, uint layer, uint2 pixel, bool down) {
    Edge edge = {};
    edge.pixel0 = pixel.y * arguments.projection.width + pixel.x;
    edge.pixel1 = edge.pixel0 + (down ? arguments.projection.width : 1);
    const float4 raster0 = arguments.raster[getLayerPixel(arguments, layer, edge.pixel0)];
    const float4 raster1 = arguments.raster[getLayerPixel(arguments, layer, edge.pixel1)];
    if (raster0.w == raster1.w)
        return edge;
    const int triangle0 = int(raster0.w) - 1;
    const int triangle1 = int(raster1.w) - 1;
    int triangle = triangle0 >= 0 ? triangle0 : triangle1;
    if (triangle0 >= 0 && triangle1 >= 0)
        triangle = raster0.z < raster1.z ? triangle0 : triangle1;
    const bool first = triangle == triangle0;
    const uint2 owner = first ? pixel : pixel + (down ? uint2(0, 1) : uint2(1, 0));
    const uint3 vertices = getTriangle(arguments, triangle);
    const int3 opposites = int3(arguments.opposites[triangle * 3], arguments.opposites[triangle * 3 + 1], arguments.opposites[triangle * 3 + 2]);
    const float2 halfSize = float2(getSize(arguments)) * 0.5;
    const float2 center = float2(owner) + 0.5 - halfSize;
    float2 v[3];
    float2 o[3];
    [ForceUnroll] for (uint index = 0; index < 3; ++index) {
        const float4 position = arguments.clip[vertices[index]];
        const float4 opposite = opposites[index] < 0 ? position : arguments.clip[opposites[index]];
        if (position.w <= 0.0 || opposite.w <= 0.0)
            return edge;
        v[index] = position.xy / position.w * halfSize - center;
        o[index] = opposite.xy / opposite.w * halfSize - center;
    }
    const float area = (v[1].x - v[0].x) * (v[2].y - v[0].y) - (v[2].x - v[0].x) * (v[1].y - v[0].y);
    const float3 wings = float3((v[1].x - o[0].x) * (v[2].y - o[0].y) - (v[2].x - o[0].x) * (v[1].y - o[0].y),
                                (v[2].x - o[1].x) * (v[0].y - o[1].y) - (v[0].x - o[1].x) * (v[2].y - o[1].y),
                                (v[0].x - o[2].x) * (v[1].y - o[2].y) - (v[1].x - o[2].x) * (v[0].y - o[2].y));
    const bool3 silhouette = bool3(isSameSign(wings.x, area), isSameSign(wings.y, area), isSameSign(wings.z, area));
    if (!any(silhouette))
        return edge;
    if (down)
        [ForceUnroll] for (uint index = 0; index < 3; ++index) v[index] = v[index].yx;
    float3 dx = float3(v[2].x - v[1].x, v[0].x - v[2].x, v[1].x - v[0].x);
    float3 dy = float3(v[2].y - v[1].y, v[0].y - v[2].y, v[1].y - v[0].y);
    const float side = first ? 1.0 : -1.0;
    float3 distances = side * float3(v[1].x * dy.x - v[1].y * dx.x, v[2].x * dy.y - v[2].y * dx.y, v[0].x * dy.z - v[0].y * dx.z);
    [ForceUnroll] for (uint index = 0; index < 3; ++index) {
        if (!isSameSign(v[(index + 1) % 3].y, v[(index + 2) % 3].y))
            continue;
        distances[index] = -3.402823466e+38;
        dy[index] = 1.0;
    }
    const uint index = getMaximumIndex(distances, dy);
    if (!silhouette[index] || abs(dy[index]) < abs(dx[index]))
        return edge;
    const float crossing = distances[index] / dy[index];
    const float tolerance = 0.0625;
    if (crossing <= -tolerance || crossing >= 1.0 + tolerance)
        return edge;
    edge.found = true;
    edge.alpha = side * (0.5 - clamp(crossing, 0.0, 1.0));
    edge.triangle = triangle;
    edge.index = index;
    edge.center = center;
    return edge;
}

bool isInside(Arguments arguments, uint2 pixel) {
    return all(pixel < getSize(arguments));
}

bool hasNext(Arguments arguments, uint2 pixel, bool down) {
    return (down ? pixel.y + 1 : pixel.x + 1) < (down ? arguments.projection.height : arguments.projection.width);
}

bool hasPrevious(uint2 pixel, bool down) {
    return (down ? pixel.y : pixel.x) > 0;
}

uint2 getPrevious(uint2 pixel, bool down) {
    return pixel - (down ? uint2(0, 1) : uint2(1, 0));
}

float4 getEdgeDifference(Arguments arguments, uint layer, Edge edge) {
    return arguments.blended[getLayerPixel(arguments, layer, edge.pixel1)] - arguments.blended[getLayerPixel(arguments, layer, edge.pixel0)];
}

//! dr.antialias on the composite of one layer: each silhouette edge blends the colour across it into the pixel that it crosses.
float4 antialiasPixel(Arguments arguments, uint layer, uint2 pixel) {
    const uint index = pixel.y * arguments.projection.width + pixel.x;
    float4 color = arguments.blended[getLayerPixel(arguments, layer, index)];
    if (arguments.antialiasing == 0)
        return color;
    [ForceUnroll] for (uint direction = 0; direction < 2; ++direction) {
        const bool down = direction == 1;
        if (hasNext(arguments, pixel, down)) {
            const Edge edge = findEdge(arguments, layer, pixel, down);
            if (edge.found && edge.getTarget() == index)
                color += edge.alpha * getEdgeDifference(arguments, layer, edge);
        }
        if (hasPrevious(pixel, down)) {
            const Edge edge = findEdge(arguments, layer, getPrevious(pixel, down), down);
            if (edge.found && edge.getTarget() == index)
                color += edge.alpha * getEdgeDifference(arguments, layer, edge);
        }
    }
    return color;
}

//! The backward pass of dr.antialias: the gradient of the blended colours, and the gradient of the edge vertices from the moved crossing.
float4 antialiasPixelBackward(Arguments arguments, uint layer, uint2 pixel) {
    const uint index = pixel.y * arguments.projection.width + pixel.x;
    float4 gradient = arguments.compositeGradient[getLayerPixel(arguments, layer, index)];
    if (arguments.antialiasing == 0)
        return gradient;
    const float2 halfSize = float2(getSize(arguments)) * 0.5;
    [ForceUnroll] for (uint direction = 0; direction < 2; ++direction) {
        const bool down = direction == 1;
        if (hasPrevious(pixel, down)) {
            const Edge edge = findEdge(arguments, layer, getPrevious(pixel, down), down);
            if (edge.found)
                gradient += edge.alpha * arguments.compositeGradient[getLayerPixel(arguments, layer, edge.getTarget())];
        }
        if (!hasNext(arguments, pixel, down))
            continue;
        const Edge edge = findEdge(arguments, layer, pixel, down);
        if (!edge.found)
            continue;
        const float4 targetGradient = arguments.compositeGradient[getLayerPixel(arguments, layer, edge.getTarget())];
        gradient -= edge.alpha * targetGradient;
        const float weight = dot(targetGradient, getEdgeDifference(arguments, layer, edge));
        if (weight == 0.0 || abs(edge.alpha) >= 0.5)
            continue;
        const uint3 vertices = getTriangle(arguments, edge.triangle);
        const uint vertex1 = vertices[(edge.index + 1) % 3];
        const uint vertex2 = vertices[(edge.index + 2) % 3];
        var p1 = diffPair(arguments.clip[vertex1]);
        var p2 = diffPair(arguments.clip[vertex2]);
        bwd_diff(getEdgeCrossing)(p1, p2, edge.center, halfSize, down, -weight);
        addClip(arguments, vertex1, p1.d);
        addClip(arguments, vertex2, p2.d);
    }
    return gradient;
}
