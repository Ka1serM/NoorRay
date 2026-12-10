#pragma once

#include "PathReplay.slang"

static const float minimumWalkWeight = pi / 180.0;
static const float normalFixEpsilon = 100.0 * floatEpsilon;

struct SilhouetteSample {
    bool valid;
    uint triangle;
    uint corner;
    float3 position;
    float3 direction;
    float3 normal;
    float3 edgeDirection;
    float2 uv;
    float pdf;
    float foreshortening;
}

uint getEdgeCount(Arguments arguments) {
    return 3 * arguments.triangleCount;
}

float2 getEdgeUv(uint corner, float s) {
    if (corner == 0)
        return float2(s, 0.0);
    if (corner == 1)
        return float2(1.0 - s, s);
    return float2(0.0, 1.0 - s);
}

float3 getSilhouetteNormal(float3 direction, float3 edgeDirection, float3 position, float3 opposite) {
    const float3 normal = normalize(cross(direction, edgeDirection));
    return dot(normal, opposite - position) > 0.0 ? -normal : normal;
}

float getPrimarySilhouetteWeight(Arguments arguments, uint edge) {
    const uint opposite = arguments.oppositeEdges[edge];
    const float3 viewpoint = arguments.origin.xyz;
    const float3 p0 = loadPosition(arguments, getEdgeVertex(arguments, edge, 0));
    const float3 p1 = loadPosition(arguments, getEdgeVertex(arguments, edge, 1));
    const float3 toP0 = normalize(p0 - viewpoint);
    const float3 toP1 = normalize(p1 - viewpoint);
    if (opposite != ProjectiveTracing::invalidEdge) {
        if (opposite < edge)
            return 0.0;
        const float3 normal = getFaceNormal(arguments, edge / 3);
        const float3 oppositeNormal = getFaceNormal(arguments, opposite / 3);
        if (dot(toP0, normal) * dot(toP0, oppositeNormal) > 0.0 || abs(dot(normal, oppositeNormal)) >= 1.0)
            return 0.0;
    }
    return unitAngle(toP0, toP1);
}

float getIndirectEdgeWeight(Arguments arguments, uint edge) {
    const uint opposite = arguments.oppositeEdges[edge];
    const float3 p0 = loadPosition(arguments, getEdgeVertex(arguments, edge, 0));
    const float3 p1 = loadPosition(arguments, getEdgeVertex(arguments, edge, 1));
    if (opposite == ProjectiveTracing::invalidEdge)
        return length(p1 - p0);
    if (opposite < edge || dot(getFaceNormal(arguments, edge / 3), getFaceNormal(arguments, opposite / 3)) >= 1.0)
        return 0.0;
    return length(p1 - p0);
}

float getSensorJacobian(Arguments arguments, float3 position, float3 edgeDirection, float3 normal) {
    const float2 alongEdge = fwd_diff(projectToFilm)(arguments, diffPair(position, edgeDirection)).d;
    const float2 alongNormal = fwd_diff(projectToFilm)(arguments, diffPair(position, normal)).d;
    return abs(alongEdge.x * alongNormal.y - alongEdge.y * alongNormal.x);
}

Surface makeForegroundSurface(Arguments arguments, SilhouetteSample sample) {
    Surface surface = makeSurface(arguments, sample.triangle, sample.uv, sample.direction);
    const float alpha = dot(surface.frame.n, sample.direction);
    if (alpha > -normalFixEpsilon) {
        surface.frame = makeFrame(normalize(surface.frame.n - (alpha + normalFixEpsilon) * sample.direction));
        surface.wi = surface.frame.toLocal(-sample.direction);
    }
    return surface;
}

float3 getRadianceDifference(Arguments arguments, inout Random random, SilhouetteSample sample, uint depth) {
    const float3 origin = sample.position + sample.direction * ((1.0 + maxComponent(abs(sample.position))) * rayEpsilon);
    const float3 background = tracePath(arguments, random, makePathState(origin, sample.direction, noLimit, depth));
    PathState foreground = makePathState(origin, sample.direction, noLimit, depth);
    foreground.shaded = true;
    foreground.shade = makeForegroundSurface(arguments, sample);
    return tracePath(arguments, random, foreground) - background;
}

SilhouetteSample samplePrimarySilhouette(Arguments arguments, float2 random) {
    SilhouetteSample sample = {};
    const uint edgeCount = getEdgeCount(arguments);
    const float total = arguments.primaryCdf[edgeCount - 1];
    if (total <= 0.0)
        return sample;
    const uint edge = findBin(arguments.primaryCdf, edgeCount, random.x * total);
    const float weight = arguments.primaryCdf[edge] - (edge > 0 ? arguments.primaryCdf[edge - 1] : 0.0);
    if (weight <= 0.0)
        return sample;
    const float3 p0 = loadPosition(arguments, getEdgeVertex(arguments, edge, 0));
    const float3 p1 = loadPosition(arguments, getEdgeVertex(arguments, edge, 1));
    const float3 p2 = loadPosition(arguments, getEdgeVertex(arguments, edge, 2));
    sample.triangle = edge / 3;
    sample.corner = edge % 3;
    sample.position = lerp(p0, p1, random.y);
    sample.uv = getEdgeUv(sample.corner, random.y);
    sample.pdf = weight / total / length(p1 - p0);
    sample.direction = normalize(sample.position - arguments.origin.xyz);
    sample.edgeDirection = normalize(p1 - p0);
    sample.normal = getSilhouetteNormal(sample.direction, sample.edgeDirection, sample.position, p2);
    sample.valid = sample.pdf > 0.0 && isfinite(sample.pdf);
    return sample;
}

void addBoundaryGradient(Arguments arguments, SilhouetteSample sample, float weight) {
    const uint3 vertices = loadTriangle(arguments, sample.triangle);
    const float3 barycentrics = float3(1.0 - sample.uv.x - sample.uv.y, sample.uv);
    for (uint corner = 0; corner < 3; ++corner)
        addFloat3(arguments.positionGradients, vertices[corner], weight * barycentrics[corner] * sample.normal);
}

float3 loadAdjoint(Arguments arguments, float2 pixel) {
    return loadFloat3(arguments.adjoint, getPixelIndex(arguments, pixel));
}

void estimatePrimaryBoundary(Arguments arguments, uint index) {
    Random random = Random(index, arguments.seed, 0x9e3779b9u);
    const SilhouetteSample sample = samplePrimarySilhouette(arguments, random.next2());
    if (!sample.valid)
        return;
    const Projection projection = projectToPixel(arguments, sample.position);
    if (!projection.valid)
        return;
    const float3 origin = sample.position - sample.direction * ((1.0 + maxComponent(abs(sample.position))) * rayEpsilon);
    const float distance = length(arguments.origin.xyz - origin);
    if (isOccluded(arguments, origin, -sample.direction, distance * (1.0 - shadowEpsilon)))
        return;
    const float jacobian = getSensorJacobian(arguments, sample.position, sample.edgeDirection, sample.normal);
    const float3 difference = getRadianceDifference(arguments, random, sample, 0);
    if (all(difference == 0.0))
        return;
    const float weight = dot(loadAdjoint(arguments, projection.pixel), difference) * jacobian / (sample.pdf * float(arguments.sampleCount));
    addBoundaryGradient(arguments, sample, weight);
}

SilhouetteSample sampleIndirectSilhouette(Arguments arguments, float3 point) {
    SilhouetteSample sample = {};
    const uint edgeCount = getEdgeCount(arguments);
    const float total = arguments.edgeCdf[edgeCount - 1];
    if (total <= 0.0)
        return sample;
    const float target = point.x * total;
    const uint edge = findBin(arguments.edgeCdf, edgeCount, target);
    const float before = edge > 0 ? arguments.edgeCdf[edge - 1] : 0.0;
    const float weight = arguments.edgeCdf[edge] - before;
    if (weight <= 0.0)
        return sample;
    const float s = clamp((target - before) / weight, 0.0, 1.0);
    const float3 p0 = loadPosition(arguments, getEdgeVertex(arguments, edge, 0));
    const float3 p1 = loadPosition(arguments, getEdgeVertex(arguments, edge, 1));
    const float3 p2 = loadPosition(arguments, getEdgeVertex(arguments, edge, 2));
    sample.triangle = edge / 3;
    sample.corner = edge % 3;
    sample.position = lerp(p0, p1, s);
    sample.uv = getEdgeUv(sample.corner, s);
    float3 normal = getFaceNormal(arguments, sample.triangle);
    const uint opposite = arguments.oppositeEdges[edge];
    const bool hasOpposite = opposite != ProjectiveTracing::invalidEdge;
    float3 oppositeNormal = hasOpposite ? getFaceNormal(arguments, opposite / 3) : float3(0.0);
    if (hasOpposite && dot(normal, normalize(p2 - p1)) > 0.0) {
        normal = -normal;
        oppositeNormal = -oppositeNormal;
    }
    sample.direction = squareToUniformSphere(point.yz);
    sample.edgeDirection = normalize(p1 - p0);
    sample.normal = getSilhouetteNormal(sample.direction, sample.edgeDirection, sample.position, p2);
    const bool valid = dot(sample.direction, normal) * dot(sample.direction, oppositeNormal) < 0.0 || !hasOpposite;
    sample.pdf = valid ? 0.25 * invPi / length(p0 - p1) * weight / total : 0.0;
    sample.foreshortening = length(cross(sample.edgeDirection, sample.direction));
    sample.valid = sample.pdf > 0.0 && isfinite(sample.pdf);
    return sample;
}

struct Importance {
    bool valid;
    float3 weight;
    float2 pixel;
    uint depth;
}

Importance sampleImportance(Arguments arguments, inout Random random, SilhouetteSample sample) {
    Importance importance = {};
    const float3 start = sample.position - sample.direction * ((1.0 + maxComponent(abs(sample.position))) * rayEpsilon);
    Surface surface = intersectSurface(arguments, start, -sample.direction, noLimit);
    if (!surface.valid)
        return importance;
    float3 throughput = float3(1.0);
    float3 selected = float3(0.0);
    Surface camera = {};
    uint depth = 0;
    uint cameraDepth = 0;
    uint found = 0;
    while (true) {
        random.next2();
        const SensorConnection connection = connectToSensor(arguments, surface.position);
        if (connection.valid) {
            const float3 origin = getSpawnOrigin(surface, connection.direction);
            const float range = length(arguments.origin.xyz - origin) * (1.0 - shadowEpsilon);
            if (!isOccluded(arguments, origin, normalize(arguments.origin.xyz - origin), range)) {
                ++found;
                if (random.next() * float(found) <= 1.0) {
                    camera = surface;
                    cameraDepth = depth;
                    selected = throughput;
                }
            }
        }
        ++depth;
        if (depth + 1 >= arguments.maxDepth)
            break;
        const float sample1 = random.next();
        const BsdfSample bsdf = samplePrincipled(surface.material, surface.wi, sample1, random.next2(), false);
        throughput *= bsdf.weight;
        const float3 direction = surface.frame.toWorld(bsdf.wo);
        if (all(direction == 0.0) || !all(isfinite(direction)))
            break;
        surface = intersectSurface(arguments, getSpawnOrigin(surface, direction), direction, noLimit);
        if (!surface.valid)
            break;
    }
    if (found == 0)
        return importance;
    random.next2();
    const SensorConnection connection = connectToSensor(arguments, camera.position);
    const float3 value = evaluatePrincipled(camera.material, camera.wi, camera.frame.toLocal(connection.direction), false).value;
    importance.weight = selected * connection.weight * value * float(found);
    importance.pixel = connection.pixel;
    importance.depth = cameraDepth + 2;
    importance.valid = any(importance.weight != 0.0);
    return importance;
}

struct IndirectIntegrand {
    bool valid;
    float3 value;
    float2 pixel;
    SilhouetteSample sample;
}

IndirectIntegrand evaluateIndirectIntegrand(Arguments arguments, inout Random random, float3 point) {
    IndirectIntegrand integrand = {};
    integrand.sample = sampleIndirectSilhouette(arguments, point);
    if (!integrand.sample.valid)
        return integrand;
    const Importance importance = sampleImportance(arguments, random, integrand.sample);
    if (!importance.valid)
        return integrand;
    const float3 difference = getRadianceDifference(arguments, random, integrand.sample, importance.depth - 1);
    if (all(difference == 0.0))
        return integrand;
    integrand.value = importance.weight * integrand.sample.foreshortening * difference / integrand.sample.pdf;
    integrand.pixel = importance.pixel;
    integrand.valid = true;
    return integrand;
}

float getIntegrandMass(Arguments arguments, inout Random random, float3 point) {
    const IndirectIntegrand integrand = evaluateIndirectIntegrand(arguments, random, point);
    if (!integrand.valid)
        return 0.0;
    const float mass = maxComponent(abs(integrand.value));
    return isinf(mass) ? 0.0 : mass;
}

struct Projected {
    bool valid;
    uint triangle;
    uint corner;
    uint next;
    float3 position;
    float3 direction;
}

float signOf(float value) {
    return value >= 0.0 ? 1.0 : -1.0;
}

Projected projectOnTriangle(Arguments arguments, uint triangle, float3 viewpoint, float sample, bool heuristic) {
    const uint3 vertices = loadTriangle(arguments, triangle);
    const float3 p[3] = { loadPosition(arguments, vertices.x), loadPosition(arguments, vertices.y), loadPosition(arguments, vertices.z) };
    const float3 normal = getFaceNormal(arguments, triangle);
    float3 cosines;
    uint3 neighbors;
    for (uint corner = 0; corner < 3; ++corner) {
        const uint opposite = arguments.oppositeEdges[3 * triangle + corner];
        const bool boundary = opposite == ProjectiveTracing::invalidEdge;
        neighbors[corner] = boundary ? triangle : opposite / 3;
        const float3 toNext = normalize(p[(corner + 1) % 3] - viewpoint);
        cosines[corner] = boundary ? -1.0 : dot(toNext, getFaceNormal(arguments, neighbors[corner])) * signOf(dot(toNext, normal));
    }
    float3 weights;
    bool failed = false;
    Projected projected = {};
    if (heuristic) {
        for (uint corner = 0; corner < 3; ++corner)
            weights[corner] = max(cosines[corner] <= 0.0 ? 0.5 * pi : acos(clamp(cosines[corner], -1.0, 1.0)), minimumWalkWeight);
        weights /= weights.x + weights.y + weights.z;
    } else {
        weights = select(cosines < 0.0, float3(1.0), float3(0.0));
        float sum = weights.x + weights.y + weights.z;
        failed = sum == 0.0;
        if (failed) {
            weights = float3(1.0);
            sum = 3.0;
        }
        weights /= sum;
    }
    projected.corner = sample >= weights.x ? 1 : 0;
    projected.corner = sample >= weights.x + weights.y ? 2 : projected.corner;
    projected.next = heuristic ? neighbors[projected.corner] : triangle;
    if (heuristic)
        failed = cosines[projected.corner] > 0.0;
    const float before = projected.corner == 0 ? 0.0 : (projected.corner == 1 ? weights.x : weights.x + weights.y);
    const float s = (sample - before) / weights[projected.corner];
    projected.triangle = triangle;
    projected.position = lerp(p[projected.corner], p[(projected.corner + 1) % 3], s);
    projected.direction = normalize(projected.position - viewpoint);
    projected.valid = !failed;
    return projected;
}

Projected jumpOnMesh(Arguments arguments, inout Random random, uint triangle, float3 viewpoint) {
    const float2 uv = squareToUniformTriangle(random.next2());
    const float edgeSample = random.next();
    Projected projected = projectOnTriangle(arguments, triangle, viewpoint, edgeSample, false);
    if (projected.valid)
        return projected;
    const uint3 vertices = loadTriangle(arguments, triangle);
    const float3 p0 = loadPosition(arguments, vertices.x);
    const float3 p1 = loadPosition(arguments, vertices.y);
    const float3 p2 = loadPosition(arguments, vertices.z);
    const float3 n0 = loadFloat3(arguments.normals, vertices.x);
    const float3 n1 = loadFloat3(arguments.normals, vertices.y);
    const float3 n2 = loadFloat3(arguments.normals, vertices.z);
    const float3 position = (1.0 - uv.x - uv.y) * p0 + uv.x * p1 + uv.y * p2;
    const float3 interpolated = (1.0 - uv.x - uv.y) * n0 + uv.x * n1 + uv.y * n2;
    const float inverseLength = rsqrt(dot(interpolated, interpolated));
    const float3 normal = interpolated * inverseLength;
    float3 normalAlongU = (n1 - n0) * inverseLength;
    float3 normalAlongV = (n2 - n0) * inverseLength;
    normalAlongU -= normal * dot(normal, normalAlongU);
    normalAlongV -= normal * dot(normal, normalAlongV);
    const float3 toView = normalize(viewpoint - position);
    const float a = dot(toView, normalAlongU);
    const float b = dot(toView, normalAlongV);
    const float c = dot(toView, normal);
    const float2 q = float2(-a * c, -b * c) / (a * a + b * b);
    const float3 projectedPosition = position + q.x * (p1 - p0) + q.y * (p2 - p0);
    const float3 projectedNormal = normalize(normal + q.x * normalAlongU + q.y * normalAlongV);
    const Hit hit = traceScene(arguments, projectedPosition + projectedNormal * rayEpsilon, -projectedNormal, 0.0, noLimit);
    if (!hit.valid || !all(isfinite(projectedPosition)))
        return projected;
    return projectOnTriangle(arguments, hit.triangle, viewpoint, edgeSample, false);
}

Projected projectSeed(Arguments arguments, inout Random random, SeedRay seed) {
    Projected projected = {};
    const Hit hit = traceScene(arguments, seed.origin, seed.direction, 0.0, noLimit);
    if (!hit.valid)
        return projected;
    uint triangle = hit.triangle;
    for (uint step = 0; step < arguments.walkCount; ++step) {
        projected = projectOnTriangle(arguments, triangle, seed.origin, random.next(), true);
        if (step + 1 < arguments.walkCount)
            triangle = projected.next;
    }
    if (projected.valid)
        return projected;
    return jumpOnMesh(arguments, random, triangle, seed.origin);
}

float3 invertSilhouetteSample(Arguments arguments, Projected projected) {
    uint edge = 3 * projected.triangle + projected.corner;
    const uint opposite = arguments.oppositeEdges[edge];
    if (opposite != ProjectiveTracing::invalidEdge && edge > opposite)
        edge = opposite;
    const uint edgeCount = getEdgeCount(arguments);
    const float total = arguments.edgeCdf[edgeCount - 1];
    const float cdf = arguments.edgeCdf[edge];
    const float weight = cdf - (edge > 0 ? arguments.edgeCdf[edge - 1] : 0.0);
    const float3 p0 = loadPosition(arguments, getEdgeVertex(arguments, edge, 0));
    const float3 p1 = loadPosition(arguments, getEdgeVertex(arguments, edge, 1));
    const float alpha = clamp(length(projected.position - p0) / length(p1 - p0), floatEpsilon, 1.0 - floatEpsilon);
    return float3(((alpha - 1.0) * weight + cdf) / total, uniformSphereToSquare(projected.direction));
}
