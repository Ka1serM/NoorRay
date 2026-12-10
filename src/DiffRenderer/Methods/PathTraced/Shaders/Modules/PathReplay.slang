#pragma once

#include "Principled.slang"

static const float rouletteLimit = 0.95;

struct MaterialLookup {
    uint4 indices;
    bool textured;
    float2 uvs[3];
    float2 size;
}

struct Surface {
    bool valid;
    uint triangle;
    uint3 vertices;
    float2 barycentrics;
    float3 position;
    float3 geometricNormal;
    Frame frame;
    float3 wi;
    Material material;
}

MaterialLookup getMaterialLookup(Arguments arguments, uint triangle, uint3 vertices, float2 barycentrics) {
    MaterialLookup lookup;
    lookup.textured = arguments.textured != 0;
    lookup.size = float2(arguments.textureWidth, arguments.textureHeight);
    if (!lookup.textured) {
        lookup.indices = uint4(vertices, vertices.x);
        return lookup;
    }
    float2 uv = float2(0.0);
    const float3 weights = float3(1.0 - barycentrics.x - barycentrics.y, barycentrics);
    for (uint corner = 0; corner < 3; ++corner) {
        lookup.uvs[corner] = float2(arguments.cornerUvs[2 * (3 * triangle + corner)], arguments.cornerUvs[2 * (3 * triangle + corner) + 1]);
        uv += weights[corner] * lookup.uvs[corner];
    }
    const float2 base = floor(uv * lookup.size - 0.5);
    const int2 size = int2(arguments.textureWidth, arguments.textureHeight);
    const int2 low = ((int2(base) % size) + size) % size;
    const int2 high = (low + 1) % size;
    lookup.indices = uint4(low.y * size.x + low.x, low.y * size.x + high.x, high.y * size.x + low.x, high.y * size.x + high.x);
    return lookup;
}

[Differentiable]
float4 getMaterialWeights(no_diff MaterialLookup lookup, float b0, float b1, float b2) {
    if (!lookup.textured)
        return float4(b0, b1, b2, 0.0);
    const float2 uv = b0 * lookup.uvs[0] + b1 * lookup.uvs[1] + b2 * lookup.uvs[2];
    const float2 position = uv * lookup.size - 0.5;
    const float2 fraction = position - no_diff floor(detach(position));
    return float4((1.0 - fraction.x) * (1.0 - fraction.y), fraction.x * (1.0 - fraction.y), (1.0 - fraction.x) * fraction.y, fraction.x * fraction.y);
}

MaterialTaps loadMaterialTaps(Arguments arguments, uint4 indices) {
    MaterialTaps taps;
    for (uint tap = 0; tap < 4; ++tap) {
        const uint base = indices[tap] * ProjectiveTracing::materialChannels;
        taps.colors[tap] = float3(arguments.materials[base], arguments.materials[base + 1], arguments.materials[base + 2]);
        taps.shapes[tap] = float3(arguments.materials[base + 3], arguments.materials[base + 4], arguments.materials[base + 5]);
    }
    return taps;
}

Surface makeSurface(Arguments arguments, uint triangle, float2 barycentrics, float3 direction) {
    Surface surface;
    surface.valid = true;
    surface.triangle = triangle;
    surface.barycentrics = barycentrics;
    surface.vertices = loadTriangle(arguments, triangle);
    const float3 weights = float3(1.0 - barycentrics.x - barycentrics.y, barycentrics);
    const float3 p0 = loadPosition(arguments, surface.vertices.x);
    const float3 p1 = loadPosition(arguments, surface.vertices.y);
    const float3 p2 = loadPosition(arguments, surface.vertices.z);
    surface.position = weights.x * p0 + weights.y * p1 + weights.z * p2;
    surface.geometricNormal = normalize(cross(p1 - p0, p2 - p0));
    const float3 shading = weights.x * loadFloat3(arguments.normals, surface.vertices.x) + weights.y * loadFloat3(arguments.normals, surface.vertices.y)
                           + weights.z * loadFloat3(arguments.normals, surface.vertices.z);
    surface.frame = makeFrame(normalize(shading));
    surface.wi = surface.frame.toLocal(-direction);
    const MaterialLookup lookup = getMaterialLookup(arguments, triangle, surface.vertices, barycentrics);
    surface.material = blendMaterial(loadMaterialTaps(arguments, lookup.indices), getMaterialWeights(lookup, weights.x, weights.y, weights.z));
    return surface;
}

Surface intersectSurface(Arguments arguments, float3 origin, float3 direction, float tMax) {
    const Hit hit = traceScene(arguments, origin, direction, 0.0, tMax);
    if (!hit.valid) {
        Surface missed = {};
        return missed;
    }
    return makeSurface(arguments, hit.triangle, hit.barycentrics, direction);
}

float3 getSpawnOrigin(Surface surface, float3 direction) {
    return offsetPosition(surface.position, surface.geometricNormal, direction);
}

struct SeedRay {
    bool valid;
    float3 origin;
    float3 direction;
}

struct PathState {
    float3 origin;
    float3 direction;
    float tMax;
    uint depth;
    bool shaded;
    Surface shade;
}

PathState makePathState(float3 origin, float3 direction, float tMax, uint depth) {
    PathState state = {};
    state.origin = origin;
    state.direction = direction;
    state.tMax = tMax;
    state.depth = depth;
    return state;
}

float3 getMissRadiance(Arguments arguments, uint depth, float3 direction) {
    return depth == 0 ? getBackground(arguments) : evaluateEnvironment(arguments, direction);
}

float getMissWeight(Arguments arguments, uint depth, bool previousDelta, float previousPdf, float3 direction) {
    if (depth == 0 || previousDelta)
        return 1.0;
    return powerHeuristic(previousPdf, getEnvironmentPdf(arguments, direction));
}

struct DirectSample {
    bool active;
    EnvironmentSample emitter;
    float weight;
    float3 value;
}

DirectSample sampleDirect(Arguments arguments, Surface surface, float2 sample, bool active) {
    DirectSample direct = {};
    direct.emitter = sampleEnvironment(arguments, sample);
    direct.active = active && direct.emitter.valid;
    if (!direct.active)
        return direct;
    const float3 origin = getSpawnOrigin(surface, direct.emitter.direction);
    direct.active = !isOccluded(arguments, origin, direct.emitter.direction, noLimit);
    if (!direct.active)
        return direct;
    const BsdfValue bsdf = evaluatePrincipled(surface.material, surface.wi, surface.frame.toLocal(direct.emitter.direction), true);
    direct.weight = powerHeuristic(direct.emitter.pdf, bsdf.pdf);
    direct.value = direct.weight * bsdf.value * direct.emitter.radiance / direct.emitter.pdf;
    return direct;
}

struct Roulette {
    bool continues;
    float3 throughput;
}

Roulette applyRoulette(Arguments arguments, float3 throughput, float eta, uint depth, float sample) {
    Roulette roulette;
    const float largest = maxComponent(throughput);
    const float probability = min(largest * eta * eta, rouletteLimit);
    const bool active = depth >= arguments.rrDepth;
    roulette.throughput = active ? throughput / probability : throughput;
    roulette.continues = largest != 0.0 && (!active || sample < probability);
    return roulette;
}

float3 tracePath(Arguments arguments, inout Random random, PathState state, bool collectSeeds, out SeedRay seed) {
    seed = {};
    uint seedCount = 0;
    float3 radiance = float3(0.0);
    float3 throughput = float3(1.0);
    float eta = 1.0;
    bool previousDelta = true;
    float previousPdf = 1.0;
    uint depth = state.depth;
    float3 origin = state.origin;
    float3 direction = state.direction;
    float tMax = state.tMax;
    bool first = true;
    while (true) {
        const Surface surface = first && state.shaded ? state.shade : intersectSurface(arguments, origin, direction, tMax);
        first = false;
        if (!surface.valid) {
            radiance += throughput * getMissWeight(arguments, depth, previousDelta, previousPdf, direction) * getMissRadiance(arguments, depth, direction);
            break;
        }
        const bool depthAllowed = depth + 1 < arguments.maxDepth;
        const DirectSample direct = sampleDirect(arguments, surface, random.next2(), depthAllowed);
        const float sample1 = random.next();
        const BsdfSample bsdf = samplePrincipled(surface.material, surface.wi, sample1, random.next2(), true);
        if (direct.active)
            radiance += throughput * direct.value;
        const float3 nextDirection = surface.frame.toWorld(bsdf.wo);
        const float3 nextOrigin = getSpawnOrigin(surface, nextDirection);
        eta *= bsdf.eta;
        throughput *= bsdf.weight;
        if (collectSeeds && depthAllowed) {
            SeedRay candidate;
            candidate.valid = true;
            candidate.origin = nextOrigin;
            candidate.direction = nextDirection;
            if (random.next() > 0.5) {
                candidate.origin = getSpawnOrigin(surface, direct.emitter.direction);
                candidate.direction = direct.emitter.direction;
            }
            ++seedCount;
            if (random.next() * float(seedCount) <= 1.0)
                seed = candidate;
        }
        const Roulette roulette = applyRoulette(arguments, throughput, eta, depth, random.next());
        throughput = roulette.throughput;
        previousPdf = bsdf.pdf;
        previousDelta = false;
        ++depth;
        if (!depthAllowed || !roulette.continues || !bsdf.valid)
            break;
        origin = nextOrigin;
        direction = nextDirection;
        tMax = noLimit;
    }
    return radiance;
}

float3 tracePath(Arguments arguments, inout Random random, PathState state) {
    SeedRay unused;
    return tracePath(arguments, random, state, false, unused);
}

struct VertexInputs : IDifferentiable {
    float3 corners[3];
    float3 normals[3];
    float3 previous[3];
    MaterialTaps material;
    float3 texels[4];
}

struct VertexContext {
    float3 rayOrigin;
    float3 rayDirection;
    bool hasPrevious;
    float3 previousOrigin;
    float3 previousDirection;
    MaterialLookup lookup;
    bool direct;
    float3 directDirection;
    float4 directWeights;
    float3 directScale;
    bool continues;
    bool nextValid;
    float3 nextPosition;
    float3 nextNormal;
    float3 nextDirection;
    float3 remaining;
}

[Differentiable]
float3 intersectTriangle(no_diff float3 origin, no_diff float3 direction, float3 p0, float3 p1, float3 p2) {
    const float3 edge1 = p1 - p0;
    const float3 edge2 = p2 - p0;
    const float3 pv = cross(direction, edge2);
    const float inverse = 1.0 / dot(edge1, pv);
    const float3 tv = origin - p0;
    const float3 qv = cross(tv, edge1);
    return float3(dot(edge2, qv), dot(tv, pv), dot(direction, qv)) * inverse;
}

[Differentiable]
float3 replaceGradient(float3 primal, float3 attached) {
    return detach(primal) + attached - detach(attached);
}

[Differentiable]
float3 relativeGradient(float3 value) {
    const float3 primal = detach(value);
    return float3(primal.x != 0.0 ? value.x / primal.x : 0.0, primal.y != 0.0 ? value.y / primal.y : 0.0, primal.z != 0.0 ? value.z / primal.z : 0.0);
}

[Differentiable]
float3 getVertexRadiance(VertexInputs inputs, no_diff VertexContext context) {
    const float3 hit = intersectTriangle(context.rayOrigin, context.rayDirection, inputs.corners[0], inputs.corners[1], inputs.corners[2]);
    const float b1 = hit.y;
    const float b2 = hit.z;
    const float b0 = 1.0 - b1 - b2;
    const float3 position = context.rayOrigin + hit.x * context.rayDirection;
    const float3 normal = normalize(b0 * inputs.normals[0] + b1 * inputs.normals[1] + b2 * inputs.normals[2]);
    const Frame frame = makeFrame(normal);
    const Material material = blendMaterial(inputs.material, getMaterialWeights(context.lookup, b0, b1, b2));
    float3 wi = frame.toLocal(-context.rayDirection);
    if (context.hasPrevious) {
        const float previousT =
            intersectTriangle(context.previousOrigin, context.previousDirection, inputs.previous[0], inputs.previous[1], inputs.previous[2]).x;
        const float3 previousPosition = context.previousOrigin + previousT * context.previousDirection;
        const Frame fixedFrame = makeFrame(detach(normal));
        wi = replaceGradient(wi, fixedFrame.toLocal(normalize(previousPosition - detach(position))));
    }
    float3 radiance = float3(0.0);
    if (context.direct) {
        float3 emitted = float3(0.0);
        [ForceUnroll]
        for (uint tap = 0; tap < 4; ++tap)
            emitted += context.directWeights[tap] * inputs.texels[tap];
        radiance += context.directScale * evaluatePrincipled(material, wi, frame.toLocal(context.directDirection), true).value * emitted;
    }
    if (context.continues) {
        float3 direction = context.nextDirection;
        float jacobian = 1.0;
        if (context.nextValid) {
            const float3 offset = context.nextPosition - position;
            const float distanceSquared = dot(offset, offset);
            const float3 toNext = offset * rsqrt(distanceSquared);
            direction = replaceGradient(context.nextDirection, toNext);
            jacobian = abs(dot(context.nextNormal, toNext)) / distanceSquared;
        }
        const float3 value = evaluatePrincipled(material, wi, frame.toLocal(direction), true).value;
        const float jacobianPrimal = detach(jacobian);
        radiance += context.remaining * relativeGradient(value) * (jacobianPrimal != 0.0 ? jacobian / jacobianPrimal : 0.0);
    }
    return radiance;
}

void scatterVertexGradients(Arguments arguments, Surface surface, uint3 previousVertices, VertexContext context, EnvironmentTaps taps, VertexInputs gradients) {
    for (uint corner = 0; corner < 3; ++corner) {
        addFloat3(arguments.positionGradients, surface.vertices[corner], gradients.corners[corner]);
        addFloat3(arguments.normalGradients, surface.vertices[corner], gradients.normals[corner]);
        if (context.hasPrevious)
            addFloat3(arguments.positionGradients, previousVertices[corner], gradients.previous[corner]);
    }
    const uint tapCount = context.lookup.textured ? 4 : 3;
    for (uint tap = 0; tap < tapCount; ++tap) {
        const uint base = context.lookup.indices[tap] * 2;
        addFloat3(arguments.materialGradients, base, gradients.material.colors[tap]);
        addFloat3(arguments.materialGradients, base + 1, gradients.material.shapes[tap]);
    }
    if (!context.direct)
        return;
    for (uint tap = 0; tap < 4; ++tap)
        addFloat3(arguments.environmentGradients, taps.texels[tap], gradients.texels[tap]);
}

VertexInputs loadVertexInputs(Arguments arguments, Surface surface, uint3 previousVertices, bool hasPrevious, uint4 materialIndices, EnvironmentTaps taps,
                              bool direct) {
    VertexInputs inputs;
    for (uint corner = 0; corner < 3; ++corner) {
        inputs.corners[corner] = loadPosition(arguments, surface.vertices[corner]);
        inputs.normals[corner] = loadFloat3(arguments.normals, surface.vertices[corner]);
        inputs.previous[corner] = hasPrevious ? loadPosition(arguments, previousVertices[corner]) : float3(0.0);
    }
    inputs.material = loadMaterialTaps(arguments, materialIndices);
    for (uint tap = 0; tap < 4; ++tap)
        inputs.texels[tap] = direct ? loadFloat3(arguments.environment, taps.texels[tap]) : float3(0.0);
    return inputs;
}

void addEnvironmentGradient(Arguments arguments, float3 direction, float3 adjoint) {
    const EnvironmentTaps taps = getEnvironmentTaps(arguments, directionToUv(direction));
    for (uint tap = 0; tap < 4; ++tap)
        addFloat3(arguments.environmentGradients, taps.texels[tap], taps.weights[tap] * adjoint);
}

void replayPath(Arguments arguments, inout Random random, CameraRay camera, float3 total, float3 adjoint) {
    float3 remaining = total;
    float3 throughput = float3(1.0);
    float eta = 1.0;
    bool previousDelta = true;
    float previousPdf = 1.0;
    uint depth = 0;
    float3 origin = camera.origin;
    float3 direction = camera.direction;
    bool hasPrevious = false;
    float3 previousOrigin = float3(0.0);
    float3 previousDirection = float3(0.0);
    uint3 previousVertices = uint3(0);
    Surface surface = intersectSurface(arguments, origin, direction, camera.tMax);
    while (true) {
        if (!surface.valid) {
            const float3 emitted = throughput * getMissWeight(arguments, depth, previousDelta, previousPdf, direction);
            if (depth > 0)
                addEnvironmentGradient(arguments, direction, emitted * adjoint);
            break;
        }
        const bool depthAllowed = depth + 1 < arguments.maxDepth;
        const DirectSample direct = sampleDirect(arguments, surface, random.next2(), depthAllowed);
        const float sample1 = random.next();
        const BsdfSample bsdf = samplePrincipled(surface.material, surface.wi, sample1, random.next2(), true);
        if (direct.active)
            remaining -= throughput * direct.value;
        const float3 nextDirection = surface.frame.toWorld(bsdf.wo);
        const float3 nextOrigin = getSpawnOrigin(surface, nextDirection);
        const float3 vertexThroughput = throughput;
        eta *= bsdf.eta;
        throughput *= bsdf.weight;
        const Roulette roulette = applyRoulette(arguments, throughput, eta, depth, random.next());
        throughput = roulette.throughput;
        const bool continues = depthAllowed && roulette.continues && bsdf.valid;
        Surface next = {};
        if (continues)
            next = intersectSurface(arguments, nextOrigin, nextDirection, noLimit);
        VertexContext context;
        context.rayOrigin = origin;
        context.rayDirection = direction;
        context.hasPrevious = hasPrevious;
        context.previousOrigin = previousOrigin;
        context.previousDirection = previousDirection;
        context.lookup = getMaterialLookup(arguments, surface.triangle, surface.vertices, surface.barycentrics);
        context.direct = direct.active;
        context.directDirection = direct.emitter.direction;
        context.directWeights = direct.emitter.taps.weights;
        context.directScale = direct.active ? vertexThroughput * direct.weight / direct.emitter.pdf : float3(0.0);
        context.continues = continues;
        context.nextValid = next.valid;
        context.nextPosition = next.position;
        context.nextNormal = next.geometricNormal;
        context.nextDirection = nextDirection;
        context.remaining = remaining;
        var pair = diffPair(loadVertexInputs(arguments, surface, previousVertices, hasPrevious, context.lookup.indices, direct.emitter.taps, direct.active));
        bwd_diff(getVertexRadiance)(pair, context, adjoint);
        scatterVertexGradients(arguments, surface, previousVertices, context, direct.emitter.taps, pair.d);
        previousPdf = bsdf.pdf;
        previousDelta = false;
        ++depth;
        if (!continues)
            break;
        hasPrevious = true;
        previousOrigin = origin;
        previousDirection = direction;
        previousVertices = surface.vertices;
        origin = nextOrigin;
        direction = nextDirection;
        surface = next;
    }
}
