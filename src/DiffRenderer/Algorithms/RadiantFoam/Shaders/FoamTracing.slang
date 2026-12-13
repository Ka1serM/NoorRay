#include "FoamTracing.h"

typealias Arguments = FoamTracing::Arguments;

static const float softplusSharpness = 10.0;
static const float transmittanceThreshold = 1e-4;
static const uint maxSegments = 1024;
static const uint noSite = 0xffffffff;

struct Ray {
    float3 origin;
    float3 direction;
    float start;
    float end;
};

struct Exit {
    uint neighbour;
    float distance;
};

struct Segment {
    Exit exit;
    float length;
    float density;
    float alpha;
    float3 color;
};

[Differentiable]
float getDensity(float raw) {
    const float sharp = softplusSharpness * raw;
    return (sharp > 20.0 ? sharp : log(1.0 + exp(sharp))) / softplusSharpness;
}

[Differentiable]
float getCrossing(no_diff float3 origin, no_diff float3 direction, float3 site, float3 neighbour) {
    const float3 normal = neighbour - site;
    return dot(0.5 * (site + neighbour) - origin, normal) / dot(direction, normal);
}

float3 load3(Ptr<float> values, uint index) { return float3(values[index * 3], values[index * 3 + 1], values[index * 3 + 2]); }

void add3(AtomicPtr<float> values, uint index, float3 value) {
    atomicAdd(values + index * 3, value.x);
    atomicAdd(values + index * 3 + 1, value.y);
    atomicAdd(values + index * 3 + 2, value.z);
}

Ray getRay(Arguments arguments, uint3 id) {
    const float2 ndc = (float2(id.xy) + 0.5) / float(arguments.viewSize) * 2.0 - 1.0;
    const float2 film = float2(ndc.x, -ndc.y) * arguments.tanHalfFov;
    const float3 eye = arguments.eyes[id.z].xyz;
    const float3 forward = normalize(-eye);
    const float3 right = normalize(cross(forward, float3(0.0, 1.0, 0.0)));
    const float3 up = cross(right, forward);
    Ray ray;
    ray.origin = eye;
    ray.direction = normalize(forward + right * film.x + up * film.y);
    const float3 inverse = 1.0 / ray.direction;
    const float3 low = (-arguments.boxSize - eye) * inverse;
    const float3 high = (arguments.boxSize - eye) * inverse;
    const float3 near = min(low, high);
    const float3 far = max(low, high);
    ray.start = max(max(max(near.x, near.y), near.z), 0.0);
    ray.end = min(min(far.x, far.y), far.z);
    return ray;
}

uint findStart(Arguments arguments, float3 point) {
    uint nearest = 0;
    float nearestDistance = 3.402823466e+38;
    for (uint site = 0; site < arguments.count; ++site) {
        const float3 offset = load3(arguments.sites.positions, site) - point;
        const float distance = dot(offset, offset);
        if (distance >= nearestDistance)
            continue;
        nearest = site;
        nearestDistance = distance;
    }
    return nearest;
}

Exit findExit(Arguments arguments, Ray ray, uint site, float3 position) {
    Exit exit = {noSite, ray.end};
    for (uint other = 0; other < arguments.count; ++other) {
        if (other == site)
            continue;
        const float3 neighbour = load3(arguments.sites.positions, other);
        const float3 normal = neighbour - position;
        const float facing = dot(ray.direction, normal);
        if (facing <= 0.0)
            continue;
        const float distance = dot(0.5 * (position + neighbour) - ray.origin, normal) / facing;
        if (distance >= exit.distance)
            continue;
        exit.neighbour = other;
        exit.distance = distance;
    }
    return exit;
}

Segment getSegment(Arguments arguments, Ray ray, uint site, float entry) {
    Segment segment;
    segment.exit = findExit(arguments, ray, site, load3(arguments.sites.positions, site));
    segment.length = max(segment.exit.distance - entry, 0.0);
    segment.density = getDensity(arguments.sites.densities[site]);
    segment.alpha = 1.0 - exp(-segment.density * segment.length);
    segment.color = load3(arguments.sites.colors, site);
    return segment;
}

float3 trace(Arguments arguments, Ray ray) {
    float3 color = float3(0.0);
    float transmittance = 1.0;
    if (ray.start < ray.end) {
        uint site = findStart(arguments, ray.origin + ray.start * ray.direction);
        float entry = ray.start;
        for (uint index = 0; index < maxSegments && transmittance > transmittanceThreshold; ++index) {
            const Segment segment = getSegment(arguments, ray, site, entry);
            color += transmittance * segment.alpha * segment.color;
            transmittance *= 1.0 - segment.alpha;
            if (segment.exit.neighbour == noSite)
                break;
            entry = max(segment.exit.distance, entry);
            site = segment.exit.neighbour;
        }
    }
    return color + transmittance * arguments.background.xyz;
}

void addCrossing(Arguments arguments, Ray ray, uint site, uint neighbour, float gradient) {
    var position = diffPair(load3(arguments.sites.positions, site));
    var neighbourPosition = diffPair(load3(arguments.sites.positions, neighbour));
    bwd_diff(getCrossing)(ray.origin, ray.direction, position, neighbourPosition, gradient);
    add3(arguments.gradients.positions, site, position.d);
    add3(arguments.gradients.positions, neighbour, neighbourPosition.d);
}

uint getPixel(Arguments arguments, uint3 id) {
    const uint2 tile = uint2(id.z % 2, id.z / 2) * arguments.viewSize;
    return (tile.y + id.y) * 2 * arguments.viewSize + tile.x + id.x;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void render(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (any(id.xy >= arguments.viewSize))
        return;
    const float3 color = trace(arguments, getRay(arguments, id));
    const uint pixel = getPixel(arguments, id);
    arguments.image[pixel * 3] = color.x;
    arguments.image[pixel * 3 + 1] = color.y;
    arguments.image[pixel * 3 + 2] = color.z;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clearGradients(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (id.x >= arguments.count)
        return;
    [ForceUnroll]
    for (uint axis = 0; axis < 3; ++axis) {
        atomicStore(arguments.gradients.positions + id.x * 3 + axis, 0.0);
        atomicStore(arguments.gradients.colors + id.x * 3 + axis, 0.0);
    }
    atomicStore(arguments.gradients.densities + id.x, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void backward(uint3 id : SV_DispatchThreadID) {
    const Arguments arguments = rootArguments<Arguments>();
    if (any(id.xy >= arguments.viewSize))
        return;
    const Ray ray = getRay(arguments, id);
    if (ray.start >= ray.end)
        return;
    const float3 color = trace(arguments, ray);
    const float3 gradient = load3(arguments.imageGradient, getPixel(arguments, id));
    float transmittance = 1.0;
    float3 accumulated = float3(0.0);
    uint site = findStart(arguments, ray.origin + ray.start * ray.direction);
    uint previous = noSite;
    float entry = ray.start;
    for (uint index = 0; index < maxSegments && transmittance > transmittanceThreshold; ++index) {
        const Segment segment = getSegment(arguments, ray, site, entry);
        const float weight = transmittance * segment.alpha;
        accumulated += weight * segment.color;
        add3(arguments.gradients.colors, site, weight * gradient);
        const float extinctionGradient = dot(gradient, transmittance * (1.0 - segment.alpha) * segment.color - (color - accumulated));
        var raw = diffPair(arguments.sites.densities[site]);
        bwd_diff(getDensity)(raw, extinctionGradient * segment.length);
        atomicAdd(arguments.gradients.densities + site, raw.d);
        const float lengthGradient = extinctionGradient * segment.density;
        if (segment.length > 0.0 && segment.exit.neighbour != noSite)
            addCrossing(arguments, ray, site, segment.exit.neighbour, lengthGradient);
        if (segment.length > 0.0 && previous != noSite)
            addCrossing(arguments, ray, previous, site, -lengthGradient);
        transmittance *= 1.0 - segment.alpha;
        if (segment.exit.neighbour == noSite)
            break;
        entry = max(segment.exit.distance, entry);
        previous = site;
        site = segment.exit.neighbour;
    }
}
