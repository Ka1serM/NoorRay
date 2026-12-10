#pragma once

#include "ProjectiveTracing.h"

typealias Arguments = ProjectiveTracing::Arguments;

static const float pi = 3.14159265358979;
static const float invPi = 0.318309886183791;
//! dr::Epsilon<float> of Dr.Jit, 2^-24.
static const float floatEpsilon = 5.9604644775390625e-8;
static const float rayEpsilon = floatEpsilon * 1500.0;
static const float shadowEpsilon = rayEpsilon * 10.0;
static const float farClip = 1e4;
static const float noLimit = 1e30;
static const uint invalidIndex = 0xffffffffu;

struct Random {
    uint state;

    __init(uint a, uint b, uint c) {
        state = hash(a ^ hash(b ^ hash(c)));
    }

    static uint hash(uint value) {
        const uint state = value * 747796405u + 2891336453u;
        const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }

    [mutating]
    float next() {
        state = hash(state);
        return float(state >> 8) * (1.0 / 16777216.0);
    }

    [mutating]
    float2 next2() {
        const float first = next();
        return float2(first, next());
    }
}

struct Frame : IDifferentiable {
    float3 s;
    float3 t;
    float3 n;

    [Differentiable]
    float3 toLocal(float3 value) {
        return float3(dot(value, s), dot(value, t), dot(value, n));
    }

    [Differentiable]
    float3 toWorld(float3 value) {
        return s * value.x + t * value.y + n * value.z;
    }
}

[Differentiable]
Frame makeFrame(float3 n) {
    const float sign = n.z >= 0.0 ? 1.0 : -1.0;
    const float a = -1.0 / (sign + n.z);
    const float b = n.x * n.y * a;
    Frame frame;
    frame.s = float3(n.x * n.x * a * sign + 1.0, b * sign, -n.x * sign);
    frame.t = float3(b, sign + n.y * n.y * a, -n.y);
    frame.n = n;
    return frame;
}

[Differentiable]
float unitAngle(float3 a, float3 b) {
    if (dot(a, b) < 0.0)
        return pi - 2.0 * asin(min(length(a + b) * 0.5, 1.0));
    return 2.0 * asin(min(length(a - b) * 0.5, 1.0));
}

float maxComponent(float3 value) {
    return max(value.x, max(value.y, value.z));
}

float meanComponent(float3 value) {
    return (value.x + value.y + value.z) / 3.0;
}

float luminance(float3 value) {
    return 0.212671 * value.x + 0.715160 * value.y + 0.072169 * value.z;
}

float2 squareToDiskConcentric(float2 sample) {
    const float x = 2.0 * sample.x - 1.0;
    const float y = 2.0 * sample.y - 1.0;
    const bool zero = x == 0.0 && y == 0.0;
    const bool steep = abs(x) < abs(y);
    const float radius = steep ? y : x;
    const float other = steep ? x : y;
    float phi = zero ? 0.0 : 0.25 * pi * other / radius;
    if (steep)
        phi = 0.5 * pi - phi;
    if (zero)
        phi = 0.0;
    return radius * float2(cos(phi), sin(phi));
}

float3 squareToCosineHemisphere(float2 sample) {
    const float2 disk = squareToDiskConcentric(sample);
    return float3(disk, sqrt(max(1.0 - dot(disk, disk), 0.0)));
}

float3 squareToUniformSphere(float2 sample) {
    const float z = 1.0 - 2.0 * sample.y;
    const float radius = sqrt(max(1.0 - z * z, 0.0));
    const float phi = 2.0 * pi * sample.x;
    return float3(radius * cos(phi), radius * sin(phi), z);
}

float2 uniformSphereToSquare(float3 direction) {
    const float phi = atan2(direction.y, direction.x) * (0.5 * invPi);
    return float2(phi < 0.0 ? phi + 1.0 : phi, (1.0 - direction.z) * 0.5);
}

float2 squareToUniformTriangle(float2 sample) {
    const float t = sqrt(max(1.0 - sample.x, 0.0));
    return float2(1.0 - t, t * sample.y);
}

float powerHeuristic(float a, float b) {
    const float weight = a * a / (a * a + b * b);
    return isfinite(weight) ? weight : 0.0;
}

uint findInterval(Ptr<float> values, uint size, float value) {
    uint low = 0;
    uint high = size - 1;
    while (low + 1 < high) {
        const uint middle = (low + high) / 2;
        if (values[middle] <= value)
            low = middle;
        else
            high = middle;
    }
    return low;
}

uint findBin(Ptr<float> cdf, uint size, float value) {
    uint low = 0;
    uint high = size - 1;
    while (low < high) {
        const uint middle = (low + high) / 2;
        if (cdf[middle] > value)
            high = middle;
        else
            low = middle + 1;
    }
    return low;
}

float3 loadFloat3(Ptr<float> values, uint index) {
    return float3(values[3 * index], values[3 * index + 1], values[3 * index + 2]);
}

void storeFloat3(Ptr<float> values, uint index, float3 value) {
    values[3 * index] = value.x;
    values[3 * index + 1] = value.y;
    values[3 * index + 2] = value.z;
}

void addFloat3(AtomicPtr<float> values, uint index, float3 value) {
    for (uint channel = 0; channel < 3; ++channel)
        if (value[channel] != 0.0 && isfinite(value[channel]))
            atomicAdd(values + 3 * index + channel, value[channel]);
}

uint3 loadTriangle(Arguments arguments, uint triangle) {
    return uint3(arguments.triangles[3 * triangle], arguments.triangles[3 * triangle + 1], arguments.triangles[3 * triangle + 2]);
}

float3 loadPosition(Arguments arguments, uint vertex) {
    return loadFloat3(arguments.positions, vertex);
}

float3 getFaceNormal(Arguments arguments, uint triangle) {
    const uint3 vertices = loadTriangle(arguments, triangle);
    const float3 p0 = loadPosition(arguments, vertices.x);
    return normalize(cross(loadPosition(arguments, vertices.y) - p0, loadPosition(arguments, vertices.z) - p0));
}

uint getEdgeVertex(Arguments arguments, uint edge, uint offset) {
    return arguments.triangles[3 * (edge / 3) + (edge % 3 + offset) % 3];
}

float3 offsetPosition(float3 position, float3 normal, float3 direction) {
    const float magnitude = (1.0 + maxComponent(abs(position))) * rayEpsilon;
    return position + normal * (dot(normal, direction) >= 0.0 ? magnitude : -magnitude);
}

struct Hit {
    bool valid;
    uint triangle;
    float2 barycentrics;
    float t;
}

Hit traceScene(Arguments arguments, float3 origin, float3 direction, float tMin, float tMax) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;
    RayHit rayHit;
    Hit hit;
    hit.valid = traceRayInline(arguments.scene, RAY_FLAG_NONE, 0xff, ray, rayHit);
    hit.triangle = rayHit.primitiveIndex;
    hit.barycentrics = rayHit.barycentrics;
    hit.t = rayHit.t;
    return hit;
}

bool isOccluded(Arguments arguments, float3 origin, float3 direction, float tMax) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = tMax;
    RayHit rayHit;
    return traceRayInline(arguments.scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff, ray, rayHit);
}

[Differentiable]
float3 worldToCamera(no_diff Arguments arguments, float3 position) {
    return float3(dot(arguments.rows[0].xyz, position) + arguments.rows[0].w, dot(arguments.rows[1].xyz, position) + arguments.rows[1].w,
                  dot(arguments.rows[2].xyz, position) + arguments.rows[2].w);
}

float3 cameraToWorldDirection(Arguments arguments, float3 direction) {
    return arguments.rows[0].xyz * direction.x + arguments.rows[1].xyz * direction.y + arguments.rows[2].xyz * direction.z;
}

struct CameraRay {
    float3 origin;
    float3 direction;
    float tMax;
}

CameraRay makeCameraRay(Arguments arguments, float2 film) {
    const float3 local = normalize(float3((film - arguments.intrinsics.zw) / arguments.intrinsics.xy, 1.0));
    CameraRay ray;
    ray.direction = cameraToWorldDirection(arguments, local);
    ray.origin = arguments.origin.xyz + ray.direction * (arguments.nearClip / local.z);
    ray.tMax = (farClip - arguments.nearClip) / local.z;
    return ray;
}

struct Projection {
    bool valid;
    float2 pixel;
}

[Differentiable]
float2 projectToFilm(no_diff Arguments arguments, float3 position) {
    const float3 local = worldToCamera(arguments, position);
    return arguments.intrinsics.xy * local.xy / local.z + arguments.intrinsics.zw;
}

Projection projectToPixel(Arguments arguments, float3 position) {
    const float3 local = worldToCamera(arguments, position);
    Projection projection;
    projection.pixel = arguments.intrinsics.xy * local.xy / local.z + arguments.intrinsics.zw;
    projection.valid = local.z > arguments.nearClip && local.z < farClip && all(projection.pixel >= 0.0) && projection.pixel.x < float(arguments.width)
                       && projection.pixel.y < float(arguments.height);
    return projection;
}

uint getPixelIndex(Arguments arguments, float2 pixel) {
    return min(uint(pixel.y), arguments.height - 1) * arguments.width + min(uint(pixel.x), arguments.width - 1);
}

struct SensorConnection {
    bool valid;
    float2 pixel;
    float3 direction;
    float distance;
    float weight;
}

SensorConnection connectToSensor(Arguments arguments, float3 position) {
    const Projection projection = projectToPixel(arguments, position);
    const float3 toCamera = arguments.origin.xyz - position;
    SensorConnection connection;
    connection.distance = length(toCamera);
    connection.direction = toCamera / connection.distance;
    connection.pixel = projection.pixel;
    const float cosine = worldToCamera(arguments, position).z / connection.distance;
    connection.valid = projection.valid && cosine > 0.0;
    connection.weight = connection.valid ? arguments.intrinsics.x * arguments.intrinsics.y / (cosine * cosine * cosine * connection.distance * connection.distance) : 0.0;
    return connection;
}

float3 getBackground(Arguments arguments) {
    return arguments.background.xyz;
}

float3 loadEnvironmentTexel(Arguments arguments, uint x, uint y) {
    return loadFloat3(arguments.environment, y * arguments.environmentWidth + x);
}

float getEnvironmentWeight(Arguments arguments, uint x, uint y) {
    const float theta = float(y) * pi / float(arguments.environmentHeight - 1);
    return luminance(loadEnvironmentTexel(arguments, x % arguments.environmentWidth, y)) * sin(theta);
}

struct EnvironmentTaps {
    uint4 texels;
    float4 weights;
}

EnvironmentTaps getEnvironmentTaps(Arguments arguments, float2 uv) {
    const float width = float(arguments.environmentWidth);
    const float u = uv.x - floor(uv.x);
    const float v = clamp(uv.y, 0.0, 1.0);
    const float2 position = float2(u * width - 0.5, v * float(arguments.environmentHeight - 1));
    const float2 base = floor(position);
    const float2 fraction = position - base;
    const int x0 = int(base.x);
    const uint left = uint(x0 < 0 ? x0 + int(arguments.environmentWidth) : x0) % arguments.environmentWidth;
    const uint right = (left + 1) % arguments.environmentWidth;
    const uint top = min(uint(max(base.y, 0.0)), arguments.environmentHeight - 1);
    const uint bottom = min(top + 1, arguments.environmentHeight - 1);
    EnvironmentTaps taps;
    taps.texels = uint4(top * arguments.environmentWidth + left, top * arguments.environmentWidth + right, bottom * arguments.environmentWidth + left,
                        bottom * arguments.environmentWidth + right);
    taps.weights = float4((1.0 - fraction.x) * (1.0 - fraction.y), fraction.x * (1.0 - fraction.y), (1.0 - fraction.x) * fraction.y, fraction.x * fraction.y);
    return taps;
}

float3 evaluateTaps(Arguments arguments, EnvironmentTaps taps) {
    float3 sum = float3(0.0);
    for (uint tap = 0; tap < 4; ++tap)
        sum += taps.weights[tap] * loadFloat3(arguments.environment, taps.texels[tap]);
    return sum;
}

float2 directionToUv(float3 direction) {
    return float2(atan2(direction.x, -direction.z) * (0.5 * invPi), acos(clamp(direction.y, -1.0, 1.0)) * invPi);
}

float3 uvToDirection(float2 uv) {
    const float theta = uv.y * pi;
    const float phi = uv.x * 2.0 * pi;
    return float3(sin(phi) * sin(theta), cos(theta), -cos(phi) * sin(theta));
}

float getEnvironmentTotal(Arguments arguments) {
    return arguments.environmentMarginal[arguments.environmentHeight - 1];
}

float getEnvironmentUvDensity(Arguments arguments, float2 uv) {
    const float total = getEnvironmentTotal(arguments);
    if (total <= 0.0)
        return 0.0;
    const float2 position = float2(uv.x * float(arguments.environmentWidth), uv.y * float(arguments.environmentHeight - 1));
    const uint x = min(uint(max(position.x, 0.0)), arguments.environmentWidth - 1);
    const uint y = min(uint(max(position.y, 0.0)), arguments.environmentHeight - 2);
    const float2 fraction = clamp(position - float2(x, y), 0.0, 1.0);
    const float top = lerp(getEnvironmentWeight(arguments, x, y), getEnvironmentWeight(arguments, x + 1, y), fraction.x);
    const float bottom = lerp(getEnvironmentWeight(arguments, x, y + 1), getEnvironmentWeight(arguments, x + 1, y + 1), fraction.x);
    return lerp(top, bottom, fraction.y) / total;
}

float getEnvironmentPdf(Arguments arguments, float3 direction) {
    float2 uv = directionToUv(direction);
    uv.x -= 0.5 / float(arguments.environmentWidth);
    uv -= floor(uv);
    const float inverseSine = rsqrt(max(direction.x * direction.x + direction.z * direction.z, floatEpsilon * floatEpsilon));
    return getEnvironmentUvDensity(arguments, uv) * inverseSine / (2.0 * pi * pi);
}

float solveLinearDensity(float start, float end, float mass) {
    const float root = sqrt(max(start * start + 2.0 * (end - start) * mass, 0.0));
    const float denominator = start + root;
    return denominator > 0.0 ? clamp(2.0 * mass / denominator, 0.0, 1.0) : 0.0;
}

float getRowCdf(Arguments arguments, uint row, uint column) {
    return arguments.environmentRows[row * (arguments.environmentWidth + 1) + column];
}

struct EnvironmentSample {
    bool valid;
    float3 direction;
    float pdf;
    EnvironmentTaps taps;
    float3 radiance;
}

EnvironmentSample sampleEnvironment(Arguments arguments, float2 sample) {
    EnvironmentSample result = {};
    const float total = getEnvironmentTotal(arguments);
    if (total <= 0.0)
        return result;
    const uint rows = arguments.environmentHeight;
    const uint columns = arguments.environmentWidth;
    const float target = sample.x * total;
    const uint row = findInterval(arguments.environmentMarginal, rows, target);
    const float rowStart = arguments.environmentRowIntegrals[row];
    const float rowEnd = arguments.environmentRowIntegrals[row + 1];
    const float t = solveLinearDensity(rowStart, rowEnd, (target - arguments.environmentMarginal[row]) * float(rows - 1));
    const float conditionalTotal = lerp(getRowCdf(arguments, row, columns), getRowCdf(arguments, row + 1, columns), t);
    const float targetU = sample.y * conditionalTotal;
    uint low = 0;
    uint high = columns;
    while (low + 1 < high) {
        const uint middle = (low + high) / 2;
        if (lerp(getRowCdf(arguments, row, middle), getRowCdf(arguments, row + 1, middle), t) <= targetU)
            low = middle;
        else
            high = middle;
    }
    const float start = lerp(getEnvironmentWeight(arguments, low, row), getEnvironmentWeight(arguments, low, row + 1), t);
    const float end = lerp(getEnvironmentWeight(arguments, low + 1, row), getEnvironmentWeight(arguments, low + 1, row + 1), t);
    const float cdfStart = lerp(getRowCdf(arguments, row, low), getRowCdf(arguments, row + 1, low), t);
    const float s = solveLinearDensity(start, end, (targetU - cdfStart) * float(columns));
    float2 uv = float2((float(low) + s) / float(columns), (float(row) + t) / float(rows - 1));
    const float density = getEnvironmentUvDensity(arguments, uv);
    uv.x += 0.5 / float(columns);
    const float sine = max(sin(uv.y * pi), floatEpsilon);
    result.pdf = density / (sine * 2.0 * pi * pi);
    result.valid = result.pdf > 0.0;
    result.direction = uvToDirection(uv);
    result.taps = getEnvironmentTaps(arguments, uv);
    result.radiance = evaluateTaps(arguments, result.taps);
    return result;
}

float3 evaluateEnvironment(Arguments arguments, float3 direction) {
    return evaluateTaps(arguments, getEnvironmentTaps(arguments, directionToUv(direction)));
}
