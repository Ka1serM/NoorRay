#include "DiffRenderer/Algorithms/SurfelSplatting/Surfels.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace DiffRenderer::Algorithms {

namespace {

constexpr float sphereRadius = 0.8f;

struct Quaternion {
    float w;
    float x;
    float y;
    float z;
};

Quaternion multiply(const Quaternion& a, const Quaternion& b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

Quaternion getTangentFrame(const float normalX, const float normalY, const float normalZ, const float twist) {
    const Quaternion twisted{std::cos(twist * 0.5f), 0.0f, 0.0f, std::sin(twist * 0.5f)};
    const float axisLength = std::hypot(normalX, normalY);
    if (axisLength < 1e-6f)
        return normalZ > 0.0f ? twisted : multiply({0.0f, 1.0f, 0.0f, 0.0f}, twisted);
    const float angle = std::acos(std::clamp(normalZ, -1.0f, 1.0f));
    const float sine = std::sin(angle * 0.5f) / axisLength;
    return multiply({std::cos(angle * 0.5f), -normalY * sine, normalX * sine, 0.0f}, twisted);
}

}

Surfels makeSphereSurfels(const std::size_t count, Core::Random& random) {
    Surfels surfels(count);
    const float goldenAngle = std::numbers::pi_v<float> * (3.0f - std::sqrt(5.0f));
    for (std::size_t index = 0; index < count; ++index) {
        const float height = 1.0f - 2.0f * (static_cast<float>(index) + 0.5f) / static_cast<float>(count);
        const float ring = std::sqrt(1.0f - height * height);
        const float azimuth = goldenAngle * static_cast<float>(index);
        const float normal[3] = {ring * std::cos(azimuth), height, ring * std::sin(azimuth)};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            surfels.means[index * 3 + axis] = sphereRadius * normal[axis];
            surfels.colors[index * 3 + axis] = random.uniform(0.0f, 1.0f);
        }
        const Quaternion frame = getTangentFrame(normal[0], normal[1], normal[2], random.uniform(0.0f, 2.0f * std::numbers::pi_v<float>));
        surfels.quaternions[index * 4] = frame.w;
        surfels.quaternions[index * 4 + 1] = frame.x;
        surfels.quaternions[index * 4 + 2] = frame.y;
        surfels.quaternions[index * 4 + 3] = frame.z;
        surfels.scales[index * 2] = random.uniform(0.07f, 0.14f);
        surfels.scales[index * 2 + 1] = random.uniform(0.07f, 0.14f);
        surfels.opacities[index] = random.uniform(0.6f, 0.95f);
    }
    return surfels;
}

Surfels perturbSurfels(const Surfels& truth, Core::Random& random) {
    Surfels start = truth;
    for (float& value : start.means)
        value += random.uniform(-0.04f, 0.04f);
    for (float& value : start.quaternions)
        value += 0.08f * random.normal();
    for (float& value : start.scales)
        value *= random.uniform(0.8f, 1.25f);
    for (float& value : start.opacities)
        value = std::clamp(value + random.uniform(-0.15f, 0.15f), 0.05f, 0.99f);
    for (float& value : start.colors)
        value += random.uniform(-0.2f, 0.2f);
    return start;
}

void clampSurfels(Surfels& surfels) {
    for (float& value : surfels.scales)
        value = std::max(value, 1e-3f);
    for (float& value : surfels.opacities)
        value = std::clamp(value, 0.0f, 1.0f);
}

}
