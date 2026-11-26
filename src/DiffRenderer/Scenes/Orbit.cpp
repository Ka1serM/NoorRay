#include "DiffRenderer/Scenes/Orbit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

#include "DiffRenderer/Scenes/Loading.h"

namespace DiffRenderer::Scenes {

namespace {

constexpr double minAxisSpread = 1e-6;

Vector3 toVector(const NoorRHI::float3 value) {
    return {value.x, value.y, value.z};
}

Vector3 add(const Vector3& a, const Vector3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Vector3 subtract(const Vector3& a, const Vector3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Vector3 scale(const Vector3& value, const double factor) {
    return {value[0] * factor, value[1] * factor, value[2] * factor};
}

double dot(const Vector3& a, const Vector3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double length(const Vector3& value) {
    return std::sqrt(dot(value, value));
}

Vector3 normalize(const Vector3& value) {
    return scale(value, 1.0 / length(value));
}

Vector3 cross(const Vector3& a, const Vector3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vector3 getHorizontal(const Vector3& value, const Vector3& up) {
    return subtract(value, scale(up, dot(value, up)));
}

Vector3 getUp(const Camera& camera) {
    const NoorRHI::float4 down = camera.worldToCamera[1];
    return {-down.x, -down.y, -down.z};
}

//! The least-squares solution of sum (I - a a^T) x = sum (I - a a^T) p over the optical axes a through the camera positions p.
std::expected<Vector3, std::string> getFocus(const std::vector<View>& views) {
    std::array<Vector3, 3> rows{};
    Vector3 right{};
    for (const View& view : views) {
        const NoorRHI::float4 forward = view.camera.worldToCamera[2];
        const Vector3 axis = normalize({forward.x, forward.y, forward.z});
        const Vector3 position = toVector(view.camera.getPosition());
        for (std::size_t row = 0; row < 3; ++row) {
            rows[row] = subtract(rows[row], scale(axis, axis[row]));
            rows[row][row] += 1.0;
            right[row] += position[row] - axis[row] * dot(axis, position);
        }
    }
    const double determinant = dot(rows[0], cross(rows[1], rows[2]));
    const double count = static_cast<double>(views.size());
    if (!(determinant > minAxisSpread * count * count * count))
        return std::unexpected("the optical axes of the train cameras are parallel and meet nowhere");
    return scale(add(add(scale(cross(rows[1], rows[2]), right[0]), scale(cross(rows[2], rows[0]), right[1])), scale(cross(rows[0], rows[1]), right[2])),
                 1.0 / determinant);
}

double getFieldArea(const Camera& camera) {
    return static_cast<double>(camera.width) * camera.height / (double{camera.intrinsics.x} * camera.intrinsics.y);
}

Camera makeIntrinsics(const Camera& widest, const std::uint32_t maxSize) {
    const double factor = std::min(1.0, static_cast<double>(maxSize) / std::max(widest.width, widest.height));
    const auto width = static_cast<std::uint32_t>(std::lround(widest.width * factor));
    const auto height = static_cast<std::uint32_t>(std::lround(widest.height * factor));
    const float scaleX = static_cast<float>(width) / static_cast<float>(widest.width);
    const float scaleY = static_cast<float>(height) / static_cast<float>(widest.height);
    return Camera{
        .intrinsics = {widest.intrinsics.x * scaleX, widest.intrinsics.y * scaleY, 0.5f * static_cast<float>(width), 0.5f * static_cast<float>(height)},
        .width = width,
        .height = height};
}

Camera lookAt(Camera camera, const Vector3& eye, const Vector3& target, const Vector3& up) {
    const Vector3 forward = normalize(subtract(target, eye));
    const Vector3 right = normalize(cross(forward, up));
    const std::array<Vector3, 3> rows{right, cross(forward, right), forward};
    for (std::size_t row = 0; row < rows.size(); ++row)
        camera.worldToCamera[row] = {static_cast<float>(rows[row][0]), static_cast<float>(rows[row][1]), static_cast<float>(rows[row][2]),
                                     static_cast<float>(-dot(rows[row], eye))};
    return camera;
}

}

std::expected<std::vector<Camera>, std::string> makeOrbit(const Dataset& dataset, const std::uint32_t count, const std::uint32_t maxSize) {
    if (dataset.train.empty())
        return std::unexpected("the orbit needs train views");
    const std::expected<Vector3, std::string> focus = getFocus(dataset.train);
    if (!focus)
        return std::unexpected(focus.error());
    Vector3 upSum{};
    for (const View& view : dataset.train)
        upSum = add(upSum, getUp(view.camera));
    if (!(length(upSum) > 0.0))
        return std::unexpected("the up vectors of the train cameras cancel out");
    const Vector3 up = normalize(upSum);
    double heightSum = 0.0;
    double radiusSum = 0.0;
    for (const View& view : dataset.train) {
        const Vector3 position = toVector(view.camera.getPosition());
        heightSum += dot(position, up);
        radiusSum += length(getHorizontal(subtract(position, *focus), up));
    }
    const Vector3 start = getHorizontal(subtract(toVector(dataset.train.front().camera.getPosition()), *focus), up);
    if (!(length(start) > 0.0))
        return std::unexpected("the first train camera is on the up axis through the focus");
    const double views = static_cast<double>(dataset.train.size());
    const Vector3 center = add(getHorizontal(*focus, up), scale(up, heightSum / views));
    const Vector3 first = normalize(start);
    const Vector3 second = cross(up, first);
    const auto widest = std::ranges::max_element(dataset.train, {}, [](const View& view) { return getFieldArea(view.camera); });
    const Camera intrinsics = makeIntrinsics(widest->camera, maxSize);
    std::vector<Camera> cameras;
    cameras.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        const double angle = 2.0 * std::numbers::pi * index / count;
        const Vector3 direction = add(scale(first, std::cos(angle)), scale(second, std::sin(angle)));
        cameras.push_back(lookAt(intrinsics, add(center, scale(direction, radiusSum / views)), *focus, up));
    }
    return cameras;
}

}
