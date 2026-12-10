#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <numeric>
#include <print>
#include <vector>

#include "DiffRenderer.Tests/Tests.h"
#include "DiffRenderer/Methods/PathTraced/MeshTracer.h"
#include "DiffRenderer/Training/Loss.h"

namespace DiffRenderer::Tests {

using namespace NoorRHI;
using Methods::Vector3;

namespace {

constexpr std::uint32_t size = 64;
constexpr std::uint32_t samples = 256;
constexpr std::uint32_t seed = 17;
constexpr std::uint32_t environmentWidth = 64;
constexpr std::uint32_t environmentHeight = 32;
constexpr float sphereRadius = 0.6f;
constexpr float wallDepth = 1.5f;
constexpr float wallHalf = 2.5f;
constexpr float targetGray = 0.3f;
constexpr Methods::TraceBudget budget{.continuous = samples, .primary = 256, .indirect = 512, .boundary = true};

struct Scene {
    Methods::SurfaceMesh mesh;
    std::vector<float> environment;
    std::size_t sphereVertices = 0;
};

Scenes::Camera makeCamera() {
    Scenes::Camera camera;
    camera.worldToCamera = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 3}}};
    camera.intrinsics = {75.0f, 75.0f, 32.0f, 32.0f};
    camera.width = size;
    camera.height = size;
    return camera;
}

//! A sphere in front of a wall that faces the camera; the sky lights the wall from above, so the sphere casts a shadow.
Scene makeScene() {
    Scene scene;
    scene.mesh = Methods::makeIcosphere({}, sphereRadius, 3);
    scene.sphereVertices = scene.mesh.getVertexCount();
    std::ranges::fill(scene.mesh.colors, Vector3{0.8f, 0.4f, 0.2f});
    std::ranges::fill(scene.mesh.materials, Vector3{0.0f, 0.4f, 0.0f});
    const auto first = static_cast<std::uint32_t>(scene.sphereVertices);
    for (const Vector3 corner : {Vector3{-wallHalf, -wallHalf, wallDepth}, Vector3{wallHalf, -wallHalf, wallDepth}, Vector3{wallHalf, wallHalf, wallDepth},
                                 Vector3{-wallHalf, wallHalf, wallDepth}}) {
        scene.mesh.positions.push_back(corner);
        scene.mesh.colors.push_back({0.6f, 0.6f, 0.6f});
        scene.mesh.materials.push_back({0.0f, 0.8f, 0.0f});
    }
    scene.mesh.triangles.insert(scene.mesh.triangles.end(), {first, first + 2, first + 1, first, first + 3, first + 2});
    scene.environment.resize(std::size_t{environmentWidth} * environmentHeight * 3);
    for (std::uint32_t row = 0; row < environmentHeight; ++row) {
        const float up = std::cos(3.14159265f * (static_cast<float>(row) + 0.5f) / static_cast<float>(environmentHeight));
        const float value = 0.2f + 3.8f * std::pow(std::max(up, 0.0f), 4.0f);
        std::fill_n(scene.environment.begin() + static_cast<std::ptrdiff_t>(std::size_t{row} * environmentWidth * 3), environmentWidth * 3, value);
    }
    return scene;
}

struct Fixture {
    Device* device = nullptr;
    Methods::MeshTracer tracer;
    Training::Loss loss;
    Buffer<uint> target;
    Scenes::Camera camera = makeCamera();
};

std::expected<double, std::string> evaluate(Fixture& fixture, const Scene& scene) {
    for (std::expected<void, Error> step :
         {fixture.tracer.upload(scene.mesh), fixture.tracer.setEnvironment(environmentWidth, environmentHeight, scene.environment)})
        if (Result result = check(step); !result)
            return std::unexpected(result.error());
    CommandList list(*fixture.device);
    if (Result recorded = check(fixture.tracer.recordForward(list, fixture.camera, seed, samples)); !recorded)
        return std::unexpected(recorded.error());
    fixture.loss.record(list, fixture.tracer.getImage(), fixture.target.getPtr(), fixture.tracer.getImageGradient(), size, size);
    fixture.loss.recordReadback(list);
    if (Result submitted = submit(*fixture.device, std::move(list)); !submitted)
        return std::unexpected(submitted.error());
    std::expected<double, Error> value = fixture.loss.read();
    if (!value)
        return std::unexpected(value.error().message);
    return *value;
}

struct Probe {
    const char* name;
    float step;
    double tolerance;
    std::function<void(Scene&, float)> move;
    std::function<double()> analytic;
};

}

Result testPathTracedMesh(Device& device) {
    Fixture fixture;
    fixture.device = &device;
    const std::vector<uint> gray(std::size_t{size} * size, 0xff000000u | 0x010101u * static_cast<uint>(std::lround(targetGray * 255.0f)));
    for (std::expected<void, Error> step :
         {fixture.tracer.open(device, std::size_t{size} * size, samples, {0.0f, 0.0f, 0.0f}), fixture.loss.open(device, size, size, Training::LossKind::L2),
          fixture.target.open(device, gray.size()), fixture.target.upload(gray)})
        if (Result result = check(step); !result)
            return result;
    const Scene base = makeScene();
    if (std::expected<double, std::string> value = evaluate(fixture, base); !value)
        return std::unexpected(value.error());
    if (Result prepared = check(fixture.tracer.prepareGuiding(fixture.camera, seed)); !prepared)
        return prepared;
    {
        CommandList list(device);
        if (Result recorded = check(fixture.tracer.recordForward(list, fixture.camera, seed, samples)); !recorded)
            return recorded;
        fixture.loss.record(list, fixture.tracer.getImage(), fixture.target.getPtr(), fixture.tracer.getImageGradient(), size, size);
        fixture.tracer.recordBackward(list, budget);
        fixture.loss.recordReadback(list);
        if (Result submitted = submit(device, std::move(list)); !submitted)
            return submitted;
        if (std::expected<double, Error> value = fixture.loss.read(); !value)
            return std::unexpected(value.error().message);
    }
    std::vector<float> positionGradient(base.mesh.getVertexCount() * 3);
    std::vector<float> materialGradient(base.mesh.getVertexCount() * ProjectiveTracing::materialChannels);
    std::vector<float> environmentGradient(base.environment.size());
    if (Result downloaded = check(fixture.tracer.downloadGradients(positionGradient, materialGradient, environmentGradient)); !downloaded)
        return downloaded;
    const auto sumChannel = [&](const std::vector<float>& values, const std::size_t stride, const std::size_t channel, const std::size_t count) {
        double sum = 0.0;
        for (std::size_t index = 0; index < count; ++index)
            sum += values[index * stride + channel];
        return sum;
    };
    const std::size_t vertices = base.mesh.getVertexCount();
    const Probe probes[] = {
        {"base colour (red, all vertices)", 0.02f, 0.05,
         [](Scene& scene, const float delta) {
             for (Vector3& color : scene.mesh.colors)
                 color.x += delta;
         },
         [&] { return sumChannel(materialGradient, ProjectiveTracing::materialChannels, 0, vertices); }},
        {"roughness (all vertices)", 0.02f, 0.1,
         [](Scene& scene, const float delta) {
             for (Vector3& shape : scene.mesh.materials)
                 shape.y += delta;
         },
         [&] { return sumChannel(materialGradient, ProjectiveTracing::materialChannels, 4, vertices); }},
        {"environment (all texels)", 0.05f, 0.05,
         [](Scene& scene, const float delta) {
             for (float& value : scene.environment)
                 value += delta;
         },
         [&] { return std::accumulate(environmentGradient.begin(), environmentGradient.end(), 0.0); }},
        {"sphere translation along x", 0.01f, 0.15,
         [&](Scene& scene, const float delta) {
             for (std::size_t vertex = 0; vertex < base.sphereVertices; ++vertex)
                 scene.mesh.positions[vertex].x += delta;
         },
         [&] { return sumChannel(positionGradient, 3, 0, base.sphereVertices); }},
        {"sphere translation along y (silhouette and shadow)", 0.01f, 0.15,
         [&](Scene& scene, const float delta) {
             for (std::size_t vertex = 0; vertex < base.sphereVertices; ++vertex)
                 scene.mesh.positions[vertex].y += delta;
         },
         [&] { return sumChannel(positionGradient, 3, 1, base.sphereVertices); }},
    };
    int failures = 0;
    for (const Probe& probe : probes) {
        Scene upper = base;
        Scene lower = base;
        probe.move(upper, probe.step);
        probe.move(lower, -probe.step);
        const std::expected<double, std::string> upperLoss = evaluate(fixture, upper);
        const std::expected<double, std::string> lowerLoss = evaluate(fixture, lower);
        if (!upperLoss || !lowerLoss)
            return std::unexpected(!upperLoss ? upperLoss.error() : lowerLoss.error());
        const double difference = (*upperLoss - *lowerLoss) / (2.0 * probe.step);
        const double analytic = probe.analytic();
        const double error = std::abs(analytic - difference) / std::max(std::abs(difference), 1e-6);
        std::println("{}: central difference {:.4e}, gradient {:.4e}, relative error {:.3f}", probe.name, difference, analytic, error);
        if (error > probe.tolerance)
            ++failures;
    }
    if (failures > 0)
        return std::unexpected(std::format("{} of the path traced gradients differ from the central differences", failures));
    return {};
}

}
