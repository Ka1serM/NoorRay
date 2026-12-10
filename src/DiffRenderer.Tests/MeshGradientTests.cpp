#include <array>
#include <cmath>
#include <format>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "DiffRenderer.Tests/Tests.h"
#include "DiffRenderer/Core/Image.h"
#include "DiffRenderer/Methods/Mesh/MeshRasterizer.h"
#include "DiffRenderer/Methods/Mesh/TextureAtlas.h"
#include "DiffRenderer/Methods/Mesh/TrainableLight.h"

namespace DiffRenderer::Tests {

using namespace NoorRHI;
using Methods::Vector3;

namespace {

constexpr std::uint32_t size = 64;
constexpr std::uint32_t lightSize = 64;
constexpr std::uint32_t textureResolution = 64;
constexpr int trials = 6;
constexpr float epsilon = 1e-3f;
constexpr double tolerance = 0.02;
constexpr float jumpThreshold = 1e-4f;
constexpr float targetAlpha = 0.5f;
constexpr float laplaceWeight = 0.05f;

struct Parameters {
    std::vector<float> positions;
    std::vector<float> materials;
};

//! The front composite and the sRGB image of one forward pass.
struct Frame {
    std::vector<float> image;
    std::vector<float4> composite;
};

Scenes::Camera makeCamera() {
    Scenes::Camera camera;
    camera.worldToCamera = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 3}}};
    camera.intrinsics = {70.0f, 70.0f, 32.0f, 32.0f};
    camera.width = size;
    camera.height = size;
    return camera;
}

//! A lumpy sphere with smooth materials, so that no two triangles are symmetric and every material term matters.
Methods::SurfaceMesh makeMesh() {
    Methods::SurfaceMesh mesh = Methods::makeIcosphere({}, 1.0f, 2);
    std::mt19937 random(3);
    std::uniform_real_distribution<float> lump(-0.04f, 0.04f);
    for (std::size_t vertex = 0; vertex < mesh.positions.size(); ++vertex) {
        const Vector3 position = mesh.positions[vertex];
        mesh.positions[vertex] = position * (1.0f + lump(random));
        mesh.colors[vertex] = position * 0.3f + Vector3{0.5f, 0.5f, 0.5f};
        mesh.materials[vertex] = {0.05f + 0.03f * position.x, 0.45f + 0.2f * position.y, 0.3f + 0.2f * position.z};
    }
    return mesh;
}

std::vector<float> getPositions(const Methods::SurfaceMesh& mesh) {
    std::vector<float> values;
    for (const Vector3 position : mesh.positions)
        values.insert(values.end(), {position.x, position.y, position.z});
    return values;
}

std::vector<float> getVertexMaterials(const Methods::SurfaceMesh& mesh) {
    std::vector<float> values;
    for (std::size_t vertex = 0; vertex < mesh.positions.size(); ++vertex) {
        const Vector3 kd = mesh.colors[vertex];
        const Vector3 ks = mesh.materials[vertex];
        values.insert(values.end(), {kd.x, kd.y, kd.z, ks.x, ks.y, ks.z});
    }
    return values;
}

//! A translucent kd and a bent normal map, so that the alpha and the tangent frame take part.
void varyTexels(std::vector<float>& texels) {
    std::mt19937 random(5);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (std::size_t texel = 0; texel < texels.size() / MeshRasterizing::texelChannels; ++texel) {
        float* value = texels.data() + texel * MeshRasterizing::texelChannels;
        value[MeshRasterizing::kdOffset + 3] = 0.4f + 0.4f * unit(random);
        value[MeshRasterizing::normalOffset] = 0.3f * (unit(random) - 0.5f);
        value[MeshRasterizing::normalOffset + 1] = 0.3f * (unit(random) - 0.5f);
    }
}

//! The absolute Laplacian of the second pass of nvdiffrec on the CPU, with the weight of the rasterizer.
double getLaplacian(const Methods::SurfaceMesh& mesh, const std::span<const float> positions, const float weight) {
    std::vector<double> terms(positions.size(), 0.0);
    std::vector<double> norms(mesh.positions.size(), 0.0);
    for (std::size_t corner = 0; corner < mesh.triangles.size(); corner += 3)
        for (std::size_t index = 0; index < 3; ++index) {
            const std::uint32_t vertex = mesh.triangles[corner + index];
            const std::uint32_t next = mesh.triangles[corner + (index + 1) % 3];
            const std::uint32_t last = mesh.triangles[corner + (index + 2) % 3];
            for (std::size_t axis = 0; axis < 3; ++axis)
                terms[vertex * 3 + axis] += static_cast<double>(positions[next * 3 + axis]) + static_cast<double>(positions[last * 3 + axis])
                                            - 2.0 * static_cast<double>(positions[vertex * 3 + axis]);
            norms[vertex] += 2.0;
        }
    double sum = 0.0;
    for (std::size_t index = 0; index < terms.size(); ++index) {
        const double term = terms[index] / std::max(norms[index / 3], 1.0);
        sum += term * term;
    }
    return static_cast<double>(weight) * sum;
}

class GradientCase {
public:
    Result open(Device& target, const bool textured) {
        device = &target;
        mesh = makeMesh();
        for (std::expected<void, Error> step :
             {rasterizer.open(target, std::size_t{size} * size, {0.2f, 0.3f, 0.4f}, true, 0.1f, 100.0f), light.open(target, lightSize)})
            if (Result opened = check(step); !opened)
                return opened;
        rasterizer.setLight(light.getLight());
        rasterizer.setRelativeLaplacian(false);
        std::vector<uint> rgba(std::size_t{size} * size, static_cast<uint>(targetAlpha * 255.0f + 0.5f) << 24);
        for (std::expected<void, Error> step : {targetBuffer.open(target, rgba.size()), targetBuffer.upload(rgba), rasterizer.upload(mesh)})
            if (Result result = check(step); !result)
                return result;
        rasterizer.setTarget(targetBuffer.getPtr());
        parameters.positions = getPositions(mesh);
        parameters.materials = getVertexMaterials(mesh);
        if (textured) {
            std::expected<Methods::TextureAtlas, std::string> atlas = Methods::unwrapMesh(mesh, textureResolution);
            if (!atlas)
                return std::unexpected(atlas.error());
            parameters.materials = bakeMeshMaterials(mesh, *atlas);
            varyTexels(parameters.materials);
            for (std::expected<void, Error> step : {rasterizer.setTexture(*atlas, parameters.materials), rasterizer.setLayers(2)})
                if (Result result = check(step); !result)
                    return result;
        }
        CommandList list(target);
        light.recordBuild(list);
        return submit(target, std::move(list));
    }

    std::expected<Frame, std::string> render(const Parameters& values) {
        if (Result uploaded = check(rasterizer.uploadParameters(values.positions, values.materials)); !uploaded)
            return std::unexpected(uploaded.error());
        Core::Image image(size, size);
        if (Result rendered = check(rasterizer.render(camera, image)); !rendered)
            return std::unexpected(rendered.error());
        Frame frame;
        frame.image.assign(image.getPixels().begin(), image.getPixels().end());
        frame.composite.resize(std::size_t{size} * size);
        if (Result downloaded = check(rasterizer.downloadComposite(frame.composite)); !downloaded)
            return std::unexpected(downloaded.error());
        return frame;
    }

    //! The gradients of the weighted image sum and of the terms that the weights switch on, at the parameters of the latest render.
    std::expected<Parameters, std::string> differentiate(const std::span<const float> imageWeights) {
        if (Result set = check(rasterizer.setImageGradient(imageWeights)); !set)
            return std::unexpected(set.error());
        CommandList list(*device);
        rasterizer.recordBackward(list);
        if (Result submitted = submit(*device, std::move(list)); !submitted)
            return std::unexpected(submitted.error());
        Parameters gradient{std::vector<float>(parameters.positions.size()), std::vector<float>(parameters.materials.size())};
        if (Result downloaded = check(rasterizer.downloadGradients(gradient.positions, gradient.materials)); !downloaded)
            return std::unexpected(downloaded.error());
        return gradient;
    }

    double getObjective(const Frame& frame, const std::span<const float> imageWeights, const std::span<const float> positions) const {
        double sum = 0.0;
        for (std::size_t index = 0; index < imageWeights.size(); ++index)
            sum += static_cast<double>(frame.image[index]) * static_cast<double>(imageWeights[index]);
        for (const float4 value : frame.composite) {
            const double difference = static_cast<double>(value.w) - static_cast<double>(targetAlpha);
            sum += static_cast<double>(weights.alpha) * difference * difference;
        }
        return sum + getLaplacian(mesh, positions, weights.laplace);
    }

    Methods::SurfaceMesh mesh;
    Methods::MeshRasterizer rasterizer;
    Parameters parameters;
    //! The coverage term counts every pixel, so only the material groups, which move no edge, switch it on.
    MeshRasterizing::Weights weights{};

private:
    Device* device = nullptr;
    Methods::TrainableLight light;
    Buffer<uint> targetBuffer;
    Scenes::Camera camera = makeCamera();
};

//! A jump shows as a second difference far above the curvature of a smooth pixel; a masked channel masks its whole pixel.
std::size_t maskJumps(std::vector<float>& weights, const Frame& high, const Frame& middle, const Frame& low) {
    std::size_t masked = 0;
    for (std::size_t pixel = 0; pixel < middle.composite.size(); ++pixel) {
        bool jumps = std::abs(high.composite[pixel].w - 2.0f * middle.composite[pixel].w + low.composite[pixel].w) > jumpThreshold;
        for (std::size_t index = pixel * 3; index < pixel * 3 + 3; ++index)
            jumps |= std::abs(high.image[index] - 2.0f * middle.image[index] + low.image[index]) > jumpThreshold;
        if (!jumps)
            continue;
        std::fill_n(weights.begin() + static_cast<std::ptrdiff_t>(pixel * 3), 3, 0.0f);
        ++masked;
    }
    return masked;
}

struct GroupCheck {
    std::string_view name;
    bool positions = false;
    MeshRasterizing::Weights weights{};
};

//! The derivative along random directions of one parameter group against central differences of the objective, without the pixels that jump.
std::expected<double, std::string> checkGroup(GradientCase& test, const GroupCheck& group, std::mt19937& random) {
    std::normal_distribution<float> normal;
    test.weights = group.weights;
    test.rasterizer.setRegularizers(1, group.weights);
    std::vector<float> weights(std::size_t{size} * size * 3);
    for (std::size_t index = 0; index < weights.size(); ++index)
        weights[index] = 1.0f + 0.5f * std::sin(static_cast<float>(index) * 0.013f);
    const std::expected<Frame, std::string> middle = test.render(test.parameters);
    if (!middle)
        return std::unexpected(middle.error());
    double error = 0.0;
    double scale = 0.0;
    std::size_t masked = 0;
    for (int trial = 0; trial < trials; ++trial) {
        Parameters high = test.parameters;
        Parameters low = test.parameters;
        std::vector<float>& highValues = group.positions ? high.positions : high.materials;
        std::vector<float>& lowValues = group.positions ? low.positions : low.materials;
        std::vector<float> direction(highValues.size());
        for (std::size_t index = 0; index < direction.size(); ++index) {
            direction[index] = normal(random);
            highValues[index] += epsilon * direction[index];
            lowValues[index] -= epsilon * direction[index];
        }
        const std::expected<Frame, std::string> highFrame = test.render(high);
        if (!highFrame)
            return std::unexpected(highFrame.error());
        const std::expected<Frame, std::string> lowFrame = test.render(low);
        if (!lowFrame)
            return std::unexpected(lowFrame.error());
        std::vector<float> smoothWeights = weights;
        masked += maskJumps(smoothWeights, *highFrame, *middle, *lowFrame);
        if (const std::expected<Frame, std::string> rendered = test.render(test.parameters); !rendered)
            return std::unexpected(rendered.error());
        const std::expected<Parameters, std::string> gradient = test.differentiate(smoothWeights);
        if (!gradient)
            return std::unexpected(gradient.error());
        const std::vector<float>& values = group.positions ? gradient->positions : gradient->materials;
        double analytic = 0.0;
        for (std::size_t index = 0; index < direction.size(); ++index)
            analytic += static_cast<double>(values[index]) * static_cast<double>(direction[index]);
        const double numeric = (test.getObjective(*highFrame, smoothWeights, high.positions) - test.getObjective(*lowFrame, smoothWeights, low.positions))
                               / (2.0 * static_cast<double>(epsilon));
        error += (analytic - numeric) * (analytic - numeric);
        scale += numeric * numeric;
    }
    const double share = static_cast<double>(masked) / (static_cast<double>(trials) * size * size);
    const double relative = std::sqrt(error / scale);
    std::println("{:<24} relative error {:.4f}, {:.2f} % of the pixels jump", group.name, relative, share * 100.0);
    return relative;
}

}

//! Compares the mesh rasterizer gradients of both passes, with two translucent layers and the Laplacian, against central differences.
Result testMeshGradients(Device& device) {
    constexpr float pixels = static_cast<float>(size * size);
    std::mt19937 random(11);
    std::string failures;
    for (const bool textured : {false, true}) {
        GradientCase test;
        if (Result opened = test.open(device, textured); !opened)
            return opened;
        const std::array<GroupCheck, 2> groups{{
            {textured ? "texture positions" : "vertex positions",
             true,
             {.laplace = textured ? laplaceWeight / static_cast<float>(test.rasterizer.getVertexCount() * 3) : 0.0f}},
            {textured ? "texels and coverage" : "vertex materials and coverage", false, {.alpha = 1.0f / pixels}},
        }};
        for (const GroupCheck& group : groups) {
            const std::expected<double, std::string> relative = checkGroup(test, group, random);
            if (!relative)
                return std::unexpected(relative.error());
            if (!(*relative < tolerance))
                failures += std::format("{} {:.4f} ", group.name, *relative);
        }
    }
    if (!failures.empty())
        return std::unexpected("the gradient differs from finite differences: " + failures);
    return {};
}

}
