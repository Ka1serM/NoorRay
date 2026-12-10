#include "DiffRenderer/Algorithms/Rasterization/SoftRasterization.h"

#include <cmath>

namespace DiffRenderer::Algorithms {

namespace {

constexpr float learningRate = 0.01f;

const Description description{
    .id = "soft-rasterization",
    .name = "Soft rasterization",
    .representation = "a textured cube: 8 vertices, 12 triangles, a 64x64 texture",
    .parameters = "vertex positions",
    .discontinuities = "blurred coverage as in Soft Rasterizer: each triangle covers a pixel by a sigmoid of its signed squared distance to the edges "
                       "(sigma 1e-4 in NDC), and a softmax over the normalized inverse depth (gamma 1e-4) replaces the z-buffer, so the image is smooth "
                       "in the vertices; the target is rendered by the same soft model, so opaque edges are slightly transparent",
    .reference = "Liu et al. 2019, Soft Rasterizer",
};

double getMeanError(const std::vector<float>& values, const std::vector<float>& expected) {
    double sum = 0.0;
    for (std::size_t index = 0; index < values.size(); ++index)
        sum += std::abs(double{values[index]} - expected[index]);
    return sum / static_cast<double>(values.size());
}

}

const Description& SoftRasterization::getDescription() const {
    return description;
}

std::expected<void, NoorRHI::Error> SoftRasterization::open(NoorRHI::Device& device, const Settings& settings) {
    Core::Random random(settings.seed);
    positions = cube.perturb(random);
    gradients.assign(positions.size(), 0.0f);
    clip.resize(cube.getVertexCount());
    clipGradient.resize(cube.getVertexCount());
    if (std::expected<void, NoorRHI::Error> opened = rasterizer.open(device, cube); !opened)
        return opened;
    target = Core::Image(TexturedCube::width, TexturedCube::height);
    current = Core::Image(TexturedCube::width, TexturedCube::height);
    imageGradient.assign(target.getPixels().size(), 0.0f);
    optimizer.reset();
    optimizer.setLearningRate(learningRate * settings.learningRateScale);
    cube.project(cube.positions, clip);
    return rasterizer.render(clip, target.getPixels());
}

std::expected<Step, NoorRHI::Error> SoftRasterization::step() {
    cube.project(positions, clip);
    if (std::expected<void, NoorRHI::Error> rendered = rasterizer.render(clip, current.getPixels()); !rendered)
        return std::unexpected(std::move(rendered.error()));
    const double loss = Core::getL2Loss(current, target, imageGradient);
    if (std::expected<void, NoorRHI::Error> derived = rasterizer.backward(imageGradient, clipGradient); !derived)
        return std::unexpected(std::move(derived.error()));
    cube.pullBack(clipGradient, gradients);
    optimizer.step(positions, gradients);
    return Step{.loss = loss, .parameterError = getMeanError(positions, cube.positions)};
}

}
