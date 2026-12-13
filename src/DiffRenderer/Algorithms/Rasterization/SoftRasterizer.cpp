#include "DiffRenderer/Algorithms/Rasterization/SoftRasterizer.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>

#include "SoftRasterizing.slang.h"

namespace DiffRenderer::Algorithms {

using namespace NoorRHI;

namespace {

constexpr float sigma = 1e-4f;
constexpr float gamma = 1e-4f;
constexpr float epsilon = 1e-3f;
constexpr float cubeNear = 0.5f;
constexpr float cubeFar = 10.0f;

}

std::expected<void, Error> SoftRasterizer::open(Device& target, const TexturedCube& cube) {
    if (cube.getVertexCount() != SoftRasterizing::vertexCount || cube.triangles.size() != std::size_t{3} * SoftRasterizing::triangleCount)
        return fail(ErrorCode::InvalidArgument, "the soft rasterizer is compiled for the 8 vertices and 12 triangles of the cube");
    device = &target;
    const std::size_t pixels = std::size_t{TexturedCube::width} * TexturedCube::height;
    for (auto [pipeline, shader] : std::array<std::pair<ComputePipeline*, const Shader*>, 3>{{{&renderPipeline, &SoftRasterizing::render},
                                                                                              {&clearPipeline, &SoftRasterizing::clearGradients},
                                                                                              {&backwardPipeline, &SoftRasterizing::backward}}})
        if (std::expected<void, Error> opened = pipeline->open(target, *shader); !opened)
            return opened;
    for (std::expected<void, Error> step :
         {positions.open(target, SoftRasterizing::vertexCount), triangles.open(target, cube.triangles.size()), uvs.open(target, cube.uvs.size()),
          uvTriangles.open(target, cube.uvTriangles.size()), texture.open(target, cube.texture.size()), image.open(target, pixels * 3),
          imageGradient.open(target, pixels * 3), positionGradient.open(target, SoftRasterizing::vertexCount * 4), imageReadback.open(target, pixels * 3),
          positionReadback.open(target, SoftRasterizing::vertexCount * 4)})
        if (!step)
            return step;
    for (std::expected<void, Error> step :
         {triangles.upload(cube.triangles), uvs.upload(cube.uvs), uvTriangles.upload(cube.uvTriangles), texture.upload(cube.texture)})
        if (!step)
            return step;
    arguments = {.background = cube.background,
                 .positions = positions.getPtr(),
                 .triangles = triangles.getPtr(),
                 .uvs = uvs.getPtr(),
                 .uvTriangles = uvTriangles.getPtr(),
                 .texture = texture.getPtr(),
                 .image = image.getPtr(),
                 .imageGradient = imageGradient.getPtr(),
                 .positionGradient = positionGradient.getPtr(),
                 .width = TexturedCube::width,
                 .height = TexturedCube::height,
                 .textureWidth = TexturedCube::textureWidth,
                 .textureHeight = TexturedCube::textureHeight,
                 .sigma = sigma,
                 .gamma = gamma,
                 .epsilon = epsilon,
                 .nearDepth = cubeNear,
                 .farDepth = cubeFar};
    return {};
}

std::expected<void, Error> SoftRasterizer::submit(CommandList&& list) {
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device->wait(*token);
}

std::expected<void, Error> SoftRasterizer::render(const std::span<const float4> clip, const std::span<float> result) {
    CommandList list(*device);
    list.upload(positions, clip);
    list.dispatch(renderPipeline, {arguments.width, arguments.height}, arguments);
    list.download(image, imageReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    std::expected<std::span<const float>, Error> values = imageReadback.read();
    if (!values)
        return std::unexpected(std::move(values.error()));
    std::ranges::copy(*values, result.begin());
    return {};
}

std::expected<void, Error> SoftRasterizer::backward(const std::span<const float> gradient, const std::span<float4> clipGradient) {
    CommandList list(*device);
    list.upload(imageGradient, gradient);
    list.dispatch(clearPipeline, {SoftRasterizing::vertexCount * 4}, arguments);
    list.dispatch(backwardPipeline, {arguments.width, arguments.height}, arguments);
    list.download(positionGradient, positionReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    std::expected<std::span<const Atomic<float>>, Error> values = positionReadback.read();
    if (!values)
        return std::unexpected(std::move(values.error()));
    std::memcpy(clipGradient.data(), values->data(), clipGradient.size_bytes());
    return {};
}

}
