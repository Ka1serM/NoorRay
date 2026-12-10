#include "DiffRenderer/Algorithms/SurfelSplatting/SurfelSplatter.h"

#include <algorithm>
#include <utility>

#include "SurfelRendering.slang.h"

namespace DiffRenderer::Algorithms {

using namespace NoorRHI;

namespace {

SurfelRendering::Parameters getPointers(const std::array<Buffer<float>, 5>& buffers) {
    return {buffers[0].getPtr(), buffers[1].getPtr(), buffers[2].getPtr(), buffers[3].getPtr(), buffers[4].getPtr()};
}

}

std::expected<void, Error> SurfelSplatter::open(Device& target, const std::size_t count, const SurfelCamera& camera, const SurfelRegularizers weights) {
    device = &target;
    const std::size_t pixels = std::size_t{camera.width} * camera.height;
    for (auto [pipeline, shader] : std::array<std::pair<ComputePipeline*, const Shader*>, 7>{{{&project, &SurfelRendering::projectSurfels},
                                                                                              {&sort, &SurfelRendering::sortSurfels},
                                                                                              {&composite, &SurfelRendering::composite},
                                                                                              {&surfaceNormals, &SurfelRendering::findSurfaceNormals},
                                                                                              {&depthGradients, &SurfelRendering::findDepthGradients},
                                                                                              {&compositeBackward, &SurfelRendering::compositeBackward},
                                                                                              {&projectBackward, &SurfelRendering::projectBackward}}})
        if (std::expected<void, Error> opened = pipeline->open(target, *shader); !opened)
            return opened;
    for (std::size_t group = 0; group < parameters.size(); ++group)
        for (std::expected<void, Error> step :
             {parameters[group].open(target, count * Surfels::groupSizes[group]), gradients[group].open(target, count * Surfels::groupSizes[group]),
              gradientReadbacks[group].open(target, count * Surfels::groupSizes[group])})
            if (!step)
                return step;
    for (std::expected<void, Error> step :
         {projected.open(target, count * SurfelRendering::projectedStride), order.open(target, count), image.open(target, pixels * 3),
          transmittance.open(target, pixels), contributors.open(target, pixels), moments.open(target, pixels), normalSums.open(target, pixels),
          surfaceNormalImage.open(target, pixels), normalLosses.open(target, pixels), depthGradientImage.open(target, pixels),
          imageGradient.open(target, pixels * 3), splatGradients.open(target, count * SurfelRendering::gradientStride), imageReadback.open(target, pixels * 3),
          momentReadback.open(target, pixels), normalLossReadback.open(target, pixels)})
        if (!step)
            return step;
    const float perPixel = 1.0f / static_cast<float>(pixels);
    arguments = {{camera.view[0], camera.view[1], camera.view[2]},
                 camera.intrinsics,
                 camera.background,
                 getPointers(parameters),
                 getPointers(gradients),
                 projected.getPtr(),
                 order.getPtr(),
                 image.getPtr(),
                 transmittance.getPtr(),
                 contributors.getPtr(),
                 moments.getPtr(),
                 normalSums.getPtr(),
                 surfaceNormalImage.getPtr(),
                 normalLosses.getPtr(),
                 depthGradientImage.getPtr(),
                 imageGradient.getPtr(),
                 splatGradients.getPtr(),
                 static_cast<uint>(count),
                 camera.width,
                 camera.height,
                 weights.distortion * perPixel,
                 weights.normal * perPixel};
    return {};
}

void SurfelSplatter::record(CommandList& list, const std::span<const Stage> stages) const {
    for (const Stage& stage : stages)
        list.dispatch(*stage.pipeline, stage.size, arguments);
}

std::expected<void, Error> SurfelSplatter::submit(CommandList&& list) {
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device->wait(*token);
}

std::expected<double, Error> SurfelSplatter::render(const Surfels& surfels, const std::span<float> result) {
    CommandList list(*device);
    for (std::size_t group = 0; group < parameters.size(); ++group)
        list.upload(parameters[group], std::span<const float>(*surfels.getGroups()[group]));
    const DispatchSize perSurfel{arguments.count};
    const DispatchSize perPixel{arguments.width, arguments.height};
    const std::array<Stage, 4> stages{{{&project, perSurfel}, {&sort, perSurfel}, {&composite, perPixel}, {&surfaceNormals, perPixel}}};
    record(list, stages);
    list.download(image, imageReadback);
    list.download(moments, momentReadback);
    list.download(normalLosses, normalLossReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::expected<std::span<const float>, Error> values = imageReadback.read();
    if (!values)
        return std::unexpected(std::move(values.error()));
    std::ranges::copy(*values, result.begin());
    std::expected<std::span<const float4>, Error> pixelMoments = momentReadback.read();
    if (!pixelMoments)
        return std::unexpected(std::move(pixelMoments.error()));
    std::expected<std::span<const float>, Error> pixelNormalLosses = normalLossReadback.read();
    if (!pixelNormalLosses)
        return std::unexpected(std::move(pixelNormalLosses.error()));
    double regularization = 0.0;
    for (std::size_t pixel = 0; pixel < pixelMoments->size(); ++pixel)
        regularization += double{arguments.distortionWeight} * (*pixelMoments)[pixel].w + (*pixelNormalLosses)[pixel];
    return regularization;
}

std::expected<void, Error> SurfelSplatter::backward(const std::span<const float> gradient, Surfels& result) {
    CommandList list(*device);
    list.upload(imageGradient, gradient);
    const std::array<Stage, 3> stages{{{&depthGradients, {arguments.width, arguments.height}},
                                       {&compositeBackward, {arguments.width, arguments.height}},
                                       {&projectBackward, {arguments.count}}}};
    record(list, stages);
    for (std::size_t group = 0; group < gradients.size(); ++group)
        list.download(gradients[group], gradientReadbacks[group]);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    for (std::size_t group = 0; group < gradients.size(); ++group) {
        std::expected<std::span<const float>, Error> values = gradientReadbacks[group].read();
        if (!values)
            return std::unexpected(std::move(values.error()));
        std::ranges::copy(*values, result.getGroups()[group]->begin());
    }
    return {};
}

}
