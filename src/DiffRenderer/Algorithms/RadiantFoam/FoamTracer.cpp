#include "DiffRenderer/Algorithms/RadiantFoam/FoamTracer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <utility>

#include "FoamTracing.slang.h"

namespace DiffRenderer::Algorithms {

using namespace NoorRHI;

namespace {

constexpr float eyeDistance = 3.2f;
constexpr float eyeHeight = 0.8f;
constexpr float tanHalfFov = 0.4f;

float4 getEye(const std::uint32_t view) {
    const float angle = 0.5f * std::numbers::pi_v<float> * static_cast<float>(view) + 0.3f;
    return {eyeDistance * std::cos(angle), eyeHeight, eyeDistance * std::sin(angle), 0.0f};
}

}

std::expected<void, Error> FoamTracer::open(Device& target, const std::size_t count) {
    device = &target;
    const std::size_t pixels = std::size_t{mosaicSize} * mosaicSize;
    for (auto [pipeline, shader] : std::array<std::pair<ComputePipeline*, const Shader*>, 3>{
             {{&renderPipeline, &FoamTracing::render}, {&clearPipeline, &FoamTracing::clearGradients}, {&backwardPipeline, &FoamTracing::backward}}})
        if (std::expected<void, Error> opened = pipeline->open(target, *shader); !opened)
            return opened;
    for (std::size_t group = 0; group < sites.size(); ++group)
        for (std::expected<void, Error> step :
             {sites[group].open(target, count * Foam::groupSizes[group]), gradients[group].open(target, count * Foam::groupSizes[group]),
              gradientReadbacks[group].open(target, count * Foam::groupSizes[group])})
            if (!step)
                return step;
    for (std::expected<void, Error> step : {image.open(target, pixels * 3), imageGradient.open(target, pixels * 3), imageReadback.open(target, pixels * 3)})
        if (!step)
            return step;
    arguments = {.eyes = {getEye(0), getEye(1), getEye(2), getEye(3)},
                 .background = {0.08f, 0.1f, 0.14f, 0.0f},
                 .sites = {sites[0].getPtr(), sites[1].getPtr(), sites[2].getPtr()},
                 .gradients = {gradients[0].getPtr(), gradients[1].getPtr(), gradients[2].getPtr()},
                 .image = image.getPtr(),
                 .imageGradient = imageGradient.getPtr(),
                 .tanHalfFov = tanHalfFov,
                 .boxSize = boxSize,
                 .count = static_cast<uint>(count),
                 .viewSize = viewSize};
    return {};
}

std::expected<void, Error> FoamTracer::submit(CommandList&& list) {
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device->wait(*token);
}

std::expected<void, Error> FoamTracer::render(const Foam& foam, const std::span<float> mosaic) {
    CommandList list(*device);
    for (std::size_t group = 0; group < sites.size(); ++group)
        list.upload(sites[group], std::span<const float>(*foam.getGroups()[group]));
    list.dispatch(renderPipeline, {viewSize, viewSize, FoamTracing::viewCount}, arguments);
    list.download(image, imageReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    std::expected<std::span<const float>, Error> values = imageReadback.read();
    if (!values)
        return std::unexpected(std::move(values.error()));
    std::ranges::copy(*values, mosaic.begin());
    return {};
}

std::expected<void, Error> FoamTracer::backward(const std::span<const float> mosaicGradient, Foam& result) {
    CommandList list(*device);
    list.upload(imageGradient, mosaicGradient);
    list.dispatch(clearPipeline, {arguments.count}, arguments);
    list.dispatch(backwardPipeline, {viewSize, viewSize, FoamTracing::viewCount}, arguments);
    for (std::size_t group = 0; group < gradients.size(); ++group)
        list.download(gradients[group], gradientReadbacks[group]);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    for (std::size_t group = 0; group < gradients.size(); ++group) {
        std::expected<std::span<const Atomic<float>>, Error> values = gradientReadbacks[group].read();
        if (!values)
            return std::unexpected(std::move(values.error()));
        std::memcpy(result.getGroups()[group]->data(), values->data(), values->size_bytes());
    }
    return {};
}

}
