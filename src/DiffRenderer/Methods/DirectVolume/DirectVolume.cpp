#include "DiffRenderer/Methods/DirectVolume/DirectVolume.h"

#include <algorithm>
#include <cmath>

#include "TransferMarching.h"
#include "TransferMarching.slang.h"

namespace DiffRenderer::Methods {

using namespace NoorRHI;

namespace {

constexpr Description description{
    .id = "dvr-tf",
    .name = "DVR transfer function",
    .representation = "the known scalar volume + a piecewise-linear RGBA transfer function of 64 entries",
    .renderer = "emission-absorption ray marching with the step of the targets",
    .discontinuities = "none: the transfer function and the compositing are continuous",
    .reference = "Weiss and Westermann 2021 (DiffDVR)",
    .volume = true,
};

constexpr std::uint32_t entryCount = TransferMarching::entryCount;
constexpr float startColor = 0.5f;
constexpr float startExtinction = 2.0f;
constexpr float colorRate = 0.01f;
constexpr float extinctionRate = 0.5f;

}

const Description& DirectVolume::getDescription() const {
    return description;
}

std::expected<void, Error> DirectVolume::open(Device& target, const Scenes::Dataset& source, const Settings& settings) {
    close();
    if (!source.volume)
        return fail(ErrorCode::InvalidArgument, "dvr-tf needs the known volume of a volume scenario");
    device = &target;
    dataset = &source;
    stepSize = source.volume->stepSize;
    std::size_t pixels = 0;
    for (const auto* views : {&source.train, &source.validation, &source.test})
        for (const Scenes::View& view : *views)
            pixels = std::max(pixels, std::size_t{view.camera.width} * view.camera.height);
    for (std::expected<void, Error> opened :
         {renderPipeline.open(target, TransferMarching::render), backwardPipeline.open(target, TransferMarching::backward),
          volume.open(target, source.volume->values.size()), transferFunction.open(target, entryCount), gradients.open(target, 4 * entryCount),
          gradientReadback.open(target, 4 * entryCount), image.open(target, 3 * pixels), imageGradients.open(target, 3 * pixels)})
        if (!opened)
            return opened;
    if (std::expected<void, Error> uploaded = volume.upload(source.volume->values); !uploaded)
        return uploaded;
    colors.assign(3 * entryCount, startColor);
    extinctions.assign(entryCount, startExtinction);
    colorGradients.assign(colors.size(), 0.0f);
    extinctionGradients.assign(extinctions.size(), 0.0f);
    entries.resize(entryCount);
    zeros.resize(4 * entryCount);
    colorOptimizer.reset();
    colorOptimizer.setLearningRate(colorRate * settings.learningRateScale);
    extinctionOptimizer.reset();
    extinctionOptimizer.setLearningRate(extinctionRate * settings.learningRateScale);
    return {};
}

void DirectVolume::close() {
    *this = DirectVolume();
}

std::expected<void, Error> DirectVolume::submit(CommandList&& list) {
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device->wait(*token);
}

void DirectVolume::recordTransferFunction(CommandList& list) {
    for (std::uint32_t entry = 0; entry < entryCount; ++entry)
        entries[entry] = {colors[3 * entry], colors[3 * entry + 1], colors[3 * entry + 2], extinctions[entry]};
    list.upload(transferFunction, std::span<const float4>(entries));
}

void DirectVolume::recordMarch(CommandList& list, const ComputePipeline& pipeline, const Scenes::Camera& camera, const bool training) const {
    const float3 origin = camera.getPosition();
    const Scenes::Volume& known = *dataset->volume;
    const TransferMarching::Arguments arguments{
        .rows = {camera.worldToCamera[0], camera.worldToCamera[1], camera.worldToCamera[2]},
        .intrinsics = camera.intrinsics,
        .origin = {origin.x, origin.y, origin.z, 0.0f},
        .background = {dataset->background.x, dataset->background.y, dataset->background.z, 0.0f},
        .volume = volume.getPtr(),
        .transferFunction = transferFunction.getPtr(),
        .transferFunctionGradients = training ? gradients.getPtr() : AtomicPtr<float>(),
        .image = image.getPtr(),
        .imageGradients = imageGradients.getPtr(),
        .volumeWidth = known.width,
        .volumeHeight = known.height,
        .volumeDepth = known.depth,
        .width = camera.width,
        .height = camera.height,
        .stepSize = stepSize,
    };
    list.dispatch(pipeline, {camera.width, camera.height}, arguments);
}

std::expected<double, Error> DirectVolume::step(const Target& target, Training::Loss& loss) {
    const Scenes::Camera& camera = target.view->camera;
    CommandList list(*device);
    list.upload(gradients, std::span<const Atomic<float>>(zeros));
    recordTransferFunction(list);
    recordMarch(list, renderPipeline, camera, true);
    loss.record(list, image.getPtr(), target.image, imageGradients.getPtr(), camera.width, camera.height);
    recordMarch(list, backwardPipeline, camera, true);
    list.download(gradients, gradientReadback);
    loss.recordReadback(list);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::expected<std::span<const Atomic<float>>, Error> read = gradientReadback.read();
    if (!read)
        return std::unexpected(std::move(read.error()));
    for (std::uint32_t entry = 0; entry < entryCount; ++entry) {
        for (std::uint32_t channel = 0; channel < 3; ++channel)
            colorGradients[3 * entry + channel] = (*read)[4 * entry + channel].value;
        extinctionGradients[entry] = (*read)[4 * entry + 3].value;
    }
    colorOptimizer.step(colors, colorGradients);
    extinctionOptimizer.step(extinctions, extinctionGradients);
    std::ranges::transform(colors, colors.begin(), [](const float value) { return std::clamp(value, 0.0f, 1.0f); });
    std::ranges::transform(extinctions, extinctions.begin(), [](const float value) { return std::max(value, 0.0f); });
    return loss.read();
}

std::expected<void, Error> DirectVolume::render(const Scenes::Camera& camera, Core::Image& target) {
    const std::size_t count = std::size_t{camera.width} * camera.height * 3;
    if (count > image.getSize())
        return fail(ErrorCode::InvalidArgument, "the camera is larger than the views of the dataset");
    if (imageReadback.getSize() != count)
        if (std::expected<void, Error> opened = imageReadback.open(*device, count); !opened)
            return opened;
    CommandList list(*device);
    recordTransferFunction(list);
    recordMarch(list, renderPipeline, camera, false);
    list.download(image, imageReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    std::expected<std::span<const float>, Error> pixels = imageReadback.read();
    if (!pixels)
        return std::unexpected(std::move(pixels.error()));
    std::ranges::transform(*pixels, target.getPixels().begin(), [](const float value) { return std::clamp(value, 0.0f, 1.0f); });
    return {};
}

Statistics DirectVolume::getStatistics() const {
    return {entryCount, volume.getByteSize() + transferFunction.getByteSize() + gradients.getByteSize()};
}

std::array<double, 2> DirectVolume::getTransferFunctionError() const {
    const std::vector<float4>& truth = dataset->volume->transferFunction;
    std::array<double, 2> error{};
    for (std::uint32_t entry = 0; entry < entryCount; ++entry) {
        const float4& known = truth[entry];
        for (std::uint32_t channel = 0; channel < 3; ++channel)
            error[0] += std::abs(double{colors[3 * entry + channel]} - (&known.x)[channel]);
        error[1] += std::abs(double{extinctions[entry]} - known.w);
    }
    return {error[0] / (3.0 * entryCount), error[1] / entryCount};
}

}
