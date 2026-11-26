#include "DiffRenderer/Methods/GaussianSplatting/ViewParameters.h"

#include <cmath>

namespace DiffRenderer::Methods {

using namespace NoorRHI;

std::expected<void, Error> ViewParameters::open(Device& device, const std::uint32_t chosenStride, const std::uint32_t views) {
    stride = chosenStride;
    steps.assign(views, 0);
    const std::size_t size = std::size_t{stride} * views;
    for (std::expected<void, Error> step : {values.open(device, size), first.open(device, size), second.open(device, size), gradient.open(device, stride)})
        if (!step)
            return step;
    for (Buffer<float>* buffer : {&values, &first, &second, &gradient})
        if (std::expected<void, Error> cleared = buffer->clear(); !cleared)
            return cleared;
    return {};
}

void ViewParameters::recordUpdate(CommandList& list, const Training::GpuAdam& adam, const std::uint32_t view, const std::span<const Slice> slices) {
    const std::uint32_t step = ++steps[view];
    const Training::AdamSettings& settings = adam.getSettings();
    const double firstCorrection = 1.0 - std::pow(double{settings.beta1}, step);
    const auto secondCorrection = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(double{settings.beta2}, step)));
    const std::size_t base = std::size_t{view} * stride;
    for (const Slice& slice : slices)
        adam.recordCorrected(list,
                             {values.getPtr() + base + slice.offset, gradient.getPtr() + slice.offset, first.getPtr() + base + slice.offset,
                              second.getPtr() + base + slice.offset, slice.count},
                             static_cast<float>(slice.learningRate / firstCorrection), secondCorrection);
}

}
