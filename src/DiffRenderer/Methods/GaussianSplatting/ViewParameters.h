#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "DiffRenderer/Training/GpuAdam.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Methods {

//! The same few parameters for each train view with their Adam moments, as a pose delta; a step trains the parameters of its view only.
class ViewParameters {
public:
    //! A run of parameters with one learning rate.
    struct Slice {
        std::uint32_t offset = 0;
        std::uint32_t count = 0;
        float learningRate = 0.0f;
    };

    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, std::uint32_t stride, std::uint32_t views);
    NoorRHI::Ptr<float> getValues(std::uint32_t view) const { return values.getPtr() + std::size_t{view} * stride; }
    NoorRHI::Ptr<float> getGradient() const { return gradient.getPtr(); }
    //! Adam on the view from the gradient of the step; each view counts its own steps for the bias correction.
    void recordUpdate(NoorRHI::CommandList& list, const Training::GpuAdam& adam, std::uint32_t view, std::span<const Slice> slices);

private:
    std::uint32_t stride = 0;
    NoorRHI::Buffer<float> values;
    NoorRHI::Buffer<float> first;
    NoorRHI::Buffer<float> second;
    NoorRHI::Buffer<float> gradient;
    std::vector<std::uint32_t> steps;
};

}
