#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>

#include "DiffRenderer/Methods/SdfGrid/Shaders/SurfaceRendering.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Methods {

//! The compute pipelines of the SDF grid and the dispatches that record them.
class SurfaceKernels {
public:
    [[nodiscard]] std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device);
    void recordRender(NoorRHI::CommandList& list, const SurfaceRendering::Arguments& arguments) const;
    void recordBackward(NoorRHI::CommandList& list, const SurfaceRendering::Arguments& arguments) const;
    void recordLaplacian(NoorRHI::CommandList& list, SurfaceRendering::Arguments arguments) const;
    //! Replaces the SDF by the distance to its zero level set, with one pass of the eight sweeps of the parallel fast sweeping.
    void recordRedistance(NoorRHI::CommandList& list, SurfaceRendering::Arguments arguments) const;
    //! Rebuilds the running sums that importance sample the environment map.
    void recordEnvironmentSums(NoorRHI::CommandList& list, const SurfaceRendering::Arguments& arguments) const;
    void recordResample(NoorRHI::CommandList& list, SurfaceRendering::Arguments arguments) const;
    void recordClear(NoorRHI::CommandList& list, NoorRHI::Ptr<float> values, std::size_t count) const;
    void recordClampUnit(NoorRHI::CommandList& list, NoorRHI::Ptr<float> values, std::size_t count) const;
    void recordClampPositive(NoorRHI::CommandList& list, NoorRHI::Ptr<float> values, std::size_t count) const;
    void close();

private:
    void recordValues(NoorRHI::CommandList& list, const NoorRHI::ComputePipeline& pipeline, NoorRHI::Ptr<float> values, std::size_t count) const;

    NoorRHI::ComputePipeline render;
    NoorRHI::ComputePipeline backward;
    NoorRHI::ComputePipeline laplacian;
    NoorRHI::ComputePipeline initializeSweep;
    NoorRHI::ComputePipeline sweep;
    NoorRHI::ComputePipeline redistance;
    NoorRHI::ComputePipeline accumulateRows;
    NoorRHI::ComputePipeline accumulateMarginal;
    NoorRHI::ComputePipeline resample;
    NoorRHI::ComputePipeline clear;
    NoorRHI::ComputePipeline clampUnit;
    NoorRHI::ComputePipeline clampPositive;
};

//! The number of threads of a grid-stride dispatch over count items.
std::uint32_t getSurfaceThreads(std::size_t count);

}
