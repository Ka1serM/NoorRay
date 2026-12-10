#include "DiffRenderer/Methods/SdfGrid/SurfaceKernels.h"

#include <algorithm>
#include <array>
#include <utility>

#include "SurfaceRendering.slang.h"

namespace DiffRenderer::Methods {

using namespace NoorRHI;

namespace {

constexpr std::uint32_t maxThreads = 65535u * 256u;

struct Sweep {
    uint4 flip;
    bool ascending;
};

//! The order of the eight sweeps of rgl-epfl/fastsweep.
constexpr std::array<Sweep, 8> sweeps{{{{0, 0, 0, 0}, true},
                                       {{0, 1, 0, 0}, false},
                                       {{0, 0, 1, 0}, true},
                                       {{1, 0, 0, 0}, true},
                                       {{0, 0, 0, 0}, false},
                                       {{0, 1, 0, 0}, true},
                                       {{0, 0, 1, 0}, false},
                                       {{1, 0, 0, 0}, false}}};

}

std::uint32_t getSurfaceThreads(const std::size_t count) {
    return static_cast<std::uint32_t>(std::clamp<std::size_t>(count, 1, maxThreads));
}

std::expected<void, Error> SurfaceKernels::open(Device& device) {
    for (auto [pipeline, shader] : std::array<std::pair<ComputePipeline*, const Shader*>, 12>{{{&render, &SurfaceRendering::render},
                                                                                               {&backward, &SurfaceRendering::backward},
                                                                                               {&laplacian, &SurfaceRendering::regularize},
                                                                                               {&initializeSweep, &SurfaceRendering::initializeSweep},
                                                                                               {&sweep, &SurfaceRendering::sweep},
                                                                                               {&redistance, &SurfaceRendering::redistance},
                                                                                               {&accumulateRows, &SurfaceRendering::accumulateRows},
                                                                                               {&accumulateMarginal, &SurfaceRendering::accumulateMarginal},
                                                                                               {&resample, &SurfaceRendering::resample},
                                                                                               {&clear, &SurfaceRendering::clear},
                                                                                               {&clampUnit, &SurfaceRendering::clampUnit},
                                                                                               {&clampPositive, &SurfaceRendering::clampPositive}}})
        if (std::expected<void, Error> opened = pipeline->open(device, *shader); !opened)
            return opened;
    return {};
}

void SurfaceKernels::recordRender(CommandList& list, const SurfaceRendering::Arguments& arguments) const {
    list.dispatch(render, {arguments.width, arguments.height}, arguments);
}

void SurfaceKernels::recordBackward(CommandList& list, const SurfaceRendering::Arguments& arguments) const {
    list.dispatch(backward, {arguments.width, arguments.height}, arguments);
}

void SurfaceKernels::recordLaplacian(CommandList& list, SurfaceRendering::Arguments arguments) const {
    arguments.threads = getSurfaceThreads(arguments.grid.size.w);
    list.dispatch(laplacian, {arguments.threads}, arguments);
}

void SurfaceKernels::recordRedistance(CommandList& list, SurfaceRendering::Arguments arguments) const {
    const SurfaceRendering::Grid& grid = arguments.grid;
    arguments.count = (grid.size.w + 31) / 32;
    arguments.threads = getSurfaceThreads(arguments.count);
    list.dispatch(initializeSweep, {arguments.threads}, arguments);
    const auto nx = static_cast<int>(grid.size.x);
    const auto ny = static_cast<int>(grid.size.y);
    const auto nz = static_cast<int>(grid.size.z);
    const int levels = nx + ny + nz - 2;
    for (const Sweep& order : sweeps)
        for (int step = 0; step < levels; ++step) {
            const int level = order.ascending ? step : levels - 1 - step;
            const int firstX = std::max(0, level - (ny - 1) - (nz - 1));
            const int firstY = std::max(0, level - (nx - 1) - (nz - 1));
            const auto countX = static_cast<std::uint32_t>(std::min(nx - 1, level) - firstX + 1);
            const auto countY = static_cast<std::uint32_t>(std::min(ny - 1, level) - firstY + 1);
            arguments.sweepLevel = static_cast<std::uint32_t>(level);
            arguments.sweepFlip = order.flip;
            arguments.sweepRange = {static_cast<std::uint32_t>(firstX), static_cast<std::uint32_t>(firstY), countX, countY};
            arguments.count = countX * countY;
            arguments.threads = getSurfaceThreads(arguments.count);
            list.dispatch(sweep, {arguments.threads}, arguments);
        }
    arguments.threads = getSurfaceThreads(grid.size.w);
    list.dispatch(redistance, {arguments.threads}, arguments);
}

void SurfaceKernels::recordEnvironmentSums(CommandList& list, const SurfaceRendering::Arguments& arguments) const {
    list.dispatch(accumulateRows, {arguments.environmentHeight}, arguments);
    list.dispatch(accumulateMarginal, {1}, arguments);
}

void SurfaceKernels::recordResample(CommandList& list, SurfaceRendering::Arguments arguments) const {
    arguments.threads = getSurfaceThreads(arguments.grid.size.w);
    list.dispatch(resample, {arguments.threads}, arguments);
}

void SurfaceKernels::recordValues(CommandList& list, const ComputePipeline& pipeline, const Ptr<float> values, const std::size_t count) const {
    SurfaceRendering::Arguments arguments{};
    arguments.values = values;
    arguments.count = static_cast<std::uint32_t>(count);
    arguments.threads = getSurfaceThreads(count);
    list.dispatch(pipeline, {arguments.threads}, arguments);
}

void SurfaceKernels::recordClear(CommandList& list, const Ptr<float> values, const std::size_t count) const {
    recordValues(list, clear, values, count);
}

void SurfaceKernels::recordClampUnit(CommandList& list, const Ptr<float> values, const std::size_t count) const {
    recordValues(list, clampUnit, values, count);
}

void SurfaceKernels::recordClampPositive(CommandList& list, const Ptr<float> values, const std::size_t count) const {
    recordValues(list, clampPositive, values, count);
}

void SurfaceKernels::close() {
    *this = {};
}

}
