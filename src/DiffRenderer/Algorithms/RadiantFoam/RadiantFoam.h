#pragma once

#include <array>
#include <optional>
#include <vector>

#include "DiffRenderer/Algorithms/Algorithm.h"
#include "DiffRenderer/Algorithms/RadiantFoam/FoamTracer.h"
#include "DiffRenderer/Core/Adam.h"

namespace DiffRenderer::Algorithms {

class RadiantFoam final : public Algorithm {
public:
    const Description& getDescription() const override;
    std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, const Settings& settings) override;
    std::expected<Step, NoorRHI::Error> step() override;
    const Core::Image& getTarget() const override { return target; }
    const Core::Image& getCurrent() const override { return current; }

private:
    static constexpr std::size_t sitesPerAxis = 6;

    FoamTracer tracer;
    std::optional<Foam> truth;
    std::optional<Foam> parameters;
    std::optional<Foam> gradients;
    std::array<Core::Adam, 3> optimizers;
    Core::Image target;
    Core::Image current;
    std::vector<float> imageGradient;
};

}
