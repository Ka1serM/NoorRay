#include "NoorRay/Render/MotionBlur.h"

#include <algorithm>
#include <cstddef>

namespace NoorRay::Render {

std::vector<float> MotionBlur::keyOffsets() const {
    if (!enabled || shutter <= 0.0f || steps < 2)
        return {};
    const float start = position == ShutterPosition::Start ? 0.0f : position == ShutterPosition::Center ? -0.5f : -1.0f;
    std::vector<float> offsets(steps);
    for (std::uint32_t key = 0; key < steps; ++key)
        offsets[key] = (static_cast<float>(key) / static_cast<float>(steps - 1) + start) * shutter;
    return offsets;
}

std::vector<float> shutterQuantiles(const std::span<const float> weights) {
    const std::size_t count = weights.size();
    std::vector<double> area(count + 1, 0.0);
    for (std::size_t index = 0; index < count; ++index)
        area[index + 1] = area[index] + std::max(weights[index], 0.0f);
    const double total = area.back();
    if (total <= 0.0)
        return {};
    for (double& value : area)
        value /= total;
    //! The inverse of the normalized area under the curve, linear between the samples; a closed span of the shutter maps to its end, as numpy.interp does.
    std::vector<float> quantiles(count + 1);
    std::size_t segment = 0;
    for (std::size_t index = 0; index <= count; ++index) {
        const double wanted = static_cast<double>(index) / static_cast<double>(count);
        while (segment + 1 < count && area[segment + 1] <= wanted)
            ++segment;
        const double width = area[segment + 1] - area[segment];
        const double t = width > 0.0 ? std::clamp((wanted - area[segment]) / width, 0.0, 1.0) : 1.0;
        quantiles[index] = static_cast<float>((static_cast<double>(segment) + t) / static_cast<double>(count));
    }
    return quantiles;
}

}
