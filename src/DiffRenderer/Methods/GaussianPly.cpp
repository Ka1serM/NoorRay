#include "DiffRenderer/Methods/GaussianPly.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <vector>

namespace DiffRenderer::Methods {

namespace {

constexpr std::size_t shCount = 16;
constexpr float minOpacity = 1e-6f;
constexpr float minScale = 1e-12f;

}

std::expected<void, std::string> writeGaussianPly(const TrainedGaussians& gaussians, const std::filesystem::path& path) {
    const std::size_t count = gaussians.opacities.size();
    const std::size_t rest = std::size_t{gaussians.shDegree + 1} * (gaussians.shDegree + 1) - 1;
    if (gaussians.shDegree > 3 || gaussians.means.size() != count * 3 || gaussians.scales.size() != count * 3 || gaussians.quaternions.size() != count * 4
        || gaussians.sh.size() != count * shCount * 3)
        return std::unexpected("the trained Gaussians have arrays of different lengths");
    std::string header = std::format("ply\nformat binary_little_endian 1.0\nelement vertex {}\n", count);
    for (const char* name : {"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"})
        header += std::format("property float {}\n", name);
    for (std::size_t index = 0; index < rest * 3; ++index)
        header += std::format("property float f_rest_{}\n", index);
    for (const char* name : {"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"})
        header += std::format("property float {}\n", name);
    header += "end_header\n";
    std::vector<float> values;
    values.reserve(count * (17 + rest * 3));
    for (std::size_t index = 0; index < count; ++index) {
        const float* sh = gaussians.sh.data() + index * shCount * 3;
        values.insert(values.end(), gaussians.means.begin() + static_cast<std::ptrdiff_t>(index * 3),
                      gaussians.means.begin() + static_cast<std::ptrdiff_t>(index * 3 + 3));
        values.insert(values.end(), {0.0f, 0.0f, 0.0f, sh[0], sh[1], sh[2]});
        for (std::size_t channel = 0; channel < 3; ++channel)
            for (std::size_t coefficient = 1; coefficient <= rest; ++coefficient)
                values.push_back(sh[coefficient * 3 + channel]);
        const float opacity = std::clamp(gaussians.opacities[index], minOpacity, 1.0f - minOpacity);
        values.push_back(std::log(opacity / (1.0f - opacity)));
        for (std::size_t axis = 0; axis < 3; ++axis)
            values.push_back(std::log(std::max(gaussians.scales[index * 3 + axis], minScale)));
        const float* xyzw = gaussians.quaternions.data() + index * 4;
        values.insert(values.end(), {xyzw[3], xyzw[0], xyzw[1], xyzw[2]});
    }
    std::ofstream file(path, std::ios::binary);
    if (!file)
        return std::unexpected(std::format("{} does not open for writing", path.string()));
    file.write(header.data(), static_cast<std::streamsize>(header.size()));
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!file)
        return std::unexpected(std::format("the write of {} failed", path.string()));
    return {};
}

}
