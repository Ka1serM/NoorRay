#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "DiffRenderer/Methods/SdfGrid/Shaders/SurfaceRendering.h"

namespace DiffRenderer::Methods {

struct IsoSurface {
    std::vector<float> positions;
    std::vector<std::uint32_t> triangles;
};

//! The zero level set of the node values by marching tetrahedra (six per cell), wound to face the positive side.
[[nodiscard]] std::expected<IsoSurface, std::string> extractIsoSurface(std::span<const float> values, const SurfaceRendering::Grid& grid);
//! Writes the zero level set as a binary little-endian PLY.
[[nodiscard]] std::expected<void, std::string> writeIsoSurface(std::span<const float> values, const SurfaceRendering::Grid& grid,
                                                               const std::filesystem::path& path);

}
