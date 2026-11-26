#pragma once

#include <expected>
#include <filesystem>
#include <string>

#include "DiffRenderer/Methods/Method.h"

namespace DiffRenderer::Methods {

//! Writes the binary PLY of the 3DGS reference, which the viewers and LichtFeld Studio read; the SH go up to the trained degree.
[[nodiscard]] std::expected<void, std::string> writeGaussianPly(const TrainedGaussians& gaussians, const std::filesystem::path& path);

}
