#pragma once

#include <expected>
#include <filesystem>
#include <string>

#include "DiffRenderer/Methods/Method.h"

namespace DiffRenderer::Methods {

//! Writes Niantic SPZ version 2, the gzip layout that every SPZ reader takes, in the RUB axes of SPZ as LichtFeld Studio writes it.
[[nodiscard]] std::expected<void, std::string> writeGaussianSpz(const TrainedGaussians& gaussians, const std::filesystem::path& path);

}
