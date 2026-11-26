#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "DiffRenderer/Scenes/Dataset.h"

namespace DiffRenderer::Scenes {

//! Looks at the point nearest to the optical axes, as crops and repeated views move the centroid, with the widest view, as crops can come first.
[[nodiscard]] std::expected<std::vector<Camera>, std::string> makeOrbit(const Dataset& dataset, std::uint32_t count, std::uint32_t maxSize);

}
