#pragma once

#include <cstddef>
#include <format>

#include "RmlKit/UI/Backend/Fatal.h"

namespace NoorRay::App {

inline std::size_t rowIndex(const int index, const std::size_t count, const char* event) {
    if (index < 0 || static_cast<std::size_t>(index) >= count)
        RmlKit::UI::fatal(std::format("{}: the list has {} rows, not a row {}", event, count, index));
    return static_cast<std::size_t>(index);
}

}
