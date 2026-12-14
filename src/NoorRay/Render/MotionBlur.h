#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace NoorRay::Render {

//! Cycles' shutter Position: the frame opens the shutter, sits at its centre or closes it.
enum class ShutterPosition : std::uint8_t { Start, Center, End };

//! Cycles' Motion Blur with Blender's defaults: the shutter in frames, its place about the frame and the motion keys that sample it.
struct MotionBlur {
    bool enabled = false;
    float shutter = 0.5f;
    ShutterPosition position = ShutterPosition::Center;
    std::uint32_t steps = 5;
    //! The shutter times in [0, 1] at evenly spaced quantiles of the shutter curve, from shutterQuantiles; none opens the shutter evenly.
    std::vector<float> curve;

    //! The frame offsets of the motion keys, evenly over the shutter; none when motion blur is off.
    std::vector<float> keyOffsets() const;
    bool operator==(const MotionBlur&) const = default;
};

//! The shutter times in [0, 1] at evenly spaced quantiles of a shutter curve given by its weights at evenly spaced times; none for a curve without area.
std::vector<float> shutterQuantiles(std::span<const float> weights);

}
