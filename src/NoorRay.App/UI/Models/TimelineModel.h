#pragma once

#include <vector>

#include <RmlUi/Core/DataModelHandle.h>
#include <RmlUi/Core/Types.h>

namespace NoorRay::App {

//! A ruler mark: the frame, its place on the ruler in percent, and whether it carries a label. A hidden mark only keeps its place in the list.
struct TimelineTick {
    int frame = 0;
    float position = 0.0f;
    bool major = false;
    bool shown = true;
};

//! The frame range and playback of the timeline. Opening an animated file sets the range and the rate; the frame drives the animation.
struct TimelineModel {
    int frame = 1;
    int start = 1;
    int end = 250;
    int fps = 24;
    bool playing = false;
    //! The playhead on the ruler in percent.
    float playhead = 0.0f;
    std::vector<TimelineTick> ticks;
};

void bind(Rml::DataModelConstructor& model, TimelineModel& state);

}
