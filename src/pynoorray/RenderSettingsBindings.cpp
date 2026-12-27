#include "Bindings.h"

#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>

#include "Shared/RenderSettings.h"

namespace nb = nanobind;

void bindRenderSettings(nb::module_& module)
{
    nb::enum_<BufferVisualization>(module, "BufferVisualization")
        .value("BEAUTY", BufferVisualization::Beauty)
        .value("ALBEDO", BufferVisualization::Albedo)
        .value("NORMAL", BufferVisualization::Normal)
        .value("CRYPTOMATTE", BufferVisualization::Cryptomatte)
        .value("POSITION", BufferVisualization::Position)
        .value("CUSTOM_AOV", BufferVisualization::CustomAov);

    nb::class_<RenderSettings>(module, "RenderSettings")
        .def(nb::init<>())
        .def_rw("samples", &RenderSettings::samples)
        .def_rw("max_samples", &RenderSettings::maxSamples)
        .def_rw("max_bounces", &RenderSettings::maxBounces)
        .def_rw("indirect_light_clamp", &RenderSettings::indirectLightClamp)
        .def_rw("tonemapping_enabled", &RenderSettings::tonemappingEnabled)
        .def_rw("transparent_background", &RenderSettings::transparentBackground)
        .def_rw("camera_exposure", &RenderSettings::cameraExposure)
        .def_rw("custom", &RenderSettings::custom)
        .def_rw("buffer_visualization", &RenderSettings::bufferVisualization);
}
