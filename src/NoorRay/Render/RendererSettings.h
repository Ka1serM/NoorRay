#pragma once

#include <cstdint>

#include "NoorRay/Render/Raster/ToneMap.h"
#include "NoorRay/Render/Wavefront/WavefrontPathTracer.h"

namespace NoorRay::Render {

enum class PrimaryVisibility : std::uint8_t { Raster, Traced };
enum class Shading : std::uint8_t { Raster, PathTraced };
//! OpenDLSS-RR denoises and upscales in one pass; a build without its plugin has no OpenDLSS-RR.
enum class Denoiser : std::uint8_t { Off, OpenDlssRr };

struct RendererSettings {
    PrimaryVisibility primaryVisibility = PrimaryVisibility::Traced;
    Shading shading = Shading::PathTraced;
    //! Accumulation resamples only within each frame, so that the frames stay independent and the sum converges.
    Reuse reuse = Reuse::Off;
    Denoiser denoiser = Denoiser::OpenDlssRr;
    //! The render resolution over the display resolution when DLSS-RR upscales.
    float renderScale = 0.5f;
    bool accumulate = true;
    //! Without accumulation, a view that stays still for a moment switches to the accumulation and converges; only final renders do this.
    bool convergesWhenStill = false;
    //! False keeps each frame apart: no temporal ReSTIR, and no denoiser history, so nothing smears.
    bool temporal = true;
    //! The SHaRC radiance cache ends ReSTIR paths early in frames that are not accumulated; it is biased, so accumulation never uses it.
    bool radianceCache = true;
    std::uint32_t maxSamples = 0;
    std::uint32_t temporalMCap = 20;
    WavefrontSettings wavefront;
    DisplaySettings display;

    static RendererSettings viewport();
    static RendererSettings pathTraced();
    //! Path tracing at a lower resolution with OpenDLSS-RR.
    static RendererSettings reconstructed();

    RendererSettings validated(bool cameraNeedsTracedPrimary) const;
    WavefrontSettings getWavefrontSettings() const;
    //! Realtime DLSS-RR renders at the render scale and resolves to the display size; DLSS-RR of an accumulating film writes back into the film.
    bool upscales() const { return denoiser == Denoiser::OpenDlssRr && !accumulate; }
    //! The display and the sample limit do not change the accumulated image.
    bool changesImage(const RendererSettings& previous) const;
    bool operator==(const RendererSettings&) const = default;
};

}
