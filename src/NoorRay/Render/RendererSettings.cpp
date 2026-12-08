#include "NoorRay/Render/RendererSettings.h"

#include <algorithm>

namespace NoorRay::Render {

RendererSettings RendererSettings::viewport() {
    RendererSettings settings;
    settings.primaryVisibility = PrimaryVisibility::Raster;
    settings.shading = Shading::Raster;
    settings.reuse = Reuse::Off;
    settings.denoiser = Denoiser::Off;
    settings.accumulate = false;
    return settings;
}

RendererSettings RendererSettings::pathTraced() {
    return {};
}

RendererSettings RendererSettings::reconstructed() {
    RendererSettings settings;
    settings.denoiser = Denoiser::OpenDlssRr;
    settings.accumulate = false;
    return settings;
}

RendererSettings RendererSettings::validated(const bool cameraNeedsTracedPrimary) const {
    RendererSettings result = *this;
    if (result.shading == Shading::Raster) {
        result.primaryVisibility = PrimaryVisibility::Raster;
        result.reuse = Reuse::Off;
        result.denoiser = Denoiser::Off;
    }
    if (result.denoiser == Denoiser::OpenDlssRr && !result.temporal)
        result.denoiser = Denoiser::Off;
    //! An accumulation with DLSS-RR gathers its guides from every pixel in every frame, so all its pixels take every frame.
    if (result.accumulate && result.denoiser == Denoiser::OpenDlssRr)
        result.wavefront.adaptiveThreshold = 0.0f;
    result.renderScale = std::clamp(result.renderScale, 0.25f, 1.0f);
    if (cameraNeedsTracedPrimary)
        result.primaryVisibility = PrimaryVisibility::Traced;
    return result;
}

WavefrontSettings RendererSettings::getWavefrontSettings() const {
    WavefrontSettings result = wavefront;
    result.accumulate = accumulate;
    result.reuse = reuse;
    result.reusesHistory = temporal && !accumulate;
    result.radianceCache = radianceCache;
    result.rasterShading = shading == Shading::Raster;
    result.splatsGaussians = result.rasterShading && primaryVisibility == PrimaryVisibility::Raster;
    result.splitsLighting = denoiser != Denoiser::Off && !result.rasterShading;
    result.approximatesSpecular = denoiser == Denoiser::OpenDlssRr;
    //! DLSS-RR averages the frames itself and keeps the noise that temporal reservoirs carry from frame to frame as grain.
    result.reusesSamples = denoiser != Denoiser::OpenDlssRr;
    return result;
}

bool RendererSettings::changesImage(const RendererSettings& previous) const {
    RendererSettings compared = previous;
    compared.display = display;
    compared.maxSamples = maxSamples;
    return !(compared == *this);
}

}
