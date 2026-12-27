#pragma once

// Slots the Gaussian splat renderable type (GaussianRenderables.h) claims in
// the renderer's extension records, read by its shaders and registered by its
// host code from this one definition.
#ifdef __cplusplus
#include "Shared/Math.h"
#endif

// Frame::extensionSettings
static const uint GaussianShadingModeSetting = 0u;
static const uint GaussianShDegreeSetting = 1u;
static const uint GaussianShadingGlobalIllumination = 0u;
static const uint GaussianShadingDirectColor = 1u;

// Frame::extensionAovImages
static const uint GaussianOverdrawAov = 0u;
