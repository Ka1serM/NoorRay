#pragma once

#include "Raytracing/RendererExtensions.h"

namespace nr::gaussian {

// The renderable type of the materials of a GaussianCloud, with the settings
// its shaders read: how splats are shaded and to which spherical harmonics
// degree.
const RenderableType& splatRenderable();
// Counts the proxy triangles each camera ray crosses.
const AovType& proxyOverdrawAov();
// What a host gives its renderer to draw splats and show their AOV.
RendererExtensions rendererExtensions();
// Lets the scene importer read Gaussian splat files (.ply, .splat, .ksplat,
// .spz, .sog). Registering twice throws.
void registerImportFormat();

}
