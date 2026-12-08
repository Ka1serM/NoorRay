#include "NoorRay/Render/RenderOptions.h"

namespace NoorRay::Render {

RendererSettings RenderOptions::toRendererSettings() const {
    RendererSettings renderer = RendererSettings::pathTraced();
    renderer.maxSamples = samples;
    renderer.denoiser = denoiser;
    renderer.temporal = temporal;
    //! The viewport averages its realtime images once the view stays still; a final render accumulates up to samples and denoises the film once at the end.
    renderer.accumulate = finalRender;
    renderer.convergesWhenStill = !finalRender;
    renderer.renderScale = renderScale;
    renderer.reuse = reuse;
    renderer.radianceCache = radianceCache;
    renderer.wavefront.lightTree = lightTree;
    renderer.wavefront.gaussianShading = gaussianShading;
    renderer.wavefront.seed = seed;
    renderer.wavefront.compilesInBackground = !finalRender;
    //! DLSS-RR needs temporal frames (RendererSettings::validated).
    if (denoiser == Denoiser::OpenDlssRr)
        renderer.temporal = true;
    renderer.wavefront.maxDepth = maxBounces + 1;
    renderer.wavefront.maxVolumeBounces = volumeBounces;
    renderer.wavefront.maxDiffuseBounces = diffuseBounces;
    renderer.wavefront.maxGlossyBounces = glossyBounces;
    renderer.wavefront.maxTransmissionBounces = transmissionBounces;
    renderer.wavefront.filterGlossy = filterGlossy;
    renderer.wavefront.exposure = exposure;
    renderer.wavefront.directClamp = clampDirect;
    renderer.wavefront.indirectClamp = clampIndirect;
    renderer.wavefront.filterWidth = filterWidth;
    renderer.wavefront.adaptiveThreshold = finalRender ? adaptiveThreshold : 0.0f;
    renderer.wavefront.adaptiveMinSamples = adaptiveMinSamples;
    renderer.wavefront.adaptiveMaxSamples = samples;
    return renderer;
}

}
