#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Resources/Image.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Gpu/CameraBuffers.h"
#include "NoorRay/Gpu/GpuScene.h"
#include "NoorRay/Render/GpuProfiler.h"
#include "NoorRay/Render/PipelineCache.h"
#include "NoorRay/Render/Raster/GaussianSplats.h"
#include "NoorRay/Render/Raster/ToneMap.h"
#include "NoorRay/Render/Raster/VisibilityBuffer.h"
#include "NoorRay/Render/RendererSettings.h"
#include "NoorRay/Render/Upscale/DlssRr.h"
#include "NoorRay/Render/Wavefront/WavefrontPathTracer.h"
#include "NoorRay/Scene/Camera.h"

namespace NoorRay::Render {

//! The one renderer: the settings choose the passes of a frame, and every frame ends in the sRGB display image.
class Renderer {
public:
    //! Without a shared cache the renderer compiles its own pipelines; renderers on one device can share one.
    [[nodiscard]] std::expected<void, Core::Error> open(NoorRHI::Device& device, std::uint32_t width, std::uint32_t height,
                                                        const std::shared_ptr<PipelineCache>& pipelines = nullptr);
    [[nodiscard]] std::expected<void, Core::Error> resize(std::uint32_t width, std::uint32_t height);
    void setSettings(const RendererSettings& changed);
    void restartAccumulation() { restartPending = true; }
    //! A camera cut: DLSS-RR drops their history at the next frame.
    void resetHistory() { historyPending = true; }
    //! Whether the next films continue an animation, keeping the DLSS-RR history of the last film so the denoise stays stable between frames.
    void setFilmContinues(const bool continues) { filmContinues = continues; }
    //! Each traced frame also writes its linear display output to this storage image of display size, which another API shares; null stops it.
    void setSharedOutput(const NoorRHI::Image* image) { sharedOutput = image; }
    //! True when the last record wrote a new frame to the shared output.
    bool wroteSharedOutput() const { return sharedWritten; }
    //! Times the passes and kernels of each frame into the profiler; null stops the timing.
    void setProfiler(GpuProfiler* timing);

    [[nodiscard]] std::expected<void, Core::Error> record(NoorRHI::CommandList& list, Gpu::GpuScene& scene, const Scene::Camera& camera);
    //! Compiles the kernels of the next scene state in the background beside the current ones; true once all of them are ready.
    [[nodiscard]] std::expected<bool, Core::Error> prepareNext(const Gpu::NextKernels& next, const Scene::Camera& camera);
    void clearNext() { pipelines->clearStaged(); }
    //! True when a frame waits for the kernels of the next scene state in the background instead of for the compiler.
    bool waitsInBackground(const Scene::Camera& camera) const;
    //! True after a traced frame, so that a later frame can show it again while new kernels compile.
    bool hasTraced() const { return traced; }

    const RendererSettings& getSettings() const { return settings; }
    //! The settings of the last frame after validation.
    const RendererSettings& getFrameSettings() const { return frameSettings; }
    //! True while a realtime view stands still and averages its final images.
    bool isConverging() const { return converging; }
    //! The mean of the final images of a still view, or the denoised film of a final render, at display size; null when the last frame shows a single image.
    const NoorRHI::Buffer<NoorRHI::float4>* getStillMean() const { return stillFrames == 0 ? nullptr : &stillMean; }
    const std::shared_ptr<PipelineCache>& getPipelines() const { return pipelines; }
    const NoorRHI::Image& getDisplay() const { return display; }
    const Targets& getTargets() const { return pathTracer.getTargets(); }
    std::uint32_t getWidth() const { return display.getWidth(); }
    std::uint32_t getHeight() const { return display.getHeight(); }
    //! The display size of the last resize, which the next record opens while a film is open.
    std::uint32_t getRequestedWidth() const { return pendingDisplay ? (*pendingDisplay)[0] : display.getWidth(); }
    std::uint32_t getRequestedHeight() const { return pendingDisplay ? (*pendingDisplay)[1] : display.getHeight(); }
    //! The film resolution, below the display resolution while DLSS-RR upscales.
    std::uint32_t getRenderWidth() const { return pathTracer.getTargets().getWidth(); }
    std::uint32_t getRenderHeight() const { return pathTracer.getTargets().getHeight(); }
    //! The DLSS-RR inputs, output and call values of the last frame.
    const DlssRr& getDlssRr() const { return dlssRr; }
    //! The camera of the last rendered frame.
    const Shaders::CameraRecord& getCameraRecord() const { return lastCamera; }
    //! DLSS-RR writes an image, so the readback of the linear display output goes through this copy to a buffer of display size.
    [[nodiscard]] std::expected<void, Core::Error> recordUpscaledCopy(NoorRHI::CommandList& list, NoorRHI::Buffer<NoorRHI::float4>& destination);
    //! Packs a storage image of RGBA floats into half floats, top row first.
    [[nodiscard]] std::expected<void, Core::Error> recordPackedCopy(NoorRHI::CommandList& list, const NoorRHI::Image& image,
                                                                    NoorRHI::Buffer<NoorRHI::uint2>& destination);
    //! The accumulated samples, or the realtime frames since the last change when the renderer does not accumulate.
    std::uint32_t getSampleCount() const { return frameSettings.accumulate ? pathTracer.getAccumulatedFrames() : realtimeFrames; }
    //! True when accumulation reached the sample limit; later frames only refresh the display.
    bool isComplete() const;
    //! A final render with DLSS-RR denoises its film once, in the frame that reaches the sample limit; this denoises a film that stopped before it.
    [[nodiscard]] std::expected<void, Core::Error> recordFilmDenoise(NoorRHI::CommandList& list);
    //! What still compiles in the background and what the frames show until it is ready; empty when nothing does.
    std::string getCompileNotice() const;
    //! The kernels of the next traced frame that are compiled, of all of them.
    CompileProgress getCompileProgress() const { return pathTracer.getCompileProgress(); }

private:
    [[nodiscard]] std::expected<void, Core::Error> resizeFilm(const RendererSettings& frame, bool splatsGaussians);
    [[nodiscard]] std::expected<void, Core::Error> openDisplay();
    //! Shades the visibility buffer of the display size in grey into the shared output, as Blender's solid view, while the kernels compile.
    [[nodiscard]] std::expected<void, Core::Error> recordSolidPreview(NoorRHI::CommandList& list, const Gpu::GpuScene& scene, const Scene::Camera& sceneCamera);
    //! Frees every image and buffer of the film size.
    void closeFilm();
    enum class DenoisePass { Prepare, Gather, Composite };
    //! An accumulation with DLSS-RR gathers the guides of each frame and denoises the film once at the end, as Cycles does.
    bool denoisesFilm(const RendererSettings& frame) const { return frame.accumulate && frame.denoiser != Denoiser::Off; }
    [[nodiscard]] std::expected<void, Core::Error> recordLightingClear(NoorRHI::CommandList& list);
    [[nodiscard]] std::expected<void, Core::Error> recordDenoise(NoorRHI::CommandList& list, NoorRHI::Ptr<Shaders::WavefrontFrameData> frame,
                                                                 const RendererSettings& settings, DenoisePass pass);
    //! The image that DLSS-RR resolves, or null when the frame has no temporal resolve.
    const NoorRHI::Image* getResolved(const RendererSettings& frame) const;
    //! Copies the image that DLSS-RR resolved to the shared output.
    [[nodiscard]] std::expected<void, Core::Error> recordSharedCopy(NoorRHI::CommandList& list, const NoorRHI::Image& resolved);
    //! Runs DLSS-RR once on the accumulated film and puts its image into the still mean.
    [[nodiscard]] std::expected<void, Core::Error> recordFilmReconstruct(NoorRHI::CommandList& list, NoorRHI::Ptr<Shaders::WavefrontFrameData> frame);
    //! Adds the resolved image, or the film without one, to the still mean.
    [[nodiscard]] std::expected<void, Core::Error> recordStillMean(NoorRHI::CommandList& list, const NoorRHI::Image* resolved);
    [[nodiscard]] std::expected<void, Core::Error> recordPost(NoorRHI::CommandList& list, NoorRHI::Ptr<Shaders::WavefrontFrameData> frame,
                                                              const RendererSettings& settings, NoorRHI::float2 jitter);

    NoorRHI::Device* device = nullptr;
    RendererSettings settings;
    RendererSettings frameSettings;
    bool restartPending = true;
    bool sceneBaking = false;
    //! The last frame with a change of the image, from which a realtime view waits stillSettle before it converges.
    std::chrono::steady_clock::time_point lastChange;
    bool converging = false;
    NoorRHI::Buffer<NoorRHI::float4> stillMean;
    //! The final images that stillMean holds; zero while the view moves.
    std::uint32_t stillFrames = 0;
    WavefrontPathTracer pathTracer;
    VisibilityBuffer visibility;
    VisibilityBuffer solidVisibility;
    GaussianSplats splats;
    //! The splat image of the last traced frame goes over the film, also after accumulation completes.
    bool splatted = false;
    const NoorRHI::Image* sharedOutput = nullptr;
    bool sharedWritten = false;
    //! The last frame traced nothing, as its kernels still compile in the background.
    bool compilingKernels = false;
    bool traced = false;
    ToneMap toneMap;
    Gpu::CameraBuffers camera;
    std::shared_ptr<PipelineCache> pipelines;
    NoorRHI::Image display;
    //! The display size that the next record opens.
    std::optional<std::array<std::uint32_t, 2>> pendingDisplay;
    //! True while the still mean holds the denoised film; the next traced frame clears it.
    bool filmDenoised = false;
    DlssRr dlssRr;
    //! Set for each DLSS-RR runtime that failed; the frames go without a denoiser until the denoiser setting changes, so the view keeps rendering.
    bool dlssRrFailed = false;
    //! The camera of the previous frame, for the motion of DLSS-RR.
    NoorRHI::Buffer<Shaders::CameraRecord> previousCamera;
    Shaders::CameraRecord lastCamera{};
    bool hasLastCamera = false;
    //! DLSS-RR drops its history after a resize, a settings change or a camera cut; a camera move keeps it.
    bool historyPending = true;
    bool filmContinues = false;
    //! True while the history of DLSS-RR holds the last denoised film alone, whose camera is filmCamera.
    bool filmHistory = false;
    Shaders::CameraRecord filmCamera{};
    std::chrono::steady_clock::time_point lastFrame;
    std::uint32_t frameIndex = 0;
    std::uint32_t realtimeFrames = 0;
    GpuProfiler* profiler = nullptr;
};

}
