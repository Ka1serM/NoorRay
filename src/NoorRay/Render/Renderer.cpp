#include "NoorRay/Render/Renderer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <utility>

#include "NoorRay/Shaders/Denoise/DenoiseRecords.h"
#include "NoorRay/Shaders/Display/DisplayRecords.h"
#include "NoorRay/Shaders/Raster/RasterRecords.h"
#include "NoorRayShadersVariants.h"

namespace NoorRay::Render {

namespace {

constexpr Scene::Change restartingChanges = Scene::lightingChanges | Scene::Change::Camera;
//! A realtime view converges after this long without a change, so that the redraws between the events of a slow camera move stay realtime.
constexpr std::chrono::milliseconds stillSettle{200};

float halton(std::uint32_t index, const std::uint32_t base) {
    float result = 0.0f;
    float fraction = 1.0f / static_cast<float>(base);
    for (++index; index > 0; index /= base, fraction /= static_cast<float>(base))
        result += fraction * static_cast<float>(index % base);
    return result;
}

//! The raster sample of a frame: the pixel centre without accumulation, else a Halton (2, 3) point, the same estimator as a jittered traced primary ray.
NoorRHI::float2 rasterJitter(const bool accumulate, const std::uint32_t frame) {
    if (!accumulate)
        return {0.5f, 0.5f};
    return {halton(frame, 2), halton(frame, 3)};
}

std::uint32_t scaled(const std::uint32_t size, const float scale) {
    return std::max(static_cast<std::uint32_t>(std::lround(size * scale)), 1u);
}
}

std::expected<void, Core::Error> Renderer::open(NoorRHI::Device& openedDevice, const std::uint32_t width, const std::uint32_t height,
                                                const std::shared_ptr<PipelineCache>& sharedPipelines) {
    device = &openedDevice;
    pipelines = sharedPipelines ? sharedPipelines : std::make_shared<PipelineCache>();
    if (auto opened = pathTracer.open(*device, pipelines); !opened)
        return opened;
    if (auto opened = Core::check(previousCamera.open(*device, 1)); !opened)
        return opened;
    return resize(width, height);
}

std::expected<void, Core::Error> Renderer::resize(const std::uint32_t width, const std::uint32_t height) {
    if (!device)
        return Core::fail(Core::ErrorCode::InvalidState, "the renderer is not open");
    pendingDisplay.reset();
    if (display && display.getWidth() == width && display.getHeight() == height)
        return {};
    restartPending = true;
    historyPending = true;
    filmHistory = false;
    //! With a film open, the next record frees it first and the display after that, so the old and the new film are never open together.
    pendingDisplay = {width, height};
    if (getRenderWidth() != 0)
        return {};
    return openDisplay();
}

std::expected<void, Core::Error> Renderer::openDisplay() {
    const NoorRHI::ImageDesc desc{
        .width = (*pendingDisplay)[0],
        .height = (*pendingDisplay)[1],
        .format = ToneMap::displayFormat,
        .usage = NoorRHI::ImageUsage::Sampled | NoorRHI::ImageUsage::Bindless | NoorRHI::ImageUsage::ColorAttachment,
        .name = "NoorRay display",
    };
    pendingDisplay.reset();
    //! The film follows at the next record, at the render size of its settings, so a scaled render never opens a film of the display size.
    return Core::check(display.open(*device, desc));
}

void Renderer::closeFilm() {
    pathTracer.close();
    visibility = {};
    splats = {};
    dlssRr = {};
    filmHistory = false;
    stillFrames = 0;
}

std::expected<void, Core::Error> Renderer::resizeFilm(const RendererSettings& frame, const bool splatsGaussians) {
    const bool upscales = frame.upscales();
    const std::uint32_t width = upscales ? scaled(display.getWidth(), frame.renderScale) : display.getWidth();
    const std::uint32_t height = upscales ? scaled(display.getHeight(), frame.renderScale) : display.getHeight();
    if (getRenderWidth() != width || getRenderHeight() != height) {
        restartPending = true;
        historyPending = true;
        filmHistory = false;
    }
    if (auto resized = pathTracer.resize(width, height); !resized)
        return resized;
    //! A pass that the settings turn off gives its memory back.
    if (frame.primaryVisibility != PrimaryVisibility::Raster)
        visibility = {};
    else if (auto resized = visibility.resize(*device, width, height); !resized)
        return resized;
    if (frame.primaryVisibility != PrimaryVisibility::Raster || !splatsGaussians)
        splats = {};
    else if (auto resized = splats.resize(*device, width, height); !resized)
        return resized;
    if (frame.denoiser == Denoiser::OpenDlssRr) {
        if (auto resized = dlssRr.resize(*device, width, height, display.getWidth(), display.getHeight()); !resized) {
            dlssRrFailed = true;
            return resized;
        }
    } else if ((settings.denoiser != Denoiser::OpenDlssRr || dlssRrFailed) && dlssRr.getColor()) {
        dlssRr = {};
    }
    return {};
}

const NoorRHI::Image* Renderer::getResolved(const RendererSettings& frame) const {
    if (frame.upscales())
        return &dlssRr.getOutput();
    return nullptr;
}

void Renderer::setSettings(const RendererSettings& changed) {
    if (changed.denoiser != settings.denoiser)
        dlssRrFailed = false;
    if (changed.changesImage(settings)) {
        restartPending = true;
        historyPending = true;
    }
    settings = changed;
}

std::expected<void, Core::Error> Renderer::recordSolidPreview(NoorRHI::CommandList& list, const Gpu::GpuScene& scene, const Scene::Camera& sceneCamera) {
    sharedWritten = false;
    if (!sharedOutput)
        return {};
    std::expected<bool, Core::Error> ready = pipelines->isReady(*device, *Shaders::solidPreview[0]);
    if (!ready || !*ready)
        return ready.transform([](bool) {});
    if (auto resized = solidVisibility.resize(*device, getWidth(), getHeight()); !resized)
        return resized;
    if (auto updated = camera.update(*device, sceneCamera, getWidth(), getHeight()); !updated)
        return updated;
    if (auto drawn = solidVisibility.record(*device, list, scene, camera.getRecord(), {0.0f, 0.0f}); !drawn)
        return drawn;
    auto pipeline = pipelines->get(*device, *Shaders::solidPreview[0]);
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    const Shaders::RasterRecord raster = solidVisibility.getRecord(scene, {0.0f, 0.0f}, true);
    const Shaders::SolidPreviewArguments arguments{
        .scene = scene.getRecord(),
        .camera = solidVisibility.getCamera(),
        .draws = raster.draws,
        .visibility = raster.visibility,
        .drawCount = raster.drawCount,
        .width = getWidth(),
        .height = getHeight(),
        .destination = sharedOutput->getStorageHandle(),
    };
    list.dispatch(**pipeline, {getWidth(), getHeight(), 1}, arguments);
    sharedWritten = true;
    return {};
}

std::string Renderer::getCompileNotice() const {
    if (compilingKernels)
        return "Compiling the kernels; the view is a solid preview until they are ready";
    switch (pathTracer.getCompilingReuse()) {
    case Reuse::Off:
        return {};
    case Reuse::Di:
        return "Compiling ReSTIR DI, rendering without ReSTIR until it is ready";
    case Reuse::Pt:
        return "Compiling ReSTIR PT, rendering without ReSTIR until it is ready";
    }
    return {};
}

bool Renderer::isComplete() const {
    return !restartPending && !compilingKernels && !sceneBaking && settings.maxSamples != 0
           && (getSampleCount() >= settings.maxSamples || pathTracer.isConverged());
}

void Renderer::setProfiler(GpuProfiler* timing) {
    profiler = timing;
    pathTracer.setProfiler(timing);
}

std::expected<void, Core::Error> Renderer::recordUpscaledCopy(NoorRHI::CommandList& list, NoorRHI::Buffer<NoorRHI::float4>& destination) {
    const NoorRHI::Image* resolved = getResolved(frameSettings);
    if (!resolved || !*resolved || destination.getSize() < std::size_t{getWidth()} * getHeight())
        return Core::fail(Core::ErrorCode::InvalidState, "there is no resolved image of the display size");
    auto pipeline = pipelines->get(*device, *Shaders::readImage[0]);
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    const Targets& targets = pathTracer.getTargets();
    const Shaders::ReadImageArguments arguments{.image = resolved->getSampledHandle(),
                                                .width = getWidth(),
                                                .height = getHeight(),
                                                .destination = destination.getPtr(),
                                                .film = targets.getOutput().getPtr(),
                                                .filmWidth = targets.getWidth(),
                                                .filmHeight = targets.getHeight()};
    list.dispatch(**pipeline, {getWidth(), getHeight(), 1}, arguments);
    return {};
}

std::expected<void, Core::Error> Renderer::recordPackedCopy(NoorRHI::CommandList& list, const NoorRHI::Image& image,
                                                            NoorRHI::Buffer<NoorRHI::uint2>& destination) {
    if (!image || destination.getSize() < std::size_t{image.getWidth()} * image.getHeight())
        return Core::fail(Core::ErrorCode::InvalidArgument, "the packed copy needs an image and a buffer of its size");
    auto pipeline = pipelines->get(*device, *Shaders::packImage[0]);
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    const Shaders::PackImageArguments arguments{
        .image = image.getStorageHandle(), .width = image.getWidth(), .height = image.getHeight(), .padding = 0, .destination = destination.getPtr()};
    list.dispatch(**pipeline, {image.getWidth(), image.getHeight(), 1}, arguments);
    return {};
}

std::expected<void, Core::Error> Renderer::recordSharedCopy(NoorRHI::CommandList& list, const NoorRHI::Image& resolved) {
    auto pipeline = pipelines->get(*device, *Shaders::writeImage[0]);
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    const Targets& targets = pathTracer.getTargets();
    const Shaders::WriteImageArguments arguments{
        .image = resolved.getSampledHandle(),
        .width = getWidth(),
        .height = getHeight(),
        .destination = sharedOutput->getStorageHandle(),
        .film = targets.getOutput().getPtr(),
        .filmWidth = targets.getWidth(),
        .filmHeight = targets.getHeight(),
    };
    list.dispatch(**pipeline, {getWidth(), getHeight(), 1}, arguments);
    return {};
}

std::expected<void, Core::Error> Renderer::recordDenoise(NoorRHI::CommandList& list, const NoorRHI::Ptr<Shaders::WavefrontFrameData> frame,
                                                         const RendererSettings& settings, const DenoisePass pass) {
    const bool film = denoisesFilm(settings);
    const bool reconstructs = settings.denoiser == Denoiser::OpenDlssRr;
    const auto guide = [reconstructs](const NoorRHI::Image& image) { return reconstructs ? image.getStorageHandle() : NoorRHI::StorageTextureHandle{}; };
    const Shaders::DenoiseArguments arguments{
        .frame = frame,
        .previousCamera = previousCamera.getPtr(),
        .filmSums = film ? pathTracer.getTargets().getFilmSums().getPtr() : NoorRHI::Ptr<float>{},
        .color = guide(dlssRr.getColor()),
        .diffuseAlbedo = guide(dlssRr.getDiffuseAlbedo()),
        .specularAlbedo = guide(dlssRr.getSpecularAlbedo()),
        .normals = guide(dlssRr.getNormals()),
        .roughness = guide(dlssRr.getRoughness()),
        .depth = guide(dlssRr.getDepth()),
        .reconstructMotion = guide(dlssRr.getMotion()),
        .specularHitDistance = guide(dlssRr.getSpecularHitDistance()),
        .flags = (reconstructs ? Shaders::denoiseFlagReconstruct : 0u) | (film ? Shaders::denoiseFlagFilm : 0u),
    };
    static constexpr std::array names{"denoisePrepare", "denoiseGather", "denoiseComposite"};
    const std::array entries{Shaders::denoisePrepare[0], Shaders::denoiseGather[0], Shaders::denoiseComposite[0]};
    const GpuScope scope(profiler, list, names[std::to_underlying(pass)]);
    auto pipeline = pipelines->get(*device, *entries[std::to_underlying(pass)]);
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    list.dispatch(**pipeline, {getRenderWidth(), getRenderHeight(), 1}, arguments);
    return {};
}

std::expected<void, Core::Error> Renderer::recordLightingClear(NoorRHI::CommandList& list) {
    auto pipeline = pipelines->get(*device, *Shaders::denoiseClear[0]);
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    const Targets& targets = pathTracer.getTargets();
    const Shaders::DenoiseClearArguments arguments{.lighting = targets.getLighting().getPtr(), .width = targets.getWidth(), .height = targets.getHeight()};
    list.dispatch(**pipeline, {targets.getWidth(), targets.getHeight(), 1}, arguments);
    return {};
}

std::expected<void, Core::Error> Renderer::recordFilmReconstruct(NoorRHI::CommandList& list, const NoorRHI::Ptr<Shaders::WavefrontFrameData> frame) {
    const Shaders::CameraRecord& record = camera.getRecord();
    list.pushLabel("Reconstruct film");
    auto denoised = recordDenoise(list, frame, frameSettings, DenoisePass::Prepare);
    if (denoised)
        denoised = recordDenoise(list, frame, frameSettings, DenoisePass::Composite);
    //! DLSS-RR denoises the whole film once; the next animation frame is new input, so it keeps the history of the last film.
    const bool continues = filmContinues && filmHistory;
    filmHistory = false;
    if (denoised) {
        const DlssRrFrame reconstruct{.view = DlssRrView::fromCamera(record), .reset = !continues};
        const GpuScope scope(profiler, list, "dlssRr");
        denoised = dlssRr.record(*device, list, reconstruct);
        if (!denoised)
            dlssRrFailed = true;
    }
    if (denoised) {
        filmHistory = true;
        filmCamera = record;
    }
    if (denoised) {
        stillFrames = 0;
        denoised = recordStillMean(list, &dlssRr.getOutput());
    }
    list.popLabel();
    filmDenoised = denoised.has_value();
    return denoised;
}

std::expected<void, Core::Error> Renderer::recordFilmDenoise(NoorRHI::CommandList& list) {
    if (!device || filmDenoised || !denoisesFilm(frameSettings) || pathTracer.getAccumulatedFrames() == 0)
        return {};
    if (auto denoised = recordFilmReconstruct(list, pathTracer.getFrame()); !denoised)
        return denoised;
    const GpuScope scope(profiler, list, "toneMap");
    return toneMap.record(*device, list, *getStillMean(), display, frameSettings.display, splatted ? &splats.getImage() : nullptr);
}

std::expected<void, Core::Error> Renderer::recordPost(NoorRHI::CommandList& list, const NoorRHI::Ptr<Shaders::WavefrontFrameData> frame,
                                                      const RendererSettings& settings, const NoorRHI::float2 jitter) {
    const Shaders::CameraRecord& record = camera.getRecord();
    list.pushLabel("Denoise");
    auto composited = recordDenoise(list, frame, settings, DenoisePass::Composite);
    list.popLabel();
    if (!composited || !settings.upscales())
        return composited;
    const auto now = std::chrono::steady_clock::now();
    const float frameTime = lastFrame == std::chrono::steady_clock::time_point{}
                                ? 16.6f
                                : std::clamp(std::chrono::duration<float, std::milli>(now - lastFrame).count(), 1.0f, 1000.0f);
    lastFrame = now;
    //! A frame of the realtime view replaces the history of the last film.
    filmHistory = false;
    const DlssRrFrame reconstruct{
        .jitter = jitter,
        .view = DlssRrView::fromCamera(record),
        .frameTime = frameTime,
        .reset = historyPending,
    };
    const GpuScope scope(profiler, list, "dlssRr");
    std::expected<void, Core::Error> recorded = dlssRr.record(*device, list, reconstruct);
    if (!recorded)
        dlssRrFailed = true;
    return recorded;
}

bool Renderer::waitsInBackground(const Scene::Camera& sceneCamera) const {
    return traced && settings.validated(sceneCamera.hasDepthOfField() || !sceneCamera.isRasterizable()).getWavefrontSettings().compilesInBackground;
}

std::expected<bool, Core::Error> Renderer::prepareNext(const Gpu::NextKernels& next, const Scene::Camera& sceneCamera) {
    if (!device)
        return Core::fail(Core::ErrorCode::InvalidState, "the renderer is not open");
    const RendererSettings frame = settings.validated(sceneCamera.hasDepthOfField() || !sceneCamera.isRasterizable());
    if (auto staged = pipelines->stageGraphCodes(*device, next.graphCodes, next.alphaGraphCodes, next.volumeCode); !staged)
        return std::unexpected(std::move(staged.error()));
    return pathTracer.isNextReady(next.content, frame.getWavefrontSettings());
}

std::expected<void, Core::Error> Renderer::record(NoorRHI::CommandList& list, Gpu::GpuScene& scene, const Scene::Camera& sceneCamera) {
    if (!device)
        return Core::fail(Core::ErrorCode::InvalidState, "the renderer is not open");
    if (auto set = pipelines->setGraphCodes(*device, scene.getMaterials().getGraphCodes(), scene.getMaterials().getAlphaGraphCodes()); !set)
        return set;
    pipelines->setVolumeGraphCode(scene.getVolumes().getGraphCode());
    //! Only changes from outside count here; the film resize of a switch to or from the accumulation restarts it too.
    sceneBaking = scene.isBaking();
    const bool changed = restartPending || sceneBaking || (scene.getLastChange() & restartingChanges) != Scene::Change::None;
    const auto now = std::chrono::steady_clock::now();
    if (changed || lastChange == std::chrono::steady_clock::time_point{})
        lastChange = now;
    RendererSettings wanted = settings;
    if (wanted.denoiser == Denoiser::OpenDlssRr && dlssRrFailed)
        wanted.denoiser = Denoiser::Off;
    //! A still view keeps the realtime pipeline and averages its final images, so ReSTIR, the denoiser and the film stay as they are.
    const RendererSettings frame = wanted.validated(sceneCamera.hasDepthOfField() || !sceneCamera.isRasterizable());
    converging = !frame.accumulate && frame.convergesWhenStill && frame.shading == Shading::PathTraced && !changed && now - lastChange >= stillSettle;
    frameSettings = frame;
    //! The kernels compile while the film, the denoiser, the raster pass and the emitters get ready.
    std::expected<bool, Core::Error> prepared = pathTracer.prepare(scene, frame.getWavefrontSettings());
    if (!prepared)
        return std::unexpected(std::move(prepared.error()));
    if (*prepared)
        restartPending = true;
    //! The frame that frees the old film draws nothing and the view keeps the old display; the next frame opens the new film in the freed memory.
    if (pendingDisplay && getRenderWidth() != 0) {
        closeFilm();
        sharedWritten = false;
        splatted = false;
        return {};
    }
    if (pendingDisplay)
        if (auto opened = openDisplay(); !opened)
            return opened;
    //! A frame in the background does not wait for the compiler, which would hold Blender's interface; it shows the solid preview meanwhile.
    compilingKernels = false;
    if (frame.getWavefrontSettings().compilesInBackground) {
        std::expected<CompileProgress, Core::Error> compiled = pathTracer.countCompiled();
        if (!compiled)
            return std::unexpected(std::move(compiled.error()));
        compilingKernels = !compiled->isDone();
    }
    if (compilingKernels)
        return recordSolidPreview(list, scene, sceneCamera);
    traced = true;
    if (auto resized = resizeFilm(frame, frame.getWavefrontSettings().splatsGaussians && scene.getGaussianCount() != 0); !resized)
        return resized;
    if (changed)
        restartPending = true;
    if (restartPending) {
        pathTracer.restartAccumulation();
        realtimeFrames = 0;
        stillFrames = 0;
        restartPending = false;
    }
    if (auto updated = camera.update(*device, sceneCamera, getRenderWidth(), getRenderHeight()); !updated)
        return updated;
    const bool denoises = frame.denoiser != Denoiser::Off;
    const bool resolves = frame.upscales();
    sharedWritten = false;
    if (sharedOutput && (sharedOutput->getWidth() != getWidth() || sharedOutput->getHeight() != getHeight()))
        return Core::fail(Core::ErrorCode::InvalidArgument, "the shared output is not at display size");
    if (!isComplete()) {
        //! Hero wavelengths only matter for dispersion; RGB paths carry no colour noise from them, as Cycles.
        const bool rgb = frame.shading == Shading::Raster || !scene.getContent().hasDispersion;
        Shaders::RasterRecord raster{.rgb = rgb ? 1u : 0u};
        WavefrontSettings wavefront = frame.getWavefrontSettings();
        //! Frames that share their temporal reservoirs keep a rare bright sample for many frames, which the still mean and the denoiser keep as a dot.
        if (converging)
            wavefront.reusesSamples = false;
        splatted = wavefront.splatsGaussians && scene.getGaussianCount() != 0;
        //! DLSS-RR needs one known sample position per frame: its own sequence, else the raster sequence.
        const NoorRHI::float2 jitter = frame.denoiser == Denoiser::OpenDlssRr ? dlssRr.getJitter(frameIndex) : rasterJitter(frame.accumulate, frameIndex);
        //! The raster draws the scene at its synced transforms, so the path tracer traces the primary rays of a scene that moves at their own times.
        if (frame.primaryVisibility == PrimaryVisibility::Raster && (frame.shading == Shading::Raster || !scene.moves())) {
            if (auto drawn = visibility.record(*device, list, scene, camera.getRecord(), jitter); !drawn)
                return drawn;
            raster = visibility.getRecord(scene, jitter, rgb);
            if (splatted)
                if (auto drawn = splats.record(*device, list, *pipelines, scene, camera.getRecord(), visibility.getDepth(), jitter); !drawn)
                    return drawn;
        }
        FilmHooks hooks;
        const bool film = denoisesFilm(frame);
        if (!film)
            pathTracer.closeFilmSums();
        if (film) {
            if (auto opened = pathTracer.openFilmSums(); !opened)
                return opened;
            if (pathTracer.getAccumulatedFrames() == 0) {
                if (auto cleared = recordLightingClear(list); !cleared)
                    return cleared;
                stillFrames = 0;
                //! The first frame keeps the motion to the last denoised film, which the DLSS-RR history of an animation holds.
                const Shaders::CameraRecord& before = filmHistory ? filmCamera : camera.getRecord();
                list.upload(previousCamera, std::span<const Shaders::CameraRecord>(&before, 1));
            }
            hooks.before = [&](NoorRHI::CommandList& hooked, const NoorRHI::Ptr<Shaders::WavefrontFrameData> traced) {
                return recordDenoise(hooked, traced, frame, DenoisePass::Gather);
            };
            if (frame.maxSamples != 0 && pathTracer.getAccumulatedFrames() + 1 >= frame.maxSamples)
                hooks.after = [&](NoorRHI::CommandList& hooked, const NoorRHI::Ptr<Shaders::WavefrontFrameData> traced) {
                    return recordFilmReconstruct(hooked, traced);
                };
        } else if (denoises || resolves) {
            const Shaders::CameraRecord& previous = hasLastCamera ? lastCamera : camera.getRecord();
            list.upload(previousCamera, std::span<const Shaders::CameraRecord>(&previous, 1));
            hooks.jitter = jitter;
            if (hasLastCamera && !frame.accumulate)
                hooks.previousCamera = previousCamera.getPtr();
            hooks.before = [&](NoorRHI::CommandList& hooked, const NoorRHI::Ptr<Shaders::WavefrontFrameData> traced) {
                return recordDenoise(hooked, traced, frame, DenoisePass::Prepare);
            };
            hooks.after = [&](NoorRHI::CommandList& hooked, const NoorRHI::Ptr<Shaders::WavefrontFrameData> traced) {
                return recordPost(hooked, traced, frame, jitter);
            };
        }
        //! Without a resolve the film is at display size, so its passes write the shared output directly.
        pathTracer.setSharedOutput(sharedOutput && !resolves ? sharedOutput->getStorageHandle() : NoorRHI::StorageTextureHandle{});
        filmDenoised = false;
        if (auto traced = pathTracer.record(list, scene, camera.getRecord(), wavefront, raster, hooks); !traced)
            return traced;
        if (sharedOutput && resolves)
            if (auto copied = recordSharedCopy(list, *getResolved(frame)); !copied)
                return copied;
        sharedWritten = sharedOutput != nullptr;
        lastCamera = camera.getRecord();
        hasLastCamera = true;
        if (denoises || resolves)
            historyPending = false;
        ++frameIndex;
        ++realtimeFrames;
        if (!converging && !film)
            stillFrames = 0;
        else if (converging)
            if (auto averaged = recordStillMean(list, getResolved(frame)); !averaged)
                return averaged;
    }
    const GpuScope scope(profiler, list, "toneMap");
    if (const NoorRHI::Buffer<NoorRHI::float4>* mean = getStillMean())
        return toneMap.record(*device, list, *mean, display, frame.display, splatted ? &splats.getImage() : nullptr);
    return toneMap.record(*device, list, pathTracer.getTargets().getOutput(), display, frame.display, splatted ? &splats.getImage() : nullptr,
                          getResolved(frame));
}

std::expected<void, Core::Error> Renderer::recordStillMean(NoorRHI::CommandList& list, const NoorRHI::Image* resolved) {
    const std::uint32_t width = getWidth();
    const std::uint32_t height = getHeight();
    const std::size_t size = std::size_t{width} * height;
    if (stillMean.getSize() != size) {
        stillMean = {};
        if (auto opened = Core::check(stillMean.open(*device, size)); !opened)
            return opened;
        stillFrames = 0;
    }
    auto pipeline = pipelines->get(*device, *Shaders::stillMean[0]);
    if (!pipeline)
        return std::unexpected(std::move(pipeline.error()));
    const Targets& targets = pathTracer.getTargets();
    const Shaders::StillMeanArguments arguments{
        .image = resolved ? resolved->getSampledHandle() : NoorRHI::TextureHandle{},
        .width = width,
        .height = height,
        .film = targets.getOutput().getPtr(),
        .filmWidth = targets.getWidth(),
        .filmHeight = targets.getHeight(),
        .mean = stillMean.getPtr(),
        .count = stillFrames,
        .shares = sharedOutput ? 1u : 0u,
        .destination = sharedOutput ? sharedOutput->getStorageHandle() : NoorRHI::StorageTextureHandle{},
        .upscaled = resolved ? 1u : 0u,
    };
    const GpuScope scope(profiler, list, "stillMean");
    list.dispatch(**pipeline, {width, height, 1}, arguments);
    ++stillFrames;
    return {};
}

}
