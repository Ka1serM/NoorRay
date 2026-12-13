#include "NoorRay/Render/Wavefront/WavefrontPathTracer.h"

#include <algorithm>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "NoorRay/Core/Hash.h"
#include "NoorRay/Core/Log.h"
#include "NoorRay/Render/Wavefront/BlueNoiseTable.h"
#include "NoorRay/Shaders/Wavefront/WavefrontRecords.h"
#include "NoorRayShadersVariants.h"

namespace NoorRay::Render {

namespace {

//! The neighbors of the spatial pass in each frame.
constexpr std::uint32_t restirNeighbors = 1;

//! A kind of the light path counts up to 63, so a limit of 63 or more never ends a path.
std::uint32_t kindBounces(const std::uint32_t limit) {
    return std::min(limit, 63u);
}

Gpu::SceneContent shadedContent(const Gpu::SceneContent& content, const WavefrontSettings& settings) {
    Gpu::SceneContent result = content;
    result.hasGaussians = content.hasGaussians && settings.tracesGaussians();
    if (!settings.rasterShading)
        return result;
    result.hasVolumes = false;
    result.hasDispersion = false;
    result.hasSubsurface = false;
    return result;
}

//! As Cycles, the last vertex traces one more ray: only it finds unsampled light and light that shadow rays cannot reach, as through glass.
bool tracesFinalRay(const WavefrontSettings& settings) {
    return !settings.rasterShading;
}

//! The kernels of a ReSTIR PT frame beside the shared ones, the slowest first.
constexpr std::array restirKernels{&Shaders::restirExtend,       &Shaders::restirShadeSurface, &Shaders::restirDirectLight,    &Shaders::restirShadow,
                                   &Shaders::restirShiftConnect, &Shaders::restirShiftFinish,  &Shaders::restirShiftReconnect, &Shaders::restirShiftShadow,
                                   &Shaders::restirBegin,        &Shaders::restirResolve,      &Shaders::restirTemporal,       &Shaders::restirSpatial};

VariantKey makeVariantKey(const Gpu::SceneContent& content, const WavefrontSettings& settings) {
    return VariantKey(shadedContent(content, settings), !settings.rasterShading && settings.gaussianShading == GaussianShading::Scattering);
}

VariantKey makeVariantKey(const Gpu::GpuScene& scene, const WavefrontSettings& settings) {
    return makeVariantKey(scene.getContent(), settings);
}

//! The kernels of a frame, the first frame's slowest first: the compile threads take them in order side by side.
std::vector<const NoorRHI::Shader*> listFrameKernels(const VariantKey& key, const KernelVariants& shade, const bool plain) {
    std::vector<const KernelVariants*> kernels;
    if (plain)
        kernels = {&Shaders::extend, &shade, &Shaders::directLight, &Shaders::shadow};
    else
        kernels.assign(restirKernels.begin(), restirKernels.end());
    kernels.insert(kernels.end(), {&Shaders::markActive, &Shaders::orderActive, &Shaders::finish, &Shaders::binPaths, &Shaders::binEmission, &Shaders::generate,
                                   &Shaders::regenerate, &Shaders::advance, &Shaders::buildSamples, &Shaders::radianceCacheResolve, &Shaders::accumulate});
    if (key.has(LinkConstant::HasSubsurface))
        kernels.push_back(&Shaders::shadeSubsurface);
    if (key.has(LinkConstant::HasVolumes)) {
        kernels.push_back(&Shaders::shadeMedium);
        kernels.push_back(&Shaders::lightMedium);
    }
    std::vector<const NoorRHI::Shader*> shaders;
    shaders.reserve(kernels.size() + 1);
    for (const KernelVariants* kernel : kernels)
        shaders.push_back(&key.select(*kernel));
    shaders.push_back(Shaders::evaluateFixedMaterials[0]);
    return shaders;
}

std::uint32_t divideUp(const std::uint64_t value, const std::uint64_t divisor) {
    return static_cast<std::uint32_t>((value + divisor - 1) / divisor);
}

//! The kernels that shade the hits of a wavefront iteration.
struct ShadeOptions {
    const KernelVariants* surfaces = nullptr;
    //! The ReSTIR PT kernels stream the light of the paths into the candidates of their pixels.
    const KernelVariants* directLight = &Shaders::directLight;
    const KernelVariants* shadow = &Shaders::shadow;
    bool media = false;
    bool shadows = true;
    bool regenerates = false;
    //! The graph programs with triangle lights whose shader next event estimation evaluates, and their light counts.
    std::span<const std::pair<std::uint32_t, std::uint32_t>> emitterPrograms;
    //! The slots of the next Extend, which OrderActive sorts.
    std::uint32_t orderedSlots = 0;
};

//! Records the dispatches of one frame. The first failure is kept, and every later step is skipped.
class FrameRecorder {
public:
    FrameRecorder(NoorRHI::Device& device, NoorRHI::CommandList& list, PipelineCache& pipelines, const VariantKey key, const Queues& queues,
                  const NoorRHI::Ptr<Shaders::WavefrontFrameData> frame, const std::uint32_t gridThreads, GpuProfiler* profiler)
        : device(device), list(list), pipelines(pipelines), key(key), queues(queues), frame(frame), gridThreads(gridThreads), profiler(profiler) {}

    void advance(const std::uint32_t parity, const std::uint32_t phase) { direct(Shaders::advance, 1, parity, phase); }

    void direct(const KernelVariants& variants, const std::uint32_t threads, const std::uint32_t parity = 0, const std::uint32_t bin = 0) {
        run(variants, threads, Shaders::WavefrontArguments{frame, parity, bin});
    }

    template <NoorRHI::GpuArguments Arguments>
    void run(const KernelVariants& variants, const std::uint32_t threads, const Arguments& arguments) {
        const NoorRHI::ComputePipeline* pipeline = find(variants);
        if (!pipeline)
            return;
        const GpuScope scope(profiler, list, key.select(variants).entryPoint);
        list.dispatch(*pipeline, NoorRHI::DispatchSize{threads, 1, 1}, arguments);
    }

    //! A stage over GPU-counted work that the last advance phase sized: no group when the count is zero, at most the fixed grid.
    void stage(const KernelVariants& variants, const std::uint32_t slot, const std::uint32_t parity, const std::uint32_t bin = 0) {
        stage(variants, slot, Shaders::WavefrontArguments{frame, parity, bin});
    }

    template <NoorRHI::GpuArguments Arguments>
        requires std::is_class_v<Arguments>
    void stage(const KernelVariants& variants, const std::uint32_t slot, const Arguments& arguments) {
        const NoorRHI::ComputePipeline* pipeline = find(variants);
        if (!pipeline)
            return;
        const GpuScope scope(profiler, list, key.select(variants).entryPoint);
        list.dispatchIndirect(*pipeline, queues.getGridDispatch(slot), arguments);
    }

    //! A stage over GPU-counted work: the fixed grid, whose threads stride over the count the kernel reads.
    void grid(const KernelVariants& variants, const std::uint32_t parity, const std::uint32_t bin = 0) { direct(variants, gridThreads, parity, bin); }

    //! A number would pick this overload over the parity one, so the arguments must be a record.
    template <NoorRHI::GpuArguments Arguments>
        requires std::is_class_v<Arguments>
    void grid(const KernelVariants& variants, const Arguments& arguments) {
        run(variants, gridThreads, arguments);
    }

    //! The material kernel of every surface bin over the shade queue; the kernels write disjoint slots, so they run together.
    void materials(const Queues& queues, const std::uint32_t parity) {
        if (!result)
            return;
        const GpuScope scope(profiler, list, "materials");
        list.beginConcurrent();
        for (std::uint32_t bin = Shaders::fixedMaterialBin; bin < queues.getBinCount() && result; ++bin) {
            std::expected<const NoorRHI::ComputePipeline*, Core::Error> pipeline = pipelines.getMaterial(device, bin - Shaders::fixedMaterialBin);
            if (!pipeline) {
                result = std::unexpected(std::move(pipeline.error()));
                break;
            }
            list.dispatchIndirect(**pipeline, queues.getBinDispatch(bin), Shaders::WavefrontArguments{frame, parity, bin});
        }
        list.endConcurrent();
    }

    //! The material kernels of the graph programs whose emission next event estimation evaluates at the light points; no other bin holds a shadow ray.
    void emission(const Queues& queues, const std::uint32_t parity, const std::span<const std::pair<std::uint32_t, std::uint32_t>> programs) {
        if (!result)
            return;
        const GpuScope scope(profiler, list, "emission");
        list.beginConcurrent();
        for (const auto& [program, count] : programs) {
            const std::uint32_t bin = Shaders::firstGraphBin + program;
            if (bin >= queues.getBinCount())
                continue;
            std::expected<const NoorRHI::ComputePipeline*, Core::Error> pipeline = pipelines.getMaterial(device, bin - Shaders::fixedMaterialBin);
            if (!pipeline) {
                result = std::unexpected(std::move(pipeline.error()));
                break;
            }
            list.dispatchIndirect(**pipeline, queues.getBinDispatch(bin), Shaders::WavefrontArguments{frame, parity, bin | Shaders::materialSourceEmission});
        }
        list.endConcurrent();
    }

    //! Extends the active paths; LightMedium then traces the fog light of the segments that Extend left in the slots.
    void extend(const std::uint32_t parity, const KernelVariants& kernel) {
        stage(kernel, Shaders::gridActive, parity);
        if (key.has(LinkConstant::HasVolumes))
            stage(Shaders::lightMedium, Shaders::gridActive, parity);
    }

    //! A wavefront iteration after Extend: bins the hits, shades them, traces the shadow rays, refills the free slots and swaps the queues.
    void shade(const std::uint32_t parity, const ShadeOptions& options) {
        advance(parity, Shaders::advanceBins);
        stage(Shaders::binPaths, Shaders::gridBinSource, parity, 0);
        if (options.media)
            stage(Shaders::shadeMedium, Shaders::gridMedium, parity, Shaders::mediumBin);
        materials(queues, parity);
        if (options.surfaces == &Shaders::shadeRaster)
            stage(*options.surfaces, Shaders::gridSurface, parity);
        else {
            stage(*options.surfaces, Shaders::gridActive, parity);
            if (key.has(LinkConstant::HasSubsurface))
                stage(Shaders::shadeSubsurface, Shaders::gridActive, parity);
            stage(*options.directLight, Shaders::gridActive, parity);
        }
        advance(parity, Shaders::advanceShadow);
        if (!options.emitterPrograms.empty()) {
            grid(Shaders::binEmission, parity);
            advance(parity, Shaders::advanceBins | Shaders::advanceSourceEmission);
            grid(Shaders::binPaths, parity, Shaders::advanceSourceEmission);
            emission(queues, parity, options.emitterPrograms);
            advance(parity, Shaders::advanceShadow);
        }
        if (options.shadows)
            stage(*options.shadow, Shaders::gridShadow, parity);
        if (!options.regenerates) {
            advance(parity, Shaders::advanceRegenerate | Shaders::advanceThenSwap);
        } else {
            advance(parity, Shaders::advanceRegenerate);
            stage(Shaders::regenerate, Shaders::gridFree, parity);
            advance(parity, Shaders::advanceSwap);
        }
        if (options.orderedSlots == 0)
            return;
        stage(Shaders::markActive, Shaders::gridActive, parity ^ 1u);
        direct(Shaders::orderActive, options.orderedSlots, parity ^ 1u);
    }

    std::expected<void, Core::Error> takeResult() { return std::move(result); }

private:
    const NoorRHI::ComputePipeline* find(const KernelVariants& variants) {
        if (!result)
            return nullptr;
        std::expected<const NoorRHI::ComputePipeline*, Core::Error> pipeline = pipelines.get(device, key.select(variants));
        if (!pipeline) {
            result = std::unexpected(std::move(pipeline.error()));
            return nullptr;
        }
        return *pipeline;
    }

    NoorRHI::Device& device;
    NoorRHI::CommandList& list;
    PipelineCache& pipelines;
    VariantKey key;
    const Queues& queues;
    NoorRHI::Ptr<Shaders::WavefrontFrameData> frame;
    std::uint32_t gridThreads;
    GpuProfiler* profiler;
    std::expected<void, Core::Error> result;
};

}

std::expected<void, Core::Error> WavefrontPathTracer::open(NoorRHI::Device& openedDevice, const std::shared_ptr<PipelineCache>& sharedPipelines) {
    device = &openedDevice;
    pipelines = sharedPipelines;
    if (auto opened = Core::check(cameraBuffer.open(*device, 1)); !opened)
        return opened;
    if (auto opened = Core::check(blueNoise.open(*device, blueNoiseTable.size())); !opened)
        return opened;
    blueNoiseUploaded = false;
    return Core::check(frameBuffer.open(*device, 1));
}

std::expected<void, Core::Error> WavefrontPathTracer::resize(const std::uint32_t width, const std::uint32_t height) {
    if (!device)
        return Core::fail(Core::ErrorCode::InvalidState, "the wavefront path tracer is not open");
    if (targets.getWidth() == width && targets.getHeight() == height)
        return {};
    accumulatedFrames = 0;
    return targets.open(*device, width, height);
}

std::expected<void, Core::Error> WavefrontPathTracer::reserve(const Capacity& needed) {
    if (needed.paths != capacity.paths)
        if (auto opened = pool.open(*device, needed.paths); !opened)
            return opened;
    if (needed != capacity)
        if (auto opened = queues.open(*device, needed.paths, needed.samples, needed.bins); !opened)
            return opened;
    capacity = needed;
    return {};
}

Shaders::WavefrontFrameData WavefrontPathTracer::makeFrame(const Gpu::GpuScene& scene, const WavefrontSettings& settings, const Shaders::RasterRecord& raster,
                                                           const bool regenerates, const std::uint32_t gridThreads, const FilmHooks& hooks,
                                                           const std::uint32_t extraSamples) const {
    const NoorRHI::float2 jitter = hooks.jitter;
    const std::uint32_t budget = settings.pathBudget != 0 ? settings.pathBudget : targets.getPixelCount();
    const std::uint64_t base = Core::combineHash(Core::hashSeed, settings.seed);
    const std::uint32_t sampling = samplingFrame(settings);
    const auto seed = static_cast<std::uint32_t>(Core::combineHash(base, sampling));
    //! Accumulations keep the scramble and mask slice of their seed; other frames take the next slice and rescramble when the slices wrap.
    const std::uint32_t epoch = settings.accumulate ? 0u : frameIndex;
    const auto patternSeed = static_cast<std::uint32_t>(Core::combineHash(base, epoch / blueNoiseSlices));
    const bool accumulate = settings.accumulate && accumulatedFrames > 0;
    //! The first frame of an accumulation counts the samples of every pixel from zero again.
    const bool restartsSamples = settings.accumulate && accumulatedFrames == 0;
    Shaders::QueueRecord queueRecord = queues.getRecord();
    queueRecord.gridThreads = gridThreads;
    return {
        .scene = scene.getRecord(),
        .camera = cameraBuffer.getPtr(),
        .pool = pool.getRecord(),
        .queues = queueRecord,
        .film = targets.getRecord(accumulate, settings.splitsLighting, settings.approximatesSpecular, settings.exposure),
        .settings = {std::clamp(settings.maxDepth, 1u, 255u) | std::min(settings.maxVolumeBounces, 15u) << 8, settings.rouletteStart, seed, patternSeed},
        .limits = {settings.indirectClamp, static_cast<float>(budget), jitter.x, jitter.y},
        .options = {sampling, epoch % blueNoiseSlices, restartsSamples ? 1u : 0u, regenerates ? 1u : 0u},
        .raster = raster,
        .filter = {std::max(settings.filterWidth, 0.0f), std::max(settings.directClamp, 0.0f),
                   settings.filterGlossy > 0.0f ? 1.0f / settings.filterGlossy : 0.0f, 0.0f},
        .bounces = {kindBounces(settings.maxDiffuseBounces), kindBounces(settings.maxGlossyBounces), kindBounces(settings.maxTransmissionBounces),
                    tracesFinalRay(settings) ? 1u : 0u},
        .lighting = {settings.lightTreeDepth, hooks.previousCamera ? extraSamples : 0u, 0, 0},
        .adaptive = adaptive ? Shaders::AdaptiveRecord{
                                               .active = activePixels[frameIndex & 1u].getPtr(),
                                               .lastActive = activePixels[(frameIndex + 1u) & 1u].getPtr(),
                                               .half = halfFilm.getPtr(),
                                               .threshold = settings.adaptiveThreshold,
                                               .minSamples = settings.adaptiveMinSamples,
                                               .maxSamples = settings.adaptiveMaxSamples,
                                               .odd = accumulatedFrames & 1u,
                                           }
                                         : Shaders::AdaptiveRecord{},
        .blueNoise = blueNoise.getPtr(),
        .previousCamera = hooks.previousCamera,
    };
}

std::expected<void, Core::Error> WavefrontPathTracer::beginAdaptive(NoorRHI::CommandList& list, const WavefrontSettings& settings) {
    collectAdaptive();
    if (accumulatedFrames == 0) {
        ++accumulation;
        converged = false;
    }
    adaptive = settings.accumulate && settings.adaptiveThreshold > 0.0f && settings.adaptiveMaxSamples > 0;
    if (!adaptive)
        return {};
    for (NoorRHI::Buffer<NoorRHI::Atomic<std::uint32_t>>& count : activePixels)
        if (!count)
            if (auto opened = Core::check(count.open(*device, 1)); !opened)
                return opened;
    if (halfFilm.getSize() != targets.getPixelCount())
        if (auto opened = Core::check(halfFilm.open(*device, targets.getPixelCount())); !opened)
            return opened;
    const NoorRHI::Atomic<std::uint32_t> zero{};
    list.upload(activePixels[frameIndex & 1u], std::span<const NoorRHI::Atomic<std::uint32_t>>(&zero, 1));
    return {};
}

std::expected<void, Core::Error> WavefrontPathTracer::endAdaptive(NoorRHI::CommandList& list) {
    if (!adaptive)
        return {};
    ActiveReadback& entry = activeReadbacks[frameIndex % activeReadbacks.size()];
    if (entry.pending)
        return {};
    if (!entry.readback)
        if (auto opened = Core::check(entry.readback.open(*device, 1)); !opened)
            return opened;
    list.download(activePixels[frameIndex & 1u], entry.readback);
    entry.accumulation = accumulation;
    entry.pending = true;
    return {};
}

void WavefrontPathTracer::collectAdaptive() {
    for (ActiveReadback& entry : activeReadbacks) {
        if (!entry.pending || !entry.readback.isReady())
            continue;
        entry.pending = false;
        auto values = entry.readback.read();
        if (values && entry.accumulation == accumulation && (*values)[0].value == 0)
            converged = true;
    }
}

std::expected<Shaders::RestirRecord, Core::Error> WavefrontPathTracer::beginRestir(const WavefrontSettings& settings) {
    const std::uint32_t pixels = targets.getPixelCount();
    if (restir.pixels != pixels) {
        restir = {};
        for (auto opened : {Core::check(restir.candidates.open(*device, pixels)), Core::check(restir.totals.open(*device, pixels)),
                            Core::check(restir.paths.open(*device, pixels)), Core::check(restir.early.open(*device, pixels)),
                            Core::check(restir.chosen.open(*device, pixels)), Core::check(restir.pending.open(*device, pixels)),
                            Core::check(restir.reservoirs.open(*device, pixels)), Core::check(restir.reservoirPixels.open(*device, pixels)),
                            Core::check(restir.shifts.open(*device, pixels)), Core::check(restir.shifted.open(*device, pixels)),
                            Core::check(restir.spatialReservoirs.open(*device, pixels)), Core::check(restir.spatialPixels.open(*device, pixels)),
                            Core::check(restir.spatialPaths.open(*device, pixels)), Core::check(restir.primaries.open(*device, pixels)),
                            Core::check(restir.primaryClosures.open(*device, pixels)), Core::check(restir.partners.open(*device, pixels))})
            if (!opened) {
                restir = {};
                return std::unexpected(std::move(opened.error()));
            }
        restir.pixels = pixels;
        restir.nextFrame = 0;
    }
    const bool temporal = settings.reusesSamples && !settings.accumulate;
    //! An accumulation would count a kept sample of high weight in many frames, so the temporal pass runs only for frames that are not accumulated.
    const bool history = temporal && restir.nextFrame == frameIndex && frameIndex > 0;
    restir.nextFrame = temporal ? frameIndex + 1 : 0;
    return Shaders::RestirRecord{
        .candidates = restir.candidates.getPtr(),
        .totals = restir.totals.getPtr(),
        .paths = restir.paths.getPtr(),
        .early = restir.early.getPtr(),
        .chosen = restir.chosen.getPtr(),
        .pending = restir.pending.getPtr(),
        .reservoirs = restir.reservoirs.getPtr(),
        .reservoirPixels = restir.reservoirPixels.getPtr(),
        .shifts = restir.shifts.getPtr(),
        .shifted = restir.shifted.getPtr(),
        .spatialReservoirs = restir.spatialReservoirs.getPtr(),
        .spatialPixels = restir.spatialPixels.getPtr(),
        .spatialPaths = restir.spatialPaths.getPtr(),
        .primaries = restir.primaries.getPtr(),
        .primaryClosures = restir.primaryClosures.getPtr(),
        .partners = restir.partners.getPtr(),
        .enabled = 1,
        .seed = static_cast<std::uint32_t>(Core::combineHash(Core::combineHash(Core::hashSeed, 0x7e5717u), samplingFrame(settings))),
        .spatial = settings.reusesNeighbors ? 1u : 0u,
        .radius = settings.reuseRadius,
        .temporal = temporal ? (history ? 2u : 1u) : 0u,
        .neighbors = restirNeighbors,
    };
}

std::expected<Shaders::RadianceCacheRecord, Core::Error> WavefrontPathTracer::beginRadianceCache(const Gpu::GpuScene& scene,
                                                                                                 const WavefrontSettings& settings) {
    if (!settings.radianceCache || settings.rasterShading)
        return Shaders::RadianceCacheRecord{};
    if (auto reserved = radianceCache.reserve(*device, capacity.paths, scene.getLightLayout()); !reserved)
        return std::unexpected(std::move(reserved.error()));
    return radianceCache.makeRecord(cameraPosition);
}

std::expected<void, Core::Error> WavefrontPathTracer::record(NoorRHI::CommandList& list, Gpu::GpuScene& scene, const Shaders::CameraRecord& camera,
                                                             const WavefrontSettings& settings, const Shaders::RasterRecord& raster, const FilmHooks& hooks) {
    if (!device)
        return Core::fail(Core::ErrorCode::InvalidState, "the wavefront path tracer is not open");
    if (settings.splitsLighting) {
        if (auto opened = targets.openLightingSplit(*device); !opened)
            return opened;
    } else if (!targets.getFilmSums()) {
        targets.closeLightingSplit();
    }
    if (auto selected = scene.setLightTree(settings.lightTree); !selected)
        return selected;
    list.upload(cameraBuffer, std::span<const Shaders::CameraRecord>(&camera, 1));
    cameraPosition = {camera.cameraToWorld[0].w, camera.cameraToWorld[1].w, camera.cameraToWorld[2].w};
    //! Reservoir Splatting traces one RGB path per pixel from the traced primary hit; a scene that moves has no ReSTIR PT, as a shift lacks the shutter time.
    const bool restirs = restirActive && settings.reuse == Reuse::Pt && !settings.rasterShading && !scene.moves();
    WavefrontSettings traced = settings;
    Shaders::RasterRecord tracedRaster = raster;
    FilmHooks tracedHooks = hooks;
    if (restirs) {
        traced.pathBudget = 0;
        traced.adaptiveThreshold = 0.0f;
        tracedRaster.rgb = 1;
        tracedHooks.jitter = {-1.0f, -1.0f};
    } else {
        traced.reuse = Reuse::Off;
    }
    if (auto begun = beginAdaptive(list, traced); !begun)
        return begun;
    if (auto recorded = recordWavefront(list, scene, traced, tracedRaster, tracedHooks); !recorded)
        return recorded;
    if (auto ended = endAdaptive(list); !ended)
        return ended;
    ++frameIndex;
    ++accumulatedFrames;
    if (!settings.accumulate)
        accumulatedFrames = 0;
    return {};
}

std::expected<void, Core::Error> WavefrontPathTracer::resolveFilm(NoorRHI::CommandList& list, const VariantKey& key, const std::uint32_t gridThreads,
                                                                  const FilmHooks& hooks) {
    if (hooks.before)
        if (auto recorded = hooks.before(list, frameBuffer.getPtr()); !recorded)
            return recorded;
    FrameRecorder recorder(*device, list, *pipelines, key, queues, frameBuffer.getPtr(), gridThreads, profiler);
    recorder.grid(Shaders::accumulate, 0);
    if (auto recorded = recorder.takeResult(); !recorded)
        return recorded;
    if (hooks.after)
        return hooks.after(list, frameBuffer.getPtr());
    return {};
}

//! The material kernel of each graph with varying emission bakes the emission of its triangle lights when the camera or the scene changes.
std::expected<void, Core::Error> WavefrontPathTracer::bakeEmitters(NoorRHI::CommandList& list, const Gpu::GpuScene& scene) {
    const std::span<const std::pair<std::uint32_t, std::uint32_t>> programs = scene.getEmitterPrograms();
    if (programs.empty() || (accumulatedFrames != 0 && scene.getLastChange() == Scene::Change::None))
        return {};
    const GpuScope scope(profiler, list, "emitters");
    list.beginConcurrent();
    for (const auto& [program, count] : programs) {
        std::expected<const NoorRHI::ComputePipeline*, Core::Error> pipeline = pipelines->getMaterial(*device, program + 1);
        if (!pipeline) {
            list.endConcurrent();
            return std::unexpected(std::move(pipeline.error()));
        }
        const NoorRHI::DispatchSize size{std::min(count, Shaders::emitterRowThreads), divideUp(count, Shaders::emitterRowThreads), 1};
        list.dispatch(**pipeline, size,
                      Shaders::WavefrontArguments{frameBuffer.getPtr(), 0, (Shaders::firstGraphBin + program) | Shaders::materialSourceEmitters});
    }
    list.endConcurrent();
    return {};
}

//! A path slot is about 310 bytes; the pool grows to the budget within an eighth of device memory, as a smaller pool runs a second round.
std::uint32_t WavefrontPathTracer::getPoolCapacity(const WavefrontSettings& settings, const std::uint32_t budget) const {
    if (settings.poolCapacity != 0)
        return settings.poolCapacity;
    //! A browser does not tell the memory of the GPU, so the web takes the middle pool, which keeps the WebGPU heap below about 800 MB.
    const std::uint64_t memory = device->getInfo().memoryBytes;
    if (memory == 0)
        return 1u << 20;
    const std::uint64_t gigabytes = memory >> 30;
    const std::uint32_t tier = gigabytes >= 7 ? 1u << 21 : gigabytes >= 3 ? 1u << 20 : 1u << 19;
    return std::max(tier, static_cast<std::uint32_t>(std::min<std::uint64_t>(budget, memory / 8 / 310)));
}

void WavefrontPathTracer::prefetchKernels(const VariantKey& key, const KernelVariants& shade, const bool plain, const bool restirs) {
    const Prefetched wanted{key.getMask(), &shade, plain, restirs};
    if (std::exchange(prefetched, wanted) == wanted)
        return;
    firstKernels = listFrameKernels(key, shade, plain);
    //! A kernel that fails here fails again where the frame gets it, which reports it.
    for (const NoorRHI::Shader* shader : firstKernels)
        static_cast<void>(pipelines->isReady(*device, *shader));
    if (plain && restirs)
        for (const KernelVariants* kernel : restirKernels)
            static_cast<void>(pipelines->isReady(*device, key.select(*kernel)));
}

std::expected<CompileProgress, Core::Error> WavefrontPathTracer::countCompiled() {
    CompileProgress progress;
    for (const NoorRHI::Shader* shader : firstKernels) {
        std::expected<bool, Core::Error> ready = pipelines->isReady(*device, *shader);
        if (!ready)
            return std::unexpected(std::move(ready.error()));
        ++progress.total;
        progress.ready += *ready ? 1u : 0u;
    }
    pipelines->countMaterials(*device, progress);
    return progress;
}

std::expected<bool, Core::Error> WavefrontPathTracer::isNextReady(const Gpu::SceneContent& content, const WavefrontSettings& settings) {
    if (!device)
        return Core::fail(Core::ErrorCode::InvalidState, "the wavefront path tracer is not open");
    const KernelVariants& shade = settings.rasterShading ? Shaders::shadeRaster : Shaders::shadeSurface;
    bool ready = true;
    //! Every kernel is asked, so that all of them compile side by side.
    for (const NoorRHI::Shader* shader : listFrameKernels(makeVariantKey(content, settings), shade, true)) {
        std::expected<bool, Core::Error> compiled = pipelines->isReady(*device, *shader, true);
        if (!compiled)
            return std::unexpected(std::move(compiled.error()));
        ready = ready && *compiled;
    }
    CompileProgress materials;
    pipelines->countMaterials(*device, materials, true);
    return ready && materials.isDone();
}

std::expected<bool, Core::Error> WavefrontPathTracer::prepare(const Gpu::GpuScene& scene, const WavefrontSettings& settings) {
    if (!device)
        return Core::fail(Core::ErrorCode::InvalidState, "the wavefront path tracer is not open");
    const VariantKey key = makeVariantKey(scene, settings);
    const bool background = settings.compilesInBackground;
    const bool wanted = settings.reuse == Reuse::Pt && !settings.rasterShading && !scene.moves();
    const Reuse compiling = std::exchange(compilingReuse, Reuse::Off);
    //! Until ReSTIR is ready, a frame in the background traces without it, so its plain kernels come first.
    const KernelVariants& shade = settings.rasterShading ? Shaders::shadeRaster : Shaders::shadeSurface;
    prefetchKernels(key, shade, !wanted || (background && !restirActive), wanted);
    std::expected<CompileProgress, Core::Error> compiled = countCompiled();
    if (!compiled)
        return std::unexpected(std::move(compiled.error()));
    progress = *compiled;
    if (!wanted) {
        restirActive = false;
        return false;
    }
    //! Every frame checks, as a change of the scene can need other variants of the kernels.
    if (background)
        for (const KernelVariants* kernel : restirKernels) {
            std::expected<bool, Core::Error> ready = pipelines->isReady(*device, key.select(*kernel));
            if (!ready)
                return std::unexpected(std::move(ready.error()));
            if (!*ready) {
                compilingReuse = Reuse::Pt;
                restirActive = false;
                prefetchKernels(key, shade, true, true);
                return false;
            }
        }
    restirActive = true;
    if (compiling != Reuse::Pt)
        return false;
    Core::Log::info("ReSTIR PT is compiled; the path tracer switches to it and restarts the accumulation");
    return true;
}

//! The partly transparent surfaces that a path can pass beyond its bounces.
constexpr std::uint32_t transparentLayers = 8;

std::expected<void, Core::Error> WavefrontPathTracer::recordWavefront(NoorRHI::CommandList& list, Gpu::GpuScene& scene, const WavefrontSettings& settings,
                                                                      const Shaders::RasterRecord& raster, const FilmHooks& hooks) {
    const std::uint32_t pixels = targets.getPixelCount();
    const std::uint32_t budget = settings.pathBudget != 0 ? settings.pathBudget : pixels;
    const std::uint32_t samples = budget + pixels;
    const auto bins = static_cast<std::uint32_t>(Shaders::firstGraphBin + scene.getMaterials().getGraphCodes().size());
    //! The sample list has room for the extra samples of uncovered pixels; they stay within the pool, so all start in the first round.
    const Capacity needed{std::clamp(getPoolCapacity(settings, budget), 1u, samples), samples + pixels, bins};
    if (auto reserved = reserve(needed); !reserved)
        return reserved;

    const bool rasterShading = settings.rasterShading;
    //! Raster shading has no bounce, so the Gaussians it traces are emissive.
    const VariantKey key = makeVariantKey(scene, settings);
    //! A frame has about the budget in samples, so the rounds follow it; regeneration stays on while the samples can pass the pool.
    const std::uint32_t rounds = divideUp(budget, capacity.paths);
    const bool regenerates = samples > capacity.paths;
    const std::uint32_t maxDepth = rasterShading ? 1u : std::max(settings.maxDepth, 1u) + (tracesFinalRay(settings) ? 1u : 0u);
    const bool tracesAlpha = key.has(LinkConstant::HasAlphaTest) && !rasterShading;
    //! Shade lets a path through a partly transparent surface in an iteration of its own, as many as Cycles' default transparent bounces.
    const std::uint32_t iterations = (maxDepth + (tracesAlpha ? transparentLayers : 0u)) * rounds;
    const KernelVariants& shadeVariants = rasterShading ? Shaders::shadeRaster : Shaders::shadeSurface;
    const std::uint32_t gridThreads =
        std::min(std::max(settings.gridGroups, 1u), divideUp(capacity.paths, Shaders::wavefrontGroupSize)) * Shaders::wavefrontGroupSize;
    //! ReSTIR keeps one path per pixel and frame, so its frames take no extra samples.
    const bool extras = settings.reuse != Reuse::Pt && capacity.paths > budget;
    const std::uint32_t extraSamples = extras ? std::min(pixels, capacity.paths - budget) : 0u;
    Shaders::WavefrontFrameData frame = makeFrame(scene, settings, raster, regenerates, gridThreads, hooks, extraSamples);
    std::expected<Shaders::RadianceCacheRecord, Core::Error> cache = beginRadianceCache(scene, settings);
    if (!cache)
        return std::unexpected(std::move(cache.error()));
    frame.cache = *cache;
    const bool restirs = settings.reuse == Reuse::Pt;
    if (restirs) {
        std::expected<Shaders::RestirRecord, Core::Error> record = beginRestir(settings);
        if (!record)
            return std::unexpected(std::move(record.error()));
        frame.restir = *record;
    }
    const bool caches = settings.radianceCache && !rasterShading;
    if (!std::exchange(blueNoiseUploaded, true))
        list.upload(blueNoise, std::span<const std::uint32_t>(blueNoiseTable));
    list.upload(frameBuffer, std::span<const Shaders::WavefrontFrameData>(&frame, 1));
    if (auto baked = bakeEmitters(list, scene); !baked)
        return baked;

    FrameRecorder recorder(*device, list, *pipelines, key, queues, frameBuffer.getPtr(), gridThreads, profiler);
    list.pushLabel("Wavefront");
    if (caches && radianceCache.clearsCache())
        recorder.grid(Shaders::radianceCacheResolve, 0, Shaders::radianceCacheModeClear);
    if (restirs)
        recorder.grid(Shaders::restirBegin, 0);
    recorder.advance(0, Shaders::advanceReset);
    recorder.grid(Shaders::buildSamples, 0);
    recorder.advance(0, Shaders::advanceGenerate);
    recorder.stage(Shaders::generate, Shaders::gridActive, 0);

    const ShadeOptions shading{
        .surfaces = restirs ? &Shaders::restirShadeSurface : &shadeVariants,
        .directLight = restirs ? &Shaders::restirDirectLight : &Shaders::directLight,
        .shadow = restirs ? &Shaders::restirShadow : &Shaders::shadow,
        .media = key.has(LinkConstant::HasGaussians) || key.has(LinkConstant::HasVolumes),
        .shadows = !rasterShading,
        .regenerates = regenerates,
        .emitterPrograms = rasterShading ? std::span<const std::pair<std::uint32_t, std::uint32_t>>{} : scene.getEmitterPrograms(),
        .orderedSlots = capacity.paths,
    };
    std::uint32_t parity = 0;
    for (std::uint32_t iteration = 0; iteration < iterations; ++iteration, parity ^= 1u) {
        recorder.extend(parity, restirs ? Shaders::restirExtend : Shaders::extend);
        recorder.shade(parity, shading);
    }
    recorder.grid(Shaders::finish, parity);
    if (restirs)
        recorder.grid(Shaders::restirResolve, parity);
    if (restirs && frame.restir.temporal != 0)
        recorder.grid(Shaders::restirTemporal, 0);
    //! The spatial shifts run as wavefront jobs for the material kernels; the pixels pair up, so a round shifts the sample of each pixel once.
    if (restirs && settings.reusesNeighbors)
        for (std::uint32_t round = 0; round < restirNeighbors; ++round) {
            const std::uint32_t jobs = targets.getPixelCount();
            for (std::uint32_t base = 0; base < jobs; base += capacity.paths) {
                recorder.advance(0, Shaders::advanceReset);
                recorder.grid(Shaders::restirShiftConnect, 1, base | round << Shaders::restirRoundShift);
                recorder.advance(1, Shaders::advanceShadow);
                recorder.stage(Shaders::restirShiftShadow, Shaders::gridShadow, 1, base);
                recorder.advance(1, Shaders::advanceSwap);
                recorder.stage(Shaders::restirShiftReconnect, Shaders::gridActive, 0);
                recorder.advance(0, Shaders::advanceBins);
                recorder.stage(Shaders::binPaths, Shaders::gridBinSource, 0, 0);
                recorder.materials(queues, 0);
                recorder.advance(0, Shaders::advanceShadow);
                recorder.stage(Shaders::restirShiftFinish, Shaders::gridActive, 0, base);
            }
            recorder.grid(Shaders::restirSpatial, 0, round);
        }
    list.popLabel();
    if (caches) {
        list.pushLabel("SHaRC resolve");
        recorder.grid(Shaders::radianceCacheResolve, parity, Shaders::radianceCacheModeResolve);
        list.popLabel();
    }
    if (auto recorded = recorder.takeResult(); !recorded)
        return recorded;
    if (caches)
        radianceCache.end(cameraPosition);
    return resolveFilm(list, key, gridThreads, hooks);
}
}
