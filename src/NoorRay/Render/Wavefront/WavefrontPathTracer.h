#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <vector>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Resources/Buffer.h"
#include "NoorRHI/Resources/Readback.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Gpu/GpuScene.h"
#include "NoorRay/Render/GpuProfiler.h"
#include "NoorRay/Render/PipelineCache.h"
#include "NoorRay/Render/RadianceCache.h"
#include "NoorRay/Render/Targets.h"
#include "NoorRay/Render/VariantKey.h"
#include "NoorRay/Render/Wavefront/PathPool.h"
#include "NoorRay/Render/Wavefront/Queues.h"
#include "NoorRay/Shaders/Common/CameraRecords.h"
#include "NoorRay/Shaders/Restir/RestirRecords.h"

namespace NoorRay::Render {

//! Off leaves the Gaussians out of the traced rays, so the scene builds no Gaussian TLAS; the raster splats still draw them.
enum class GaussianShading : std::uint32_t { Off, Emissive, Scattering };
//! The reuse of the frames before: Pt renders the paths as the initial candidates of Reservoir Splatting; Di renders without reuse.
enum class Reuse : std::uint8_t { Off, Di, Pt };

struct WavefrontSettings {
    std::uint32_t maxDepth = 16;
    //! The volume scattering events after which a path ends, as Cycles' volume bounces: 0 renders single scattering.
    std::uint32_t maxVolumeBounces = 15;
    std::uint32_t rouletteStart = 3;
    float indirectClamp = 0.0f;
    //! The clamp of light that reaches the camera after no bounce, as Cycles' Direct Light clamp; 0 is off.
    float directClamp = 0.0f;
    //! Cycles' Diffuse, Glossy and Transmission bounces: a path whose count of the kind passes its limit ends at its next vertex but for the emission there.
    std::uint32_t maxDiffuseBounces = 1024;
    std::uint32_t maxGlossyBounces = 1024;
    std::uint32_t maxTransmissionBounces = 1024;
    //! Cycles' Filter Glossy: the blur that raises the roughness of glossy surfaces after scatters of small pdf; 0 is off.
    float filterGlossy = 0.0f;
    //! The width in pixels of the Blackman-Harris pixel filter, as Cycles' Pixel Filter; 0 is a box of one pixel.
    float filterWidth = 1.5f;
    //! The factor of the output, as Cycles' film exposure.
    float exposure = 1.0f;
    std::uint32_t pathBudget = 0;
    //! Picks the lights of a receiver by the SG light tree; false picks them by their power alone, as Cycles without its light tree.
    bool lightTree = true;
    //! The vertices below this depth pick their lights by the light tree, the deeper ones by power alone, which costs much less; all by default.
    std::uint32_t lightTreeDepth = ~0u;
    //! Cycles' Seed: another seed gives other random numbers in every frame.
    std::uint32_t seed = 0;
    bool accumulate = true;
    Reuse reuse = Reuse::Off;
    //! Reuse resamples the reservoirs of the previous frame too.
    bool reusesHistory = true;
    //! Reuse resamples a neighbor pixel in each frame, as the spatial pass of Reservoir Splatting.
    bool reusesNeighbors = true;
    //! ReSTIR PT resamples the reservoir of the pixel from the frame before while the accumulation goes on.
    bool reusesSamples = true;
    //! The gather radius of the spatial pass in pixels.
    float reuseRadius = 30.0f;
    bool radianceCache = false;
    //! The wavefront path tracer renders while the reuse kernels compile; false waits for them instead.
    bool compilesInBackground = true;
    bool rasterShading = false;
    //! The raster splat pass draws the Gaussians, so raster shading leaves them out of its rays.
    bool splatsGaussians = false;
    //! The film keeps diffuse and specular light apart for the denoiser.
    bool splitsLighting = false;
    //! The specular demodulation albedo is the EnvBRDFApprox2 guide of DLSS-RR.
    bool approximatesSpecular = false;
    GaussianShading gaussianShading = GaussianShading::Emissive;
    //! About 310 bytes per slot; 0 takes a slot per path of the budget where the memory of the device has room, and at least the pool that suits it.
    std::uint32_t poolCapacity = 0;
    //! Workgroups of the fixed grid that every wavefront stage dispatches, enough to fill the GPU; capped by the pool.
    std::uint32_t gridGroups = 2048;
    //! Cycles' Noise Threshold of an accumulation; 0 gives every pixel the most samples.
    float adaptiveThreshold = 0.0f;
    //! The samples of a pixel before it may stop, and the most it takes.
    std::uint32_t adaptiveMinSamples = 0;
    std::uint32_t adaptiveMaxSamples = 0;
    bool tracesGaussians() const { return gaussianShading != GaussianShading::Off && !splatsGaussians; }
    bool operator==(const WavefrontSettings&) const = default;
};

//! Passes around the film resolve: before sees the sums of this frame, after sees the accumulated mean in the film output.
struct FilmHooks {
    using Pass = std::function<std::expected<void, Core::Error>(NoorRHI::CommandList&, NoorRHI::Ptr<Shaders::WavefrontFrameData>)>;
    Pass before;
    Pass after;
    //! The sub-pixel position in [0, 1) of every primary ray of the frame; negative is a random position per sample.
    NoorRHI::float2 jitter{-1.0f, -1.0f};
    //! The camera of the last realtime frame; the pixels outside its film take extra samples. Null turns that off.
    NoorRHI::Ptr<Shaders::CameraRecord> previousCamera;
};

//! Spectral wavefront path tracing with inline ray queries. One record call traces one frame of the path budget into the film; every count stays on the GPU.
class WavefrontPathTracer {
public:
    //! The pipelines may be shared with other path tracers on the device, so each kernel compiles once. The film opens at the first resize.
    [[nodiscard]] std::expected<void, Core::Error> open(NoorRHI::Device& device, const std::shared_ptr<PipelineCache>& pipelines);
    [[nodiscard]] std::expected<void, Core::Error> resize(std::uint32_t width, std::uint32_t height);
    //! A change of the camera or the lighting also drops the ReSTIR history: the temporal pass reuses the reservoir of the same pixel without reprojection.
    void restartAccumulation() {
        accumulatedFrames = 0;
        restir.nextFrame = 0;
    }
    //! True once a frame of this accumulation found every pixel below the noise threshold; it is known some frames later.
    bool isConverged() const { return converged; }
    //! Times every kernel into the profiler; null stops the timing.
    void setProfiler(GpuProfiler* timing) { profiler = timing; }

    [[nodiscard]] std::expected<void, Core::Error> record(NoorRHI::CommandList& list, Gpu::GpuScene& scene, const Shaders::CameraRecord& camera,
                                                          const WavefrontSettings& settings, const Shaders::RasterRecord& raster, const FilmHooks& hooks = {});

    const Targets& getTargets() const { return targets; }
    void setSharedOutput(const NoorRHI::StorageTextureHandle image) { targets.setShared(image); }
    std::uint32_t getAccumulatedFrames() const { return accumulatedFrames; }
    [[nodiscard]] std::expected<void, Core::Error> openFilmSums() { return targets.openFilmSums(*device); }
    void closeFilmSums() { targets.closeFilmSums(); }
    //! Frees the targets, the path pool, the queues and the reservoirs, which all have the film size; the next record opens them again.
    void close() {
        targets = {};
        pool = {};
        queues = {};
        capacity = {};
        restir = {};
        accumulatedFrames = 0;
    }
    //! The record of the last traced frame, which the film passes after it read.
    NoorRHI::Ptr<Shaders::WavefrontFrameData> getFrame() const { return frameBuffer.getPtr(); }
    //! The reuse whose kernels still compile in the background; until they are ready the frames render without reuse.
    Reuse getCompilingReuse() const { return compilingReuse; }
    //! A frame in the background leaves ReSTIR PT off until its kernels are compiled; true when ReSTIR PT turns on, so accumulation restarts.
    [[nodiscard]] std::expected<bool, Core::Error> prepare(const Gpu::GpuScene& scene, const WavefrontSettings& settings);
    //! The kernels of the next frame and the material kernels that are compiled; call it after prepare.
    [[nodiscard]] std::expected<CompileProgress, Core::Error> countCompiled();
    //! The kernels of the next frame and the material kernels that are compiled, at the last prepare.
    CompileProgress getCompileProgress() const { return progress; }
    //! Starts the kernels of a frame of the content with the graph codes staged in the pipeline cache; true once they are all compiled.
    [[nodiscard]] std::expected<bool, Core::Error> isNextReady(const Gpu::SceneContent& content, const WavefrontSettings& settings);

private:
    struct Capacity {
        std::uint32_t paths = 0;
        std::uint32_t samples = 0;
        std::uint32_t bins = 0;
        bool operator==(const Capacity&) const = default;
    };

    std::uint32_t getPoolCapacity(const WavefrontSettings& settings, std::uint32_t budget) const;
    [[nodiscard]] std::expected<void, Core::Error> reserve(const Capacity& needed);
    [[nodiscard]] std::expected<void, Core::Error> recordWavefront(NoorRHI::CommandList& list, Gpu::GpuScene& scene, const WavefrontSettings& settings,
                                                                   const Shaders::RasterRecord& raster, const FilmHooks& hooks);
    //! Starts the kernels of a wavefront frame in the background beside the material kernels, so the first frame waits for the slowest, not their sum.
    void prefetchKernels(const VariantKey& key, const KernelVariants& shade, bool plain, bool restirs);
    //! Opens the SHaRC cache for this frame; an empty record when it is off.
    [[nodiscard]] std::expected<Shaders::RadianceCacheRecord, Core::Error> beginRadianceCache(const Gpu::GpuScene& scene, const WavefrontSettings& settings);
    [[nodiscard]] std::expected<void, Core::Error> bakeEmitters(NoorRHI::CommandList& list, const Gpu::GpuScene& scene);
    [[nodiscard]] std::expected<void, Core::Error> resolveFilm(NoorRHI::CommandList& list, const VariantKey& key, std::uint32_t gridThreads,
                                                               const FilmHooks& hooks);
    Shaders::WavefrontFrameData makeFrame(const Gpu::GpuScene& scene, const WavefrontSettings& settings, const Shaders::RasterRecord& raster, bool regenerates,
                                          std::uint32_t gridThreads, const FilmHooks& hooks, std::uint32_t extraSamples) const;
    //! Opens the buffers of adaptive sampling and clears the count of active pixels of this frame.
    [[nodiscard]] std::expected<void, Core::Error> beginAdaptive(NoorRHI::CommandList& list, const WavefrontSettings& settings);
    //! Copies the count of active pixels of this frame, so that a later frame knows when none took samples.
    [[nodiscard]] std::expected<void, Core::Error> endAdaptive(NoorRHI::CommandList& list);
    void collectAdaptive();
    //! Opens the per pixel buffers of ReSTIR PT and fills its record of the frame.
    [[nodiscard]] std::expected<Shaders::RestirRecord, Core::Error> beginRestir(const WavefrontSettings& settings);

    //! The per pixel buffers of Reservoir Splatting.
    struct RestirBuffers {
        NoorRHI::Buffer<NoorRHI::float4> candidates;
        NoorRHI::Buffer<NoorRHI::float4> totals;
        NoorRHI::Buffer<Shaders::RestirReconnection> paths;
        NoorRHI::Buffer<NoorRHI::float4> early;
        NoorRHI::Buffer<Shaders::RestirReconnection> chosen;
        NoorRHI::Buffer<Shaders::RestirPendingLight> pending;
        NoorRHI::Buffer<NoorRHI::float4> reservoirs;
        NoorRHI::Buffer<NoorRHI::float4> reservoirPixels;
        NoorRHI::Buffer<NoorRHI::float4> shifts;
        NoorRHI::Buffer<Shaders::RestirReconnection> shifted;
        NoorRHI::Buffer<NoorRHI::float4> spatialReservoirs;
        NoorRHI::Buffer<NoorRHI::float4> spatialPixels;
        NoorRHI::Buffer<Shaders::RestirReconnection> spatialPaths;
        NoorRHI::Buffer<NoorRHI::float4> primaries;
        NoorRHI::Buffer<Shaders::PackedClosure> primaryClosures;
        NoorRHI::Buffer<std::uint32_t> partners;
        std::uint32_t pixels = 0;
        //! The frame index after the last frame that kept its reservoirs, which the temporal pass of the next frame reuses.
        std::uint32_t nextFrame = 0;
    };

    struct ActiveReadback {
        NoorRHI::Readback<NoorRHI::Atomic<std::uint32_t>> readback;
        std::uint32_t accumulation = 0;
        bool pending = false;
    };

    NoorRHI::Device* device = nullptr;
    std::shared_ptr<PipelineCache> pipelines;
    //! The kernels that the last prefetch started.
    struct Prefetched {
        std::uint32_t mask = ~0u;
        const KernelVariants* shade = nullptr;
        bool plain = false;
        bool restirs = false;
        bool operator==(const Prefetched&) const = default;
    };
    Prefetched prefetched;
    PathPool pool;
    Queues queues;
    Targets targets;
    RadianceCache radianceCache;
    NoorRHI::Buffer<Shaders::CameraRecord> cameraBuffer;
    NoorRHI::Buffer<Shaders::WavefrontFrameData> frameBuffer;
    //! The spatiotemporal blue-noise mask of the path sampler, uploaded with the first frame.
    NoorRHI::Buffer<std::uint32_t> blueNoise;
    bool blueNoiseUploaded = false;
    Capacity capacity;
    std::uint32_t frameIndex = 0;
    std::uint32_t accumulatedFrames = 0;
    //! The frame the random numbers follow: an accumulation counts its own frames, repeating noise like Cycles without Animated Seed.
    std::uint32_t samplingFrame(const WavefrontSettings& settings) const { return settings.accumulate ? accumulatedFrames : frameIndex; }
    NoorRHI::float3 cameraPosition;
    GpuProfiler* profiler = nullptr;
    Reuse compilingReuse = Reuse::Off;
    //! The kernels that the next frame runs, from the last prefetch.
    std::vector<const NoorRHI::Shader*> firstKernels;
    CompileProgress progress;
    //! The next frame runs ReSTIR PT: its kernels are compiled, or the frame waits for them.
    bool restirActive = false;
    //! The pixels that took samples in this frame and in the frame before, by the parity of the frame index.
    std::array<NoorRHI::Buffer<NoorRHI::Atomic<std::uint32_t>>, 2> activePixels;
    NoorRHI::Buffer<NoorRHI::float4> halfFilm;
    RestirBuffers restir;
    std::array<ActiveReadback, 4> activeReadbacks;
    //! Counts the accumulations, so that a readback of an earlier one does not stop this one.
    std::uint32_t accumulation = 0;
    bool adaptive = false;
    bool converged = false;
};

}
