#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"
#include "NoorRay/Shaders/Common/Shared.h"
#include "NoorRay/Shaders/Restir/RestirRecords.h"
#if !defined(__SLANG__)
#include "NoorRay/Shaders/Common/GpuRecords.h"
#endif

NR_NAMESPACE_BEGIN

static const uint wavefrontGroupSize = 64u;
static const uint maxBinPartitions = 32u;

static const uint counterActive = 0u;
static const uint counterNextActive = 1u;
static const uint counterShadow = 2u;
static const uint counterNextShadow = 3u;
static const uint counterSamples = 4u;
static const uint counterSampleCursor = 5u;
static const uint counterFree = 6u;
//! The extra samples of the pixels that the last frame did not see.
static const uint counterExtra = 7u;
static const uint counterCount = 8u;

//! The indirect dispatches of the grid stages, which the advance phases size to the work counts; an empty stage launches no group.
static const uint gridActive = 0u;
static const uint gridBinSource = 1u;
static const uint gridSurface = 2u;
static const uint gridMedium = 3u;
static const uint gridShadow = 4u;
static const uint gridFree = 5u;
//! All binned paths, surfaces and media.
static const uint gridBinned = 6u;
static const uint gridSlotCount = 7u;

static const uint advanceBins = 0u;
static const uint advanceShadow = 1u;
static const uint advanceRegenerate = 2u;
static const uint advanceSwap = 3u;
static const uint advanceReset = 4u;
static const uint advanceGenerate = 5u;
//! Bit 9 runs the swap phase after the phase, which saves a dispatch when no stage runs between them.
static const uint advanceThenSwap = 1u << 9;
//! With bit 10 the bins phase reads the shadow rays to lights whose shader next event estimation evaluates.
static const uint advanceSourceEmission = 1u << 10;
//! Bit 11 sizes the regenerate stage after the phase; the free slots are known once the shade kernels ran.
static const uint advanceThenRegenerate = 1u << 11;

//! Bin 0 holds the Gaussian and volume hits; the surface hits follow in one bin per material program: the materials without a graph, then each graph.
static const uint mediumBin = 0u;
static const uint fixedMaterialBin = 1u;
static const uint firstGraphBin = 2u;
//! With this bit, the kernel of a graph bakes the emission of the triangle lights of its program instead.
static const uint materialSourceEmitters = 1u << 30;
//! With this bit, the kernel of a graph evaluates the emission at the light points of the shadow rays in its bin.
static const uint materialSourceEmission = 1u << 29;
//! The bits of the material source.
static const uint materialSourceMask = materialSourceEmitters | materialSourceEmission;
//! PathPoolRecord.pathBin of a slot whose shadow ray goes to a lightEmissionEvaluated light: this bit and the light index.
static const uint pathBinEmissionLight = 1u << 31;
//! PathPoolRecord.pathBin of a slot whose vertex asks DirectLight for its NEE: this bit and the directRequest flags.
static const uint pathBinDirectRequest = 1u << 29;
//! The vertex is a subsurface exit, which a Lambert lobe lights.
static const uint directRequestExit = 1u << 28;
static const uint directRequestBackfacing = 1u << 27;
//! The vertex waits for ShadeSubsurface, which keeps the light of the entry or moves it to the exit.
static const uint directRequestSubsurface = 1u << 25;
//! The low bits of a direct request keep the terminator lift of the vertex, as packTerminatorLift.
static const uint directRequestLiftMask = (1u << 24) - 1u;
//! The threads of one dispatch row of the emitter bake.
static const uint emitterRowThreads = 4096u * 64u;

//! A primary object id is the dense instance index of a mesh, or the cloud index with this bit for a Gaussian cloud.
static const uint objectIdGaussian = 1u << 31;

static const uint hitKindMesh = 0u;
static const uint hitKindGaussian = 1u;
static const uint hitKindVolume = 2u;
static const uint hitKindMiss = 3u;

static const uint pathFlagDelta = 1u << 8;
static const uint pathFlagSecondaryTerminated = 1u << 9;
static const uint pathFlagAlphaCandidate = 1u << 10;
static const uint pathFlagPrimarySample = 1u << 11;
//! The ray continues the camera ray behind smooth glass, so its hit is still the primary vertex whose guides the denoiser takes.
static const uint pathFlagGuideThrough = 1u << 12;
//! The most smooth glass surfaces that the guides pass through: the two sides of a pane, of a lens and of a glass case.
static const uint guideGlassLayers = 6u;
static const uint pathFlagNoMis = 1u << 13;
static const uint pathFlagRgb = 1u << 14;
static const uint pathFlagRasterPrimary = 1u << 15;
//! Bits 16 to 19 of the path flags count its volume scattering events.
static const uint pathVolumeShift = 16u;
static const uint pathVolumeMask = 0xfu << pathVolumeShift;
//! Bits 20 to 25 hold the light set of the last scattering vertex, whose lights it samples and whose emitter hits count.
static const uint pathLightSetShift = 20u;
static const uint pathLightSetMask = 0x3fu << pathLightSetShift;
//! A path of a cache update pixel, which feeds the SHaRC radiance cache at its vertices.
static const uint pathFlagCacheUpdate = 1u << 28;
//! The ray leaves the primary vertex, so its hit distance is the specular hit distance of the denoiser.
static const uint pathFlagGuideBounce = 1u << 26;
//! The modes of the radiance cache kernel.
static const uint radianceCacheModeResolve = 0u;
static const uint radianceCacheModeClear = 1u;
//! The primary AOVs of the path are those of the medium in front of its first surface, which later vertices keep.
static const uint pathFlagVolumeGuide = 1u << 29;
//! The ray after the last vertex or the volume bounce limit, as Cycles' terminate on next surface: it adds the light it finds and ends there.
static const uint pathFlagFinalRay = 1u << 30;
static const uint pathDepthMask = 0xffu;

//! The lighting split of a pixel for DLSS-RR: the sum of the specular primary hit distances and the sum of their weights.
static const uint lightingSpecularHit = 0u;
static const uint lightingStride = 2u;

//! One field per buffer, indexed by path slot. shadowRadiance is spectral and becomes RGB in Shadow.
struct PathPoolRecord {
    //! w is the packed ray cone.
    Ptr<float4> origin;
    //! w is the solid angle pdf of the sampled direction, 0 after a delta event.
    Ptr<float4> direction;
    Ptr<float4> throughput;
    Ptr<float4> radiance;
    //! Pixel, Sobol sample index, depth and flags, hero u (16 bits) and the 1/rate weight as half.
    Ptr<uint4> state;
    //! t, barycentrics, primitive or Gaussian.
    Ptr<uint4> hit;
    //! kind << 30 | instance, cloud or volume.
    Ptr<uint> hitInstance;
    Ptr<float4> shadowOrigin;
    Ptr<float4> shadowDirection;
    Ptr<float4> shadowRadiance;
    Ptr<uint> pathBin;
    //! The material of the hit, written by the material kernel of its bin.
    Ptr<PackedClosure> closures;
    //! The last scattering event and the Cycles bounce counts of the path, which the Light Path node reads; Wavefront/PathState.slang packs it.
    Ptr<uint2> lightPath;
    //! The smallest pdf of the scatter directions of the path, as Cycles' min_ray_pdf, from which Filter Glossy blurs.
    Ptr<float> minRayPdf;
    //! The packed light receiver of the vertex that the ray left (Lights/SgLighting.slang); the light tree pdf of MIS needs it.
    Ptr<uint4> receiver;
    uint capacity;
    //! Aligns directFlags and keeps the record at 144 bytes, so the uint4 fields after it in the frame stay 16-byte aligned.
    uint padding;
    //! The path flags of a vertex whose NEE Shade asked DirectLight for.
    Ptr<uint> directFlags;
    //! The light that SelectDirectLight picked for the NEE of the slot and its chance as float bits, or before Shade those of the light that the ray hit.
    Ptr<uint2> directLight;
};

//! The active and shadow queues alternate; the host passes the parity.
struct QueueRecord {
    AtomicPtr<uint> counters;
    //! binCounts and binCursors: the paths of each shade bin and the end of its range in shade, which the bins phase writes.
    AtomicPtr<uint> binCounts;
    AtomicPtr<uint> binCursors;
    Ptr<uint> active0;
    Ptr<uint> active1;
    Ptr<uint> shadow0;
    Ptr<uint> shadow1;
    Ptr<uint> shade;
    //! Slots of ended paths for Regenerate.
    Ptr<uint> free;
    //! Pixel (bit 31 marks its first sample) and Sobol index.
    Ptr<uint2> samples;
    //! The thread groups of the material kernel of each bin, three uints per bin, written with binCursors.
    Ptr<uint> binDispatch;
    uint binCount;
    uint sampleCapacity;
    //! The threads of the fixed grid that every stage dispatches; each thread strides over the stage's count by this.
    uint gridThreads;
    //! A bin key is a bin and the partition of the slot, slot >> binPartitionShift; the host picks the shift so a bin has at most maxBinPartitions.
    uint binPartitionShift;
    //! The thread groups of each grid stage, three uints per slot.
    Ptr<uint> gridDispatch;
    //! The paths of each bin key, bin-major, and its start in shade: a bin keeps its paths in partition order, so a material kernel reads nearby slots.
    AtomicPtr<uint> binKeyCounts;
    Ptr<uint> binKeyStarts;
    //! The rank of the slot among the paths of its bin key, from pushBin; BinPaths scatters with it and needs no atomics.
    Ptr<uint> binRanks;
    uint binPartitions;
    uint unused0;
};

//! The film of the wavefront path tracer. output is the displayed linear RGB.
struct FilmRecord {
    //! rgb sum and sample count per pixel, then per pixel the samples that saw nothing, filled with atomics while paths end.
    AtomicPtr<float> frame;
    //! The accumulated rgb sum and sample count.
    Ptr<float4> accumulated;
    Ptr<float4> output;
    Ptr<float4> albedo;
    Ptr<float4> normalDepth;
    Ptr<uint> objectIds;
    //! The adaptive error as float bits, credit, Sobol index base, the accumulated samples that saw no surface.
    Ptr<uint4> pixels;
    //! The lighting split for the denoiser, lightingStride atomic floats per pixel; used only when splitsLighting is 1.
    AtomicPtr<float> lighting;
    //! Per pixel the diffuse albedo and roughness, then the specular albedo, of the primary hit; written with lighting.
    Ptr<float4> demodulation;
    uint width;
    uint height;
    uint accumulate;
    uint splitsLighting;
    //! A storage image of the film size that another API shares; the passes that write output also write it when it is set.
    StorageTextureHandle shared;
    //! 1 when the specular demodulation albedo is the EnvBRDFApprox2 albedo that DLSS-RR takes.
    uint approximatesSpecular;
    //! The factor of the output.
    float exposure;
    uint padding;
    //! Per pixel of a realtime frame of a moving scene: the change over the shutter, and the depth and motion of the nearest hit; written with lighting.
    Ptr<float4> shutter;
    //! Per pixel of a denoised frame: the world offset of the primary hit to the frame before as three halves, then 1 when the hit set it.
    Ptr<uint2> motion;
    uint2 tailPadding;
};

//! The primary hits of the raster pass.
struct RasterRecord {
    //! The rasterized triangle id + 1 per pixel, 0 for no triangle.
    UintTextureHandle visibility;
    uint enabled;
    //! The sub-pixel position of the rasterized sample.
    float2 jitter;
    //! First triangle id and instance of each draw, sorted by first triangle.
    Ptr<uint2> draws;
    uint drawCount;
    //! The paths shade linear sRGB instead of spectral samples.
    uint rgb;
};

//! The SHaRC state of an update path: the cache entries of its last two vertices and their RGB weights; length ~0 stops the update.
struct RadianceCacheState {
    uint2 indices;
    float3 weight0;
    float3 weight1;
    uint length;
    //! The wavefront path tracer defers the scatter weight to the next vertex and keeps the NEE of the vertex in direct until Shadow resolves it.
    float3 pending;
    float3 direct;
    uint unused;
};

//! The SHaRC world-space radiance cache; hashes is null when it is off. A path ends in the cache at the first vertex of depth >= depth that has an entry.
struct RadianceCacheRecord {
    //! The 64-bit keys as uint2.
    Ptr<uint2> hashes;
    //! SharcAccumulationData.
    Ptr<uint4> accumulation;
    //! SharcPackedData.
    Ptr<uint4> resolved;
    //! One state per path pool slot.
    Ptr<RadianceCacheState> states;
    float3 camera;
    float sceneScale;
    float3 previousCamera;
    uint capacity;
    uint depth;
    //! One pixel in each updateStride x updateStride block updates the cache.
    uint updateStride;
    float radianceScale;
    uint accumulationFrames;
    uint frameIndex;
    uint unused0;
    uint unused1;
    uint unused2;
};

//! Cycles' adaptive sampling: a pixel stops when its mean and the mean of every other frame differ by less than the noise threshold.
struct AdaptiveRecord {
    //! The pixels that take samples in this frame, which the sample list counts, and the count of the frame before.
    AtomicPtr<uint> active;
    AtomicPtr<uint> lastActive;
    //! The rgb sum and sample count of the frames with odd indices in the accumulation.
    Ptr<float4> half;
    //! The noise threshold; 0 turns adaptive sampling off.
    float threshold;
    uint minSamples;
    uint maxSamples;
    //! 1 in a frame whose samples also go to half.
    uint odd;
};

//! The per-frame constants of every wavefront kernel.
struct WavefrontFrameData {
    Ptr<SceneData> scene;
    Ptr<CameraRecord> camera;
    PathPoolRecord pool;
    QueueRecord queues;
    FilmRecord film;
    //! Max depth with the volume bounces from bit 8, Russian roulette start depth, frame seed, Sobol scramble seed of the accumulation.
    uint4 settings;
    //! Indirect clamp (0 off), path budget, then the fixed sub-pixel position of every primary ray in [0, 1)^2, or negative for a random one.
    float4 limits;
    //! Resampling frame index, blue-noise mask slice, 1 on the first frame of an accumulation, regeneration on.
    uint4 options;
    RasterRecord raster;
    //! x: the pixel filter width in pixels (Cycles' filter width, 0 the pixel box); y: the direct clamp; z: 1 over Cycles' Filter Glossy; 0 is off.
    float4 filter;
    //! The diffuse, glossy and transmission bounces, as Cycles' per-kind limits; w is 1 when the last vertex traces a final ray, as Cycles.
    uint4 bounces;
    RadianceCacheRecord cache;
    //! x: the vertices below this depth take the light tree, the deeper ones power alone; y: the extra samples of the frame for uncovered pixels.
    uint4 lighting;
    AdaptiveRecord adaptive;
    RestirRecord restir;
    //! The spatiotemporal blue-noise mask of the path sampler, or null for a hashed scramble per pixel.
    Ptr<uint> blueNoise;
    //! The camera of the last frame of a realtime view, or null: the pixels outside its film take extra samples, as no history holds them.
    Ptr<CameraRecord> previousCamera;
};

#if defined(__SLANG__)
//! The frame of a kernel: each field loads where it is read, so the kernel does not keep the whole record in registers.
struct WavefrontFrame {
    Ptr<WavefrontFrameData> data;

    __init(Ptr<WavefrontFrameData> record) { data = record; }
    property scene : Ptr<SceneData> {
        get {
            return data[0].scene;
        }
    }
    property camera : Ptr<CameraRecord> {
        get {
            return data[0].camera;
        }
    }
    property pool : PathPoolRecord {
        get {
            return data[0].pool;
        }
    }
    property queues : QueueRecord {
        get {
            return data[0].queues;
        }
    }
    property film : FilmRecord {
        get {
            return data[0].film;
        }
    }
    property settings : uint4 {
        get {
            return data[0].settings;
        }
    }
    property limits : float4 {
        get {
            return data[0].limits;
        }
    }
    property options : uint4 {
        get {
            return data[0].options;
        }
    }
    property raster : RasterRecord {
        get {
            return data[0].raster;
        }
    }
    property filter : float4 {
        get {
            return data[0].filter;
        }
    }
    property bounces : uint4 {
        get {
            return data[0].bounces;
        }
    }
    property cache : RadianceCacheRecord {
        get {
            return data[0].cache;
        }
    }
    property lighting : uint4 {
        get {
            return data[0].lighting;
        }
    }
    property adaptive : AdaptiveRecord {
        get {
            return data[0].adaptive;
        }
    }
    property restir : RestirRecord {
        get {
            return data[0].restir;
        }
    }
    property blueNoise : Ptr<uint> {
        get {
            return data[0].blueNoise;
        }
    }
    property previousCamera : Ptr<CameraRecord> {
        get {
            return data[0].previousCamera;
        }
    }
};
#endif

//! The root arguments of every wavefront kernel. parity selects the queues of this iteration, bin the shade bin or the advance phase.
struct WavefrontArguments {
    Ptr<WavefrontFrameData> frame;
    uint parity;
    uint bin;
};

NR_NAMESPACE_END

#if !defined(__SLANG__)
#include <cstddef>
static_assert(sizeof(NoorRay::Shaders::PathPoolRecord) == 144);
static_assert(sizeof(NoorRay::Shaders::QueueRecord) == 144);
static_assert(sizeof(NoorRay::Shaders::FilmRecord) == 128);
static_assert(sizeof(NoorRay::Shaders::AdaptiveRecord) == 40);
static_assert(sizeof(NoorRay::Shaders::RasterRecord) == 32);
static_assert(offsetof(NoorRay::Shaders::RasterRecord, draws) == 16);
static_assert(sizeof(NoorRay::Shaders::WavefrontArguments) == 16);
static_assert(sizeof(NoorRay::Shaders::RadianceCacheState) == 64);
static_assert(sizeof(NoorRay::Shaders::RadianceCacheRecord) == 96);
static_assert(offsetof(NoorRay::Shaders::WavefrontFrameData, cache) % 16 == 0);
static_assert(offsetof(NoorRay::Shaders::WavefrontFrameData, restir) % 8 == 0);
#endif
