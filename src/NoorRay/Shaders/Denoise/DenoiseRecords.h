#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"
#include "NoorRay/Shaders/Common/Shared.h"
#if !defined(__SLANG__)
#include "NoorRay/Shaders/Wavefront/WavefrontRecords.h"
#endif

NR_NAMESPACE_BEGIN

static const uint denoiseGroupSize = 8u;

//! The frame feeds DLSS-RR: prepare writes its guides and composite writes its noisy colour.
static const uint denoiseFlagReconstruct = 1u;
//! Prepare and composite read the accumulated film and its split sums instead of this frame, for one denoise of a finished final render.
static const uint denoiseFlagFilm = 2u;

//! Guide planes of a film denoised once: surfaces, albedo and roughness, specular albedo, normal, depth, frames, fog and motion.
static const uint denoiseFilmSurfaces = 0u;
static const uint denoiseFilmDiffuseAlbedo = 1u;
static const uint denoiseFilmSpecularAlbedo = 5u;
static const uint denoiseFilmNormalDepth = 8u;
static const uint denoiseFilmFrames = 12u;
static const uint denoiseFilmFogOpacity = 13u;
static const uint denoiseFilmMotion = 14u;
static const uint denoiseFilmStride = 16u;

//! The view depth of a pixel without a surface: beyond every denoising range.
static const float denoiseSkyViewZ = 1e7f;
//! The specular hit distance of DLSS-RR for a pixel without a surface: the largest half float.
static const float denoiseSkyHitDistance = 65504.0f;

//! The root arguments of the denoise kernels; prepare and gather run before Accumulate, composite after it.
struct DenoiseArguments {
    Ptr<WavefrontFrameData> frame;
    //! The camera of the previous frame, for the motion vectors; for a film, that of the film before it in an animation.
    Ptr<CameraRecord> previousCamera;
    //! The guide sums that gather adds each frame to, denoiseFilmStride planes of one float per pixel.
    Ptr<float> filmSums;
    //! The colour that DLSS-RR reconstructs; composite writes the film output instead without it.
    StorageTextureHandle color;
    //! DLSS-RR guides: albedos, world normal, linear roughness, linear view depth, motion in render pixels, and specular hit distance.
    StorageTextureHandle diffuseAlbedo;
    StorageTextureHandle specularAlbedo;
    StorageTextureHandle normals;
    StorageTextureHandle roughness;
    StorageTextureHandle depth;
    StorageTextureHandle reconstructMotion;
    StorageTextureHandle specularHitDistance;
    uint flags;
};

//! The root arguments of the kernel that clears the lighting split of a film that denoises once, before the first frame of its accumulation.
struct DenoiseClearArguments {
    AtomicPtr<float> lighting;
    uint width;
    uint height;
};

NR_NAMESPACE_END

#if !defined(__SLANG__)
#include <cstddef>

static_assert(sizeof(NoorRay::Shaders::DenoiseArguments) == 60);
static_assert(offsetof(NoorRay::Shaders::DenoiseArguments, diffuseAlbedo) == 28);
static_assert(offsetof(NoorRay::Shaders::DenoiseArguments, flags) == 56);
#endif
