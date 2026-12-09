#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"
#include "NoorRay/Shaders/Common/Shared.h"

NR_NAMESPACE_BEGIN

static const uint bc7GroupSide = 8u;

static const uint texelGroupSide = 16u;

static const uint texelChangeNone = 0u;
static const uint texelChangeMultiply = 1u;
static const uint texelChangeOpaque = 2u;

//! The layouts of texels in a buffer, by the words of a texel: packed bytes, 16-bit integers, half floats and floats.
static const uint texelLayoutRgba8 = 0u;
static const uint texelLayoutRgba16Unorm = 1u;
static const uint texelLayoutRgba16Float = 2u;
static const uint texelLayoutRgba32Float = 3u;

//! The entries of each channel's curve in a colour conversion, and the floats of its matrix before them; see Scene::Texture::conversion.
static const uint texelCurveSize = 4081u;
static const uint texelMatrixSize = 12u;

//! The base level changes alpha as Cycles does at load; further levels average in linear light for sRGB, and rows start every stride texels.
struct TexelPrepareArguments {
    Ptr<uint> source;
    Ptr<uint> destination;
    //! The matrix and the curves of the conversion, when converts is not 0.
    Ptr<float> conversion;
    uint sourceWidth;
    uint sourceHeight;
    uint sourceStride;
    uint width;
    uint height;
    uint stride;
    //! 0 for the base level, whose source is the texels of the file.
    uint level;
    //! For the base level, one of texelChange; further levels ignore it.
    uint change;
    uint srgb;
    //! The texelLayout of the source and of the levels; further levels read the layout of the levels.
    uint sourceLayout;
    uint layout;
    uint converts;
};

//! A row of blocks starts every rowBlocks blocks, as a buffer to image copy reads them; a Bc7Srgb image decodes the bytes as they are.
struct Bc7EncodeArguments {
    Ptr<uint> texels;
    uint stride;
    uint width;
    uint height;
    uint rowBlocks;
    Ptr<uint4> blocks;
};

NR_NAMESPACE_END
