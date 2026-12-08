#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"
#include "NoorRay/Shaders/Common/Shared.h"

NR_NAMESPACE_BEGIN

static const uint bc7GroupSide = 8u;

//! Encodes one mip level of an RGBA8 image into BC7 blocks; a row of blocks starts every rowBlocks blocks, as a buffer to image copy reads them.
struct Bc7EncodeArguments {
    TextureHandle source;
    uint level;
    uint width;
    uint height;
    uint rowBlocks;
    //! 1 when the source is sRGB: the blocks hold the encoded bytes, as a Bc7Srgb image expects.
    uint srgb;
    Ptr<uint4> blocks;
};

NR_NAMESPACE_END
