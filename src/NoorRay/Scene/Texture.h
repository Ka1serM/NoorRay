#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "NoorRHI/Core/Format.h"
#include "NoorRay/Core/SharedBytes.h"

namespace NoorRay::Scene {

struct TextureLevel {
    std::size_t offset = 0;
    std::size_t size = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;

    bool operator==(const TextureLevel&) const = default;
};

//! 16 entries per step of an 8-bit value, so 8-bit texels read entries exactly.
inline constexpr std::uint32_t conversionCurveSize = 255 * 16 + 1;
//! A conversion holds the rows of a 3x4 matrix, then the curve of red, green and blue.
inline constexpr std::uint32_t conversionMatrixSize = 12;

//! What a texture still does to its alpha: Cycles multiplies the stored colours of a straight image by alpha and makes an ignored alpha one.
enum class AlphaChange : std::uint8_t { None, Multiply, Opaque };

//! The levels describe the base level or a full mip chain in data, in the layout that NoorRHI::Image::upload takes; the GPU generates missing levels.
struct Texture {
    std::string name;
    NoorRHI::ImageFormat format = NoorRHI::ImageFormat::Rgba8Unorm;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<TextureLevel> levels;
    //! Copies of a texture share its bytes until one writes them.
    Core::SharedBytes data;
    //! The texels of an 8-bit UNORM format hold sRGB-encoded colours, which a lookup decodes after the filter; colour and data uses then share one image.
    bool srgb = false;
    //! The GPU applies it to the base level of a texture that it prepares, before it filters the other levels, as Cycles does at load.
    AlphaChange alpha = AlphaChange::None;
    //! The largest side that the GPU keeps: it leaves out the larger levels, as Simplify halves the image; 0 keeps them all.
    std::uint32_t limit = 0;
    //! True when the file stores no alpha, so that every texel has alpha 1 without a look at them.
    bool opaque = false;
    //! True when the GPU keeps float texels as half floats, as it does for the texels of image files.
    bool compact = false;
    //! Applied by the GPU after the alpha change, as Cycles converts other colour spaces at load; empty for none, else the texels become half floats.
    std::vector<float> conversion;
};

//! Other textures upload as they are.
inline bool isPreparedOnGpu(const Texture& texture) {
    using enum NoorRHI::ImageFormat;
    if (texture.levels.size() != 1)
        return false;
    return texture.format == Rgba8Unorm || texture.format == Rgba8Srgb || texture.format == Rgba16Unorm || texture.format == Rgba16Float
           || (texture.format == Rgba32Float && (texture.compact || !texture.conversion.empty()));
}

}
