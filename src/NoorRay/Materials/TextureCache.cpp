#include "NoorRay/Materials/TextureCache.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include <stb_image.h>
#include <tinyexr.h>
#include <wuffs-v0.4.c>

namespace NoorRay::Materials {

namespace {

bool isPng(const std::span<const std::byte> encoded) {
    constexpr std::array<unsigned char, 8> signature{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    return encoded.size() >= signature.size() && std::memcmp(encoded.data(), signature.data(), signature.size()) == 0;
}

//! The RGBA8 texels of a PNG of 8 bits or fewer per channel, or nothing when Wuffs cannot decode it.
std::optional<Scene::Texture> decodePng(std::string& name, const std::span<const std::byte> encoded, const bool srgb) {
    const std::unique_ptr<wuffs_png__decoder, decltype(&std::free)> decoder(wuffs_png__decoder__alloc(), &std::free);
    if (!decoder)
        return std::nullopt;
    wuffs_png__decoder__set_quirk(decoder.get(), WUFFS_BASE__QUIRK_IGNORE_CHECKSUM, 1);
    auto* bytes = const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(encoded.data()));
    wuffs_base__io_buffer source = wuffs_base__ptr_u8__reader(bytes, encoded.size(), true);
    wuffs_base__image_config config{};
    wuffs_base__status status = wuffs_png__decoder__decode_image_config(decoder.get(), &config, &source);
    if (!wuffs_base__status__is_ok(&status))
        return std::nullopt;
    const std::uint32_t width = wuffs_base__pixel_config__width(&config.pixcfg);
    const std::uint32_t height = wuffs_base__pixel_config__height(&config.pixcfg);
    wuffs_base__pixel_config__set(&config.pixcfg, WUFFS_BASE__PIXEL_FORMAT__RGBA_NONPREMUL, WUFFS_BASE__PIXEL_SUBSAMPLING__NONE, width, height);
    Scene::Texture texture{std::move(name), srgb ? NoorRHI::ImageFormat::Rgba8Srgb : NoorRHI::ImageFormat::Rgba8Unorm, width, height, {}, {}};
    texture.data.resize(std::size_t{width} * height * 4);
    wuffs_base__pixel_buffer pixels{};
    status = wuffs_base__pixel_buffer__set_from_slice(&pixels, &config.pixcfg,
                                                      wuffs_base__make_slice_u8(reinterpret_cast<std::uint8_t*>(texture.data.data()), texture.data.size()));
    if (!wuffs_base__status__is_ok(&status)) {
        name = std::move(texture.name);
        return std::nullopt;
    }
    const std::uint64_t workSize = wuffs_png__decoder__workbuf_len(decoder.get()).max_incl;
    const std::unique_ptr<std::uint8_t[]> work(new std::uint8_t[workSize]);
    status = wuffs_png__decoder__decode_frame(decoder.get(), &pixels, &source, WUFFS_BASE__PIXEL_BLEND__SRC, wuffs_base__make_slice_u8(work.get(), workSize),
                                              nullptr);
    if (wuffs_base__status__is_error(&status)) {
        name = std::move(texture.name);
        return std::nullopt;
    }
    texture.levels.push_back({0, texture.data.size(), width, height});
    return texture;
}

std::uint32_t readWord(const std::span<const std::byte> bytes, const std::size_t offset) {
    std::uint32_t word = 0;
    std::memcpy(&word, bytes.data() + offset, sizeof(word));
    return word;
}

constexpr std::uint32_t fourCc(const char (&code)[5]) {
    return std::uint32_t(code[0]) | std::uint32_t(code[1]) << 8 | std::uint32_t(code[2]) << 16 | std::uint32_t(code[3]) << 24;
}

//! The formats that sample as Blender reads the file; BC4 has one channel in Blender and red alone on the GPU.
std::optional<NoorRHI::ImageFormat> toBlockFormat(const std::uint32_t code, const std::uint32_t dxgi, const bool srgb) {
    using NoorRHI::ImageFormat;
    switch (code == fourCc("DX10") ? dxgi : code) {
    case 71:
    case 72:
    case fourCc("DXT1"):
        return srgb ? ImageFormat::Bc1Srgb : ImageFormat::Bc1Unorm;
    case 74:
    case 75:
    case fourCc("DXT3"):
        return srgb ? ImageFormat::Bc2Srgb : ImageFormat::Bc2Unorm;
    case 77:
    case 78:
    case fourCc("DXT5"):
        return srgb ? ImageFormat::Bc3Srgb : ImageFormat::Bc3Unorm;
    case 83:
    case fourCc("ATI2"):
    case fourCc("BC5U"):
        return srgb ? std::nullopt : std::optional(ImageFormat::Bc5Unorm);
    case 95:
        return srgb ? std::nullopt : std::optional(ImageFormat::Bc6hUfloat);
    case 96:
        return srgb ? std::nullopt : std::optional(ImageFormat::Bc6hSfloat);
    case 98:
    case 99:
        return srgb ? ImageFormat::Bc7Srgb : ImageFormat::Bc7Unorm;
    default:
        return std::nullopt;
    }
}

}

std::optional<Scene::Texture> TextureCache::decodeBlocks(const std::string& name, const std::span<const std::byte> encoded, const ColorSpace colorSpace,
                                                         const std::uint32_t size) {
    constexpr std::size_t headerSize = 128;
    constexpr std::size_t extendedSize = 148;
    constexpr std::uint32_t mipCountFlag = 0x20000;
    constexpr std::uint32_t fourCcFlag = 0x4;
    constexpr std::uint32_t cubeFlag = 0x200;
    constexpr std::uint32_t volumeFlag = 0x200000;
    constexpr std::uint32_t texture2d = 3;
    if (encoded.size() < headerSize || readWord(encoded, 0) != fourCc("DDS ") || readWord(encoded, 4) != 124)
        return std::nullopt;
    const std::uint32_t flags = readWord(encoded, 8);
    const std::uint32_t height = readWord(encoded, 12);
    const std::uint32_t width = readWord(encoded, 16);
    const std::uint32_t code = readWord(encoded, 84);
    if ((readWord(encoded, 80) & fourCcFlag) == 0 || (readWord(encoded, 112) & (cubeFlag | volumeFlag)) != 0 || width == 0 || height == 0)
        return std::nullopt;
    const bool extended = code == fourCc("DX10");
    if (extended && (encoded.size() < extendedSize || readWord(encoded, 132) != texture2d || readWord(encoded, 140) > 1))
        return std::nullopt;
    const std::optional<NoorRHI::ImageFormat> format = toBlockFormat(code, extended ? readWord(encoded, 128) : 0, colorSpace == ColorSpace::Srgb);
    if (!format)
        return std::nullopt;
    const auto fullChain = static_cast<std::uint32_t>(std::bit_width(std::max(width, height)));
    const std::uint32_t levelCount = std::clamp((flags & mipCountFlag) != 0 ? readWord(encoded, 28) : 1u, 1u, fullChain);
    std::size_t offset = extended ? extendedSize : headerSize;
    Scene::Texture texture{name, *format, 0, 0, {}, {}};
    for (std::uint32_t level = 0; level < levelCount; ++level) {
        const std::uint32_t levelWidth = std::max(width >> level, 1u);
        const std::uint32_t levelHeight = std::max(height >> level, 1u);
        const std::size_t bytes = NoorRHI::getLevelByteSize(*format, levelWidth, levelHeight);
        if (offset + bytes > encoded.size())
            return std::nullopt;
        if (size == 0 || std::max(levelWidth, levelHeight) <= size) {
            if (texture.levels.empty()) {
                texture.width = levelWidth;
                texture.height = levelHeight;
            }
            texture.levels.push_back({texture.data.size(), bytes, levelWidth, levelHeight});
            texture.data.insert(texture.data.end(), encoded.begin() + std::ptrdiff_t(offset), encoded.begin() + std::ptrdiff_t(offset + bytes));
        }
        offset += bytes;
    }
    if (texture.levels.empty())
        return std::nullopt;
    return texture;
}

namespace {

//! A BC1 block holds a clear texel only in its three-colour mode, where index 3 is clear.
bool isOpaqueBc1(const std::byte* block) {
    std::uint16_t first = 0;
    std::uint16_t second = 0;
    std::memcpy(&first, block, 2);
    std::memcpy(&second, block + 2, 2);
    if (first > second)
        return true;
    std::uint32_t indices = 0;
    std::memcpy(&indices, block + 4, 4);
    for (std::uint32_t texel = 0; texel < 16; ++texel)
        if (((indices >> (texel * 2)) & 3u) == 3u)
            return false;
    return true;
}

//! A BC3 alpha block gives 255 at an index that picks an endpoint of 255, or the 255 of its six-value mode.
bool isOpaqueBc3Alpha(const std::byte* block) {
    const auto first = std::to_integer<std::uint32_t>(block[0]);
    const auto second = std::to_integer<std::uint32_t>(block[1]);
    if (first == 255 && second == 255)
        return true;
    std::uint64_t indices = 0;
    std::memcpy(&indices, block + 2, 6);
    for (std::uint32_t texel = 0; texel < 16; ++texel) {
        const auto index = static_cast<std::uint32_t>((indices >> (texel * 3)) & 7u);
        const bool opaque = (index == 0 && first == 255) || (index == 1 && second == 255) || (first <= second && index == 7);
        if (!opaque)
            return false;
    }
    return true;
}

template <class Block>
bool allBlocks(const Scene::Texture& texture, const std::size_t blockBytes, const Block& isOpaque) {
    for (std::size_t offset = 0; offset + blockBytes <= texture.data.size(); offset += blockBytes)
        if (!isOpaque(texture.data.data() + offset))
            return false;
    return true;
}

}

bool TextureCache::hasOpaqueAlpha(const Scene::Texture& texture) {
    using NoorRHI::ImageFormat;
    switch (texture.format) {
    case ImageFormat::Rgba8Unorm:
    case ImageFormat::Rgba8Srgb:
        return allBlocks(texture, 4, [](const std::byte* texel) { return texel[3] == std::byte{255}; });
    case ImageFormat::Rgba16Float:
        return allBlocks(texture, 8, [](const std::byte* texel) {
            Core::half alpha;
            std::memcpy(&alpha.bits, texel + 6, sizeof(alpha.bits));
            return Core::fromHalf(alpha) >= 1.0f;
        });
    case ImageFormat::Rgba32Float:
        return allBlocks(texture, 16, [](const std::byte* texel) {
            float alpha = 0.0f;
            std::memcpy(&alpha, texel + 12, sizeof(alpha));
            return alpha >= 1.0f;
        });
    case ImageFormat::Bc1Unorm:
    case ImageFormat::Bc1Srgb:
        return allBlocks(texture, 8, isOpaqueBc1);
    case ImageFormat::Bc2Unorm:
    case ImageFormat::Bc2Srgb:
        return allBlocks(texture, 16, [](const std::byte* block) {
            return std::ranges::all_of(std::span(block, 8), [](const std::byte value) { return value == std::byte{255}; });
        });
    case ImageFormat::Bc3Unorm:
    case ImageFormat::Bc3Srgb:
        return allBlocks(texture, 16, isOpaqueBc3Alpha);
    case ImageFormat::Bc4Unorm:
    case ImageFormat::Bc5Unorm:
    case ImageFormat::Bc6hUfloat:
    case ImageFormat::Bc6hSfloat:
        return true;
    case ImageFormat::Bc7Unorm:
    case ImageFormat::Bc7Srgb:
        //! The modes 0 to 3, whose lowest set bit is one of the low four bits, have no alpha.
        return allBlocks(texture, 16, [](const std::byte* block) { return (std::to_integer<std::uint32_t>(block[0]) & 0x0Fu) != 0; });
    default:
        return false;
    }
}

float TextureCache::srgbToLinear(const float encoded) {
    return encoded <= 0.04045f ? encoded / 12.92f : std::pow((encoded + 0.055f) / 1.055f, 2.4f);
}

Scene::Texture TextureCache::fromRgba8(std::string name, const std::uint32_t width, const std::uint32_t height, const std::span<const std::uint8_t> pixels,
                                       const bool srgb) {
    Scene::Texture texture{std::move(name), srgb ? NoorRHI::ImageFormat::Rgba8Srgb : NoorRHI::ImageFormat::Rgba8Unorm, width, height, {}, {}};
    texture.data.resize(pixels.size());
    std::memcpy(texture.data.data(), pixels.data(), pixels.size());
    texture.levels.push_back({0, texture.data.size(), width, height});
    return texture;
}

Scene::Texture TextureCache::fromRgbaFloat(std::string name, const std::uint32_t width, const std::uint32_t height, const std::span<const float> pixels) {
    Scene::Texture texture{std::move(name), NoorRHI::ImageFormat::Rgba16Float, width, height, {}, {}};
    texture.data.resize(pixels.size() * sizeof(std::uint16_t));
    for (std::size_t index = 0; index < pixels.size(); ++index) {
        const std::uint16_t bits = Core::toHalf(pixels[index]).bits;
        std::memcpy(texture.data.data() + index * sizeof(bits), &bits, sizeof(bits));
    }
    texture.levels.push_back({0, texture.data.size(), width, height});
    return texture;
}

std::expected<Scene::Texture, Core::Error> TextureCache::decode(std::string name, const std::span<const std::byte> encoded, const ColorSpace colorSpace) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(encoded.data());
    const int size = static_cast<int>(encoded.size());
    //! The GPU decodes 8-bit sRGB texels; wider texels become linear here.
    const auto linearize = [&](const std::span<float> values) {
        if (colorSpace != ColorSpace::Srgb)
            return;
        for (std::size_t index = 0; index < values.size(); ++index)
            if (index % 4 != 3)
                values[index] = srgbToLinear(values[index]);
    };
    if (IsEXRFromMemory(bytes, encoded.size()) == TINYEXR_SUCCESS) {
        float* pixels = nullptr;
        int width = 0, height = 0;
        const char* message = nullptr;
        if (LoadEXRFromMemory(&pixels, &width, &height, bytes, encoded.size(), &message) != TINYEXR_SUCCESS) {
            const std::string reason = message ? message : "unknown error";
            FreeEXRErrorMessage(message);
            return Core::fail(Core::ErrorCode::InvalidFile, std::format("{}: {}", name, reason));
        }
        const std::unique_ptr<float[], decltype(&std::free)> owned(pixels, &std::free);
        linearize(std::span(pixels, std::size_t(width) * height * 4));
        return fromRgbaFloat(std::move(name), static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height),
                             std::span(pixels, std::size_t(width) * height * 4));
    }
    int width = 0, height = 0, channels = 0;
    if (stbi_is_hdr_from_memory(bytes, size)) {
        float* pixels = stbi_loadf_from_memory(bytes, size, &width, &height, &channels, 4);
        if (!pixels)
            return Core::fail(Core::ErrorCode::InvalidFile, std::format("{}: {}", name, stbi_failure_reason()));
        linearize(std::span(pixels, std::size_t(width) * height * 4));
        Scene::Texture texture = fromRgbaFloat(std::move(name), static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height),
                                               std::span(pixels, std::size_t(width) * height * 4));
        stbi_image_free(pixels);
        return texture;
    }
    if (stbi_is_16_bit_from_memory(bytes, size)) {
        stbi_us* pixels = stbi_load_16_from_memory(bytes, size, &width, &height, &channels, 4);
        if (!pixels)
            return Core::fail(Core::ErrorCode::InvalidFile, std::format("{}: {}", name, stbi_failure_reason()));
        std::vector<float> values(std::size_t(width) * height * 4);
        for (std::size_t index = 0; index < values.size(); ++index)
            values[index] = float(pixels[index]) / 65535.0f;
        stbi_image_free(pixels);
        linearize(values);
        return fromRgbaFloat(std::move(name), static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), values);
    }
    if (isPng(encoded))
        if (std::optional<Scene::Texture> texture = decodePng(name, encoded, colorSpace == ColorSpace::Srgb))
            return std::move(*texture);
    stbi_uc* pixels = stbi_load_from_memory(bytes, size, &width, &height, &channels, 4);
    if (!pixels)
        return Core::fail(Core::ErrorCode::InvalidFile, std::format("{}: {}", name, stbi_failure_reason()));
    Scene::Texture texture = fromRgba8(std::move(name), static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height),
                                       std::span(pixels, std::size_t(width) * height * 4), colorSpace == ColorSpace::Srgb);
    stbi_image_free(pixels);
    return texture;
}

std::expected<Scene::TextureHandle, Core::Error> TextureCache::load(const std::string_view name, const std::span<const std::byte> encoded,
                                                                    const ColorSpace colorSpace) {
    const std::pair<std::string, ColorSpace> key{std::string(name), colorSpace};
    if (const auto found = loaded.find(key); found != loaded.end())
        return found->second;
    std::expected<Scene::Texture, Core::Error> texture = decode(std::string(name), encoded, colorSpace);
    if (!texture)
        return std::unexpected(std::move(texture.error()));
    const Scene::TextureHandle handle = scene.addTexture(std::move(*texture));
    loaded.emplace(key, handle);
    return handle;
}

std::expected<Scene::TextureHandle, Core::Error> TextureCache::load(const std::filesystem::path& path, const ColorSpace colorSpace) {
    const std::pair<std::string, ColorSpace> key{path.string(), colorSpace};
    if (const auto found = loaded.find(key); found != loaded.end())
        return found->second;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        return Core::fail(Core::ErrorCode::Io, std::format("cannot open the texture {}", path.string()));
    std::vector<std::byte> encoded(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()));
    return load(path.string(), encoded, colorSpace);
}

}
