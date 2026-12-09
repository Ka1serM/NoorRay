#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "NoorRay/Core/Error.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Materials {

enum class ColorSpace : std::uint8_t { Srgb, Linear, NonColor };

//! Decodes image files into scene textures with a full mip chain, once per path and colour space.
class TextureCache {
public:
    explicit TextureCache(Scene::Scene& scene) : scene(scene) {}

    [[nodiscard]] std::expected<Scene::TextureHandle, Core::Error> load(const std::filesystem::path& path, ColorSpace colorSpace);
    [[nodiscard]] std::expected<Scene::TextureHandle, Core::Error> load(std::string_view name, std::span<const std::byte> encoded, ColorSpace colorSpace);

    //! 8-bit texels stay bytes, 16-bit ones integers and float ones half floats on the GPU; for Srgb, wider texels become linear half floats.
    [[nodiscard]] static std::expected<Scene::Texture, Core::Error> decode(std::string name, std::span<const std::byte> encoded, ColorSpace colorSpace);
    //! The block-compressed mip chain of a DDS file, without the levels whose longer side exceeds size; nothing for other files and formats.
    [[nodiscard]] static std::optional<Scene::Texture> decodeBlocks(const std::string& name, std::span<const std::byte> encoded, ColorSpace colorSpace,
                                                                    std::uint32_t size);
    static Scene::Texture fromRgba8(std::string name, std::uint32_t width, std::uint32_t height, std::span<const std::uint8_t> pixels, bool srgb);
    static Scene::Texture fromRgbaFloat(std::string name, std::uint32_t width, std::uint32_t height, std::span<const float> pixels);

    //! A texture of one level that holds a copy of the texels.
    static Scene::Texture fromTexels(std::string name, NoorRHI::ImageFormat format, std::uint32_t width, std::uint32_t height,
                                     std::span<const std::byte> texels);
    //! Makes 16-bit integer and float texels half floats, for the readers on the CPU that take bytes or half floats.
    static void toHalfFloats(Scene::Texture& texture);

    static float srgbToLinear(float encoded);

private:
    Scene::Scene& scene;
    std::map<std::pair<std::string, ColorSpace>, Scene::TextureHandle> loaded;
};

}
