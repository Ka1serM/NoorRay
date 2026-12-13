#include "NoorRay.Python/Blender/TextureTable.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "NoorRay/Core/MappedFile.h"
#include "NoorRay/Core/Math.h"
#include "NoorRay/Materials/IesProfile.h"
#include "NoorRay/Materials/TextureCache.h"

namespace NoorRay::Python {

namespace {

constexpr std::array<std::uint8_t, 4> missingTexel{255, 0, 255, 255};
constexpr std::uint32_t maxAtlasSize = 16384;

bool isSrgb(const std::string_view space) {
    return space == "sRGB";
}

//! The spaces whose texels are linear Rec.709 or data; the decoder turns sRGB to linear.
bool isDirect(const std::string_view space) {
    constexpr std::string_view direct[] = {"sRGB", "Non-Color", "Raw", "Linear", "Linear Rec.709", "Working Space", ""};
    return std::ranges::contains(direct, space);
}

Materials::ColorSpace toColorSpace(const std::string_view space) {
    return isSrgb(space) ? Materials::ColorSpace::Srgb : Materials::ColorSpace::NonColor;
}

//! Cycles' colorspace_is_data: the texels are neither colours nor scaled by alpha.
bool isData(const std::string_view space) {
    return space == "Non-Color" || space == "Raw";
}

//! The UNORM format of 8-bit texels and blocks, which hold the same bytes in either colour space; a lookup decodes the sRGB ones after the filter.
std::optional<NoorRHI::ImageFormat> unormOf(const NoorRHI::ImageFormat format) {
    using NoorRHI::ImageFormat;
    constexpr std::pair<ImageFormat, ImageFormat> pairs[] = {
        {ImageFormat::Rgba8Unorm, ImageFormat::Rgba8Srgb}, {ImageFormat::Bgra8Unorm, ImageFormat::Bgra8Srgb}, {ImageFormat::L8Unorm, ImageFormat::L8Srgb},
        {ImageFormat::Bc1Unorm, ImageFormat::Bc1Srgb},     {ImageFormat::Bc2Unorm, ImageFormat::Bc2Srgb},     {ImageFormat::Bc3Unorm, ImageFormat::Bc3Srgb},
        {ImageFormat::Bc7Unorm, ImageFormat::Bc7Srgb}};
    for (const auto& [linear, encoded] : pairs)
        if (format == linear || format == encoded)
            return linear;
    return std::nullopt;
}

//! An 8-bit or block format whose texels the GPU decodes from sRGB.
bool isHardwareSrgb(const NoorRHI::ImageFormat format) {
    const std::optional<NoorRHI::ImageFormat> unorm = unormOf(format);
    return unorm && *unorm != format;
}

//! A lookup decodes the sRGB texels after the filter and the division by alpha, as Cycles' NODE_IMAGE_COMPRESS_AS_SRGB.
void decodeInShader(Scene::Texture& texture) {
    if (!isHardwareSrgb(texture.format))
        return;
    texture.format = *unormOf(texture.format);
    texture.srgb = true;
}

std::vector<float> readFloats(const Scene::Texture& texture) {
    const std::size_t count = std::size_t{texture.width} * texture.height * 4;
    std::vector<float> texels(count);
    const bool isHalf = texture.format == NoorRHI::ImageFormat::Rgba16Float;
    const bool srgb = texture.format == NoorRHI::ImageFormat::Rgba8Srgb;
    for (std::size_t index = 0; index < count; ++index) {
        if (isHalf) {
            Core::half value;
            std::memcpy(&value.bits, texture.data.data() + index * sizeof(value.bits), sizeof(value.bits));
            texels[index] = Core::fromHalf(value);
            continue;
        }
        const float value = float(std::to_integer<std::uint8_t>(texture.data[index])) / 255.0f;
        texels[index] = srgb && index % 4 != 3 ? Materials::TextureCache::srgbToLinear(value) : value;
    }
    return texels;
}

//! Multiply scales the stored values by alpha, as Cycles associates an image with straight alpha; Opaque drops the alpha of an image that ignores it.
using Scene::AlphaChange;

//! As Cycles' ImageMetaData::finalize: data is not associated, and the association scales the values as the file stores them.
AlphaChange alphaChange(const std::string_view mode, const std::string_view space) {
    if (mode == "NONE")
        return AlphaChange::Opaque;
    return mode == "STRAIGHT" && !isData(space) ? AlphaChange::Multiply : AlphaChange::None;
}

//! Applies the change to RGBA floats; after it nothing is left to change.
void changeAlpha(const std::span<float> texels, AlphaChange& change) {
    if (change != AlphaChange::None)
        for (std::size_t offset = 0; offset + 4 <= texels.size(); offset += 4) {
            if (texels[offset + 3] >= 1.0f)
                continue;
            if (change == AlphaChange::Opaque)
                texels[offset + 3] = 1.0f;
            else
                for (std::size_t channel = 0; channel < 3; ++channel)
                    texels[offset + channel] *= texels[offset + 3];
        }
    change = AlphaChange::None;
}

//! Cycles associates alpha before it converts to scene linear.
void toSceneLinear(Reader& reader, const std::span<float> texels, const std::string& space, AlphaChange& change) {
    changeAlpha(texels, change);
    reader.helper("to_scene_linear", std::array{reader.string(space), reader.view(texels)});
}

//! None when OCIO's conversion is not a curve per channel and a matrix, as with a 3D LUT; those texels convert on the CPU.
const std::vector<float>* gpuConversion(Reader& reader, const std::string& space) {
    static std::map<std::string, std::optional<std::vector<float>>> conversions;
    const auto [found, added] = conversions.try_emplace(space);
    if (added) {
        std::vector<float> values(Scene::conversionMatrixSize + 3 * std::size_t{Scene::conversionCurveSize});
        reader.helper("color_conversion", std::array{reader.string(space), reader.view(values)});
        if (!reader.failed() && std::isfinite(values[0]))
            found->second = std::move(values);
    }
    return found->second ? &*found->second : nullptr;
}

//! True when the curves of a conversion are the identity, so that the conversion holds for float texels outside [0, 1].
bool isLinear(const std::vector<float>& conversion) {
    for (std::uint32_t channel = 0; channel < 3; ++channel)
        for (std::uint32_t entry = 0; entry < Scene::conversionCurveSize; ++entry) {
            const float value = conversion[Scene::conversionMatrixSize + channel * Scene::conversionCurveSize + entry];
            if (std::abs(value - float(entry) / float(Scene::conversionCurveSize - 1)) > 1e-5f)
                return false;
        }
    return true;
}

bool isFloat(const NoorRHI::ImageFormat format) {
    return format == NoorRHI::ImageFormat::Rgba16Float || format == NoorRHI::ImageFormat::Rgba32Float;
}

//! The texels that Blender holds: bytes in the colour space of the image, or scene linear floats.
std::optional<Scene::Texture> readPixels(Reader& reader, const Object& image, const std::string& name, const std::string& space, AlphaChange& change) {
    const Values size = reader.values(image, "size");
    const auto width = static_cast<std::size_t>(size.values[0]);
    const auto height = static_cast<std::size_t>(size.values[1]);
    const auto channels = static_cast<std::size_t>(reader.integer(image, "channels"));
    if (reader.failed() || width == 0 || height == 0 || channels == 0)
        return std::nullopt;
    std::vector<float> source(width * height * channels);
    reader.foreachGet(reader.get(image, "pixels"), nullptr, std::span(source));
    if (reader.failed())
        return std::nullopt;
    std::vector<float> texels(width * height * 4);
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const float* from = source.data() + ((height - 1 - y) * width + x) * channels;
            float* to = texels.data() + (y * width + x) * 4;
            for (std::size_t channel = 0; channel < 3; ++channel)
                to[channel] = from[channels < 3 ? 0 : channel];
            to[3] = channels == 4 ? from[3] : 1.0f;
        }
    source = {};
    const bool isFloat = reader.flag(image, "is_float");
    if (!isFloat && isDirect(space)) {
        std::vector<std::uint8_t> bytes(texels.size());
        std::ranges::transform(texels, bytes.begin(),
                               [](const float value) { return static_cast<std::uint8_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f); });
        return Materials::TextureCache::fromRgba8(name, std::uint32_t(width), std::uint32_t(height), bytes, isSrgb(space));
    }
    if (!isFloat)
        toSceneLinear(reader, texels, space, change);
    return Materials::TextureCache::fromRgbaFloat(name, std::uint32_t(width), std::uint32_t(height), texels);
}

//! With encoded, an sRGB image keeps the values of its file at any bit depth, and a lookup decodes them; else wider texels become linear here.
std::optional<Scene::Texture> decode(Reader& reader, const std::string& name, const std::span<const std::byte> bytes, const std::string& space,
                                     const bool encoded, AlphaChange& change) {
    std::expected<Scene::Texture, Core::Error> decoded =
        Materials::TextureCache::decode(name, bytes, encoded ? Materials::ColorSpace::NonColor : toColorSpace(space));
    if (!decoded)
        return std::nullopt;
    Materials::TextureCache::toHalfFloats(*decoded);
    if (isDirect(space)) {
        decoded->srgb = encoded && isSrgb(space);
        return std::move(*decoded);
    }
    std::vector<float> texels = readFloats(*decoded);
    toSceneLinear(reader, texels, space, change);
    return Materials::TextureCache::fromRgbaFloat(name, decoded->width, decoded->height, texels);
}

std::string absolutePath(Reader& reader, const Object& image, const std::string& path) {
    const Object absolute = reader.get(reader.module("bpy.path"), "abspath");
    return reader.text(reader.call(absolute, reader.string(path), "library", reader.get(image, "library")));
}

std::string framePath(Reader& reader, const Object& image, const Object& user, const std::string& source) {
    if (source != "SEQUENCE" || !user)
        return absolutePath(reader, image, reader.text(image, "filepath"));
    return reader.text(reader.helper("frame_path", std::array{image, user}));
}

void replaceAll(std::string& text, const std::string_view token, const std::string& value) {
    for (std::size_t at = text.find(token); at != std::string::npos; at = text.find(token, at + value.size()))
        text.replace(at, token.size(), value);
}

//! Cycles samples the tile under the texture coordinate; the atlas holds each tile at its column and row, with row 0 at the bottom.
std::optional<Scene::Texture> readTiles(Reader& reader, const Object& image, const std::string& name, const std::string& space, const std::uint32_t limit,
                                        const bool encoded, AlphaChange& change, ImageTexture& result) {
    struct Tile {
        std::uint32_t column;
        std::uint32_t row;
        Scene::Texture texture;
    };
    std::vector<Tile> tiles;
    std::map<std::uint32_t, Object> packed;
    const std::vector<Object> numbers = reader.items(reader.get(image, "tiles"));
    const std::vector<Object> files = reader.items(reader.get(image, "packed_files"));
    for (std::size_t index = 0; index < std::min(numbers.size(), files.size()); ++index)
        if (const Object file = reader.find(files[index], "packed_file"))
            packed.emplace(static_cast<std::uint32_t>(reader.integer(numbers[index], "number")), reader.get(file, "data"));
    const std::string pattern = absolutePath(reader, image, reader.text(image, "filepath"));
    std::uint32_t tileSize = 1;
    bool isFloat = false;
    for (const Object& number : numbers) {
        const auto tile = static_cast<std::uint32_t>(std::max(reader.integer(number, "number"), 1001) - 1001);
        Tile entry{tile % 10, tile / 10, {}};
        std::string path = pattern;
        replaceAll(path, "<UDIM>", std::to_string(tile + 1001));
        replaceAll(path, "<UVTILE>", std::format("u{}_v{}", entry.column + 1, entry.row + 1));
        Core::MappedFile mapped;
        std::span<const std::byte> bytes;
        if (const auto found = packed.find(tile + 1001); found != packed.end())
            bytes = reader.bytes(found->second);
        else if (mapped.open(path))
            bytes = mapped.getBytes();
        if (reader.failed())
            return std::nullopt;
        AlphaChange tileChange = change;
        std::optional<Scene::Texture> texture = bytes.empty() ? std::nullopt : decode(reader, name, bytes, space, encoded, tileChange);
        if (!texture)
            continue;
        entry.texture = std::move(*texture);
        tileSize = std::max({tileSize, entry.texture.width, entry.texture.height});
        isFloat = isFloat || entry.texture.format == NoorRHI::ImageFormat::Rgba16Float;
        result.columns = std::max(result.columns, entry.column + 1);
        result.rows = std::max(result.rows, entry.row + 1);
        tiles.push_back(std::move(entry));
    }
    if (tiles.empty())
        return std::nullopt;
    if (!isDirect(space))
        change = AlphaChange::None;
    const std::uint32_t side = std::min({tileSize, maxAtlasSize / std::max(result.columns, result.rows), limit == 0 ? tileSize : limit});
    const std::size_t width = std::size_t{side} * result.columns;
    const std::size_t height = std::size_t{side} * result.rows;
    const std::size_t texelSize = isFloat ? 8 : 4;
    Scene::Texture atlas{name, tiles.front().texture.format, std::uint32_t(width), std::uint32_t(height), {}, {}};
    if (isFloat)
        atlas.format = NoorRHI::ImageFormat::Rgba16Float;
    atlas.srgb = tiles.front().texture.srgb;
    atlas.data.resize(width * height * texelSize);
    for (Tile& tile : tiles) {
        Scene::Texture& texture = tile.texture;
        if (isFloat && texture.format != NoorRHI::ImageFormat::Rgba16Float)
            texture = Materials::TextureCache::fromRgbaFloat(name, texture.width, texture.height, readFloats(texture));
        const std::size_t left = std::size_t{tile.column} * side;
        const std::size_t top = std::size_t{result.rows - 1 - tile.row} * side;
        for (std::size_t y = 0; y < side; ++y)
            for (std::size_t x = 0; x < side; ++x) {
                const std::size_t from = (y * texture.height / side) * texture.width + x * texture.width / side;
                std::memcpy(atlas.data.data() + ((top + y) * width + left + x) * texelSize, texture.data.data() + from * texelSize, texelSize);
            }
        texture = {};
    }
    atlas.levels.push_back({0, atlas.data.size(), atlas.width, atlas.height});
    return atlas;
}

//! Halves the texture with a box filter until its sides are within limit.
void shrink(Scene::Texture& texture, const std::uint32_t limit) {
    const auto halve = [&]<class T>(const auto& toFloat, const auto& fromFloat) {
        const std::uint32_t width = std::max(texture.width / 2, 1u);
        const std::uint32_t height = std::max(texture.height / 2, 1u);
        const auto* source = reinterpret_cast<const T*>(texture.data.data());
        std::vector<std::byte> data(std::size_t{width} * height * 4 * sizeof(T));
        auto* target = reinterpret_cast<T*>(data.data());
        for (std::uint32_t y = 0; y < height; ++y)
            for (std::uint32_t x = 0; x < width; ++x)
                for (std::uint32_t channel = 0; channel < 4; ++channel) {
                    float sum = 0.0f;
                    for (std::uint32_t corner = 0; corner < 4; ++corner) {
                        const std::uint32_t fromX = std::min(x * 2 + (corner & 1u), texture.width - 1);
                        const std::uint32_t fromY = std::min(y * 2 + (corner >> 1u), texture.height - 1);
                        sum += toFloat(source[(std::size_t{fromY} * texture.width + fromX) * 4 + channel]);
                    }
                    target[(std::size_t{y} * width + x) * 4 + channel] = fromFloat(sum * 0.25f);
                }
        texture.data = std::move(data);
        texture.width = width;
        texture.height = height;
    };
    while (std::max(texture.width, texture.height) > limit)
        if (texture.format == NoorRHI::ImageFormat::Rgba16Float)
            halve.operator()<Core::half>([](const Core::half value) { return Core::fromHalf(value); }, [](const float value) { return Core::toHalf(value); });
        else
            halve.operator()<std::uint8_t>([](const std::uint8_t value) { return float(value); },
                                           [](const float value) { return static_cast<std::uint8_t>(value + 0.5f); });
    texture.levels = {{0, texture.data.size(), texture.width, texture.height}};
}

//! The largest side of a texture that Simplify keeps: Cycles' size limit, and its resolution scale of the longer side.
std::uint32_t sideLimit(const Scene::Texture& texture, const std::uint32_t limit, const float resolution) {
    std::uint32_t side = limit;
    if (resolution < 1.0f) {
        const auto scaled = static_cast<std::uint32_t>(std::ceil(float(std::max(texture.width, texture.height)) * resolution));
        side = std::min(side == 0 ? scaled : side, std::max(scaled, 1u));
    }
    return side;
}

//! The GPU leaves out the levels of a texture above the limit; a texture that the CPU reads halves its texels here.
void resize(Scene::Texture& texture, const std::uint32_t limit, const float resolution, const bool onGpu) {
    const std::uint32_t side = sideLimit(texture, limit, resolution);
    if (onGpu)
        texture.limit = side;
    else if (side != 0)
        shrink(texture, side);
}

//! As Cycles' NODE_IMAGE_ALPHA_UNASSOCIATE: a linked Alpha output divides by alpha before the sRGB decode, except for data or packed or ignored alpha.
bool isAssociated(const std::string_view mode, const AlphaUse use, const std::string_view space) {
    return use == AlphaUse::Straight && !isData(space) && (mode == "STRAIGHT" || mode == "PREMUL");
}

//! Cycles multiplies the stored values, the encoded bytes for sRGB; the GPU changes a texture it prepares, so the CPU does not read its texels.
bool changeAlpha(Scene::Texture& texture, const AlphaChange change, const bool onGpu) {
    if (onGpu && change == AlphaChange::None)
        return true;
    if (onGpu && Scene::isPreparedOnGpu(texture)) {
        texture.alpha = change;
        return true;
    }
    const auto apply = [&]<class T>(const auto& toFloat, const auto& fromFloat) {
        bool translucent = false;
        std::array<T, 4> texel;
        for (std::size_t offset = 0; offset + sizeof(texel) <= texture.data.size(); offset += sizeof(texel)) {
            std::memcpy(&texel, texture.data.data() + offset, sizeof(texel));
            const float alpha = toFloat(texel[3]);
            if (alpha >= 1.0f)
                continue;
            translucent = true;
            if (change == AlphaChange::None)
                continue;
            if (change == AlphaChange::Opaque)
                texel[3] = fromFloat(1.0f);
            else
                for (std::size_t channel = 0; channel < 3; ++channel)
                    texel[channel] = fromFloat(toFloat(texel[channel]) * alpha);
            std::memcpy(texture.data.data() + offset, &texel, sizeof(texel));
        }
        return translucent;
    };
    if (texture.format == NoorRHI::ImageFormat::Rgba16Float)
        return apply.operator()<Core::half>([](const Core::half value) { return Core::fromHalf(value); },
                                            [](const float value) { return Core::toHalf(value); });
    return apply.operator()<std::uint8_t>([](const std::uint8_t value) { return float(value) / 255.0f; },
                                          [](const float value) { return static_cast<std::uint8_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f); });
}

}

bool TextureTable::setLimit(const std::uint32_t texels, const float scale) {
    if (limit == texels && resolution == scale)
        return false;
    limit = texels;
    resolution = scale;
    textures.clear();
    return true;
}

namespace {

//! The texels that the decode cache keeps for later renders.
constexpr std::size_t decodeBudget = std::size_t{4} << 30;

}

namespace {

//! The decodes of all sessions, by their key.
template <class Key, class Result>
struct DecodeStore {
    struct Entry {
        Result decoded;
        std::uint64_t order = 0;
    };
    std::mutex mutex;
    std::map<Key, Entry> entries;
    std::uint64_t orders = 0;

    static DecodeStore& get() {
        static DecodeStore store;
        return store;
    }
};

}

std::optional<TextureTable::DecodeResult> TextureTable::findDecode(const DecodeKey& key) {
    auto& store = DecodeStore<DecodeKey, DecodeResult>::get();
    const std::lock_guard lock(store.mutex);
    const auto found = store.entries.find(key);
    if (found == store.entries.end())
        return std::nullopt;
    found->second.order = ++store.orders;
    return found->second.decoded;
}

TextureTable::DecodeResult TextureTable::cachedDecode(const DecodeKey& key, const std::function<DecodeResult()>& start) {
    auto& store = DecodeStore<DecodeKey, DecodeResult>::get();
    using Entry = DecodeStore<DecodeKey, DecodeResult>::Entry;
    std::map<DecodeKey, Entry>& entries = store.entries;
    std::uint64_t& orders = store.orders;
    const std::lock_guard lock(store.mutex);
    if (const auto found = entries.find(key); found != entries.end()) {
        found->second.order = ++orders;
        return found->second.decoded;
    }
    const DecodeResult decoded = start();
    entries.insert_or_assign(key, Entry{decoded, ++orders});
    const auto bytes = [](const Entry& entry) {
        if (entry.decoded.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return std::size_t{0};
        const std::shared_ptr<const Decoded>& value = entry.decoded.get();
        return value && value->texture ? value->texture->data.size() : std::size_t{0};
    };
    std::size_t total = 0;
    for (const auto& [cached, entry] : entries)
        total += bytes(entry);
    while (total > decodeBudget) {
        const auto oldest =
            std::ranges::min_element(entries, {}, [&](const auto& item) { return bytes(item.second) != 0 ? item.second.order : ~std::uint64_t{0}; });
        if (oldest == entries.end() || bytes(oldest->second) == 0)
            break;
        total -= bytes(oldest->second);
        entries.erase(oldest);
    }
    return decoded;
}

void TextureTable::settle(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, Pending& entry) {
    Decoded decoded = *entry.decoded.get();
    const std::string name = scene.find(entry.result.texture) ? scene.find(entry.result.texture)->name : std::string();
    if (decoded.texture) {
        //! The decode holds the values of the file in any colour space; a lookup decodes those of an sRGB image after the filter.
        Scene::Texture& texture = *decoded.texture;
        texture.name = name;
        const std::optional<NoorRHI::ImageFormat> unorm = unormOf(texture.format);
        if (unorm)
            texture.format = *unorm;
        //! BC6H keeps its blocks too: as Cycles converts an sRGB float image, a lookup decodes its filtered texels.
        texture.srgb = isSrgb(entry.space);
        //! A non-linear curve holds only in [0, 1], so float texels convert here instead of on the GPU.
        if (const std::vector<float>* conversion = isDirect(entry.space) ? nullptr : gpuConversion(reader, entry.space)) {
            if (isFloat(texture.format) && !isLinear(*conversion)) {
                Materials::TextureCache::toHalfFloats(texture);
                AlphaChange change = texture.alpha;
                texture.alpha = AlphaChange::None;
                std::vector<float> texels = readFloats(texture);
                toSceneLinear(reader, texels, entry.space, change);
                texture = Materials::TextureCache::fromRgbaFloat(name, texture.width, texture.height, texels);
            } else {
                texture.conversion = *conversion;
            }
        }
        resize(texture, limit, resolution, true);
    } else {
        AlphaChange change = alphaChange(reader.text(entry.image, "alpha_mode"), entry.space);
        decoded.texture = readPixels(reader, entry.image, name, entry.space, change);
        if (!decoded.texture) {
            diagnostics.warn(std::format("image '{}' is magenta, because it has no pixels", name));
            decoded.texture = Materials::TextureCache::fromRgba8(name, 1, 1, missingTexel, false);
        }
        resize(*decoded.texture, limit, resolution, true);
        decoded.translucent = changeAlpha(*decoded.texture, change, true);
        decodeInShader(*decoded.texture);
    }
    if (!scene.setTexture(entry.result.texture, std::move(*decoded.texture)))
        return;
    const auto& [image, path, space, alpha] = entry.key;
    if (!decoded.translucent)
        textures.try_emplace(Key{image, path, space, alpha == AlphaUse::Straight ? AlphaUse::Premultiplied : AlphaUse::Straight}, entry.result);
}

void TextureTable::finish(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene) {
    for (Pending& entry : pending)
        settle(reader, diagnostics, scene, entry);
    pending.clear();
}

const Scene::Texture* TextureTable::texels(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, const Scene::TextureHandle texture) {
    const auto found = std::ranges::find_if(pending, [&](const Pending& entry) { return entry.result.texture == texture; });
    if (found != pending.end()) {
        settle(reader, diagnostics, scene, *found);
        pending.erase(found);
    }
    return scene.find(texture);
}

void TextureTable::forgetImage(const std::uint32_t image) {
    std::erase_if(textures, [&](const auto& entry) { return std::get<0>(entry.first) == image; });
}

void TextureTable::removeUnused(Scene::Scene& scene, const std::set<std::pair<std::uint32_t, std::uint32_t>>& used) {
    const auto unused = [&](const Scene::TextureHandle handle) { return !used.contains({handle.index, handle.generation}); };
    std::erase_if(textures, [&](const auto& entry) { return unused(entry.second.texture); });
    std::erase_if(iesTables, [&](const auto& entry) { return unused(entry.second); });
    std::erase_if(skyTables, [&](const auto& entry) { return unused(entry.second); });
    std::erase_if(files, [&](const auto& entry) { return unused(entry.second); });
    std::vector<Scene::TextureHandle> removed;
    for (std::uint32_t dense = 0; dense < scene.getTextures().size(); ++dense)
        if (unused(scene.getTextures().keyAt(dense)))
            removed.push_back(scene.getTextures().keyAt(dense));
    for (const Scene::TextureHandle handle : removed)
        scene.remove(handle);
}

void TextureTable::start(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, const Object& image) {
    const std::string space = reader.text(reader.get(image, "colorspace_settings"), "name");
    if (reader.text(image, "source") != "FILE" || reader.flag(image, "is_dirty") || (!isDirect(space) && !gpuConversion(reader, space)))
        return;
    Core::MappedFile mapped;
    if (!reader.find(image, "packed_file") && !mapped.open(absolutePath(reader, image, reader.text(image, "filepath"))))
        return;
    if (!reader.failed())
        get(reader, diagnostics, scene, image, Object(), true);
}

ImageTexture TextureTable::get(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, const Object& image, const Object& user, const bool isColor,
                               const AlphaUse alpha, const bool needsTexels) {
    const std::string name = reader.text(image, "name");
    const std::string source = reader.text(image, "source");
    const std::string space = isColor ? reader.text(reader.get(image, "colorspace_settings"), "name") : std::string("Non-Color");
    const bool file = source == "FILE" || source == "SEQUENCE";
    const std::string path = file ? framePath(reader, image, user, source) : std::string();
    if (reader.failed())
        return {};
    const std::string mode = reader.text(image, "alpha_mode");
    AlphaChange change = alphaChange(mode, space);
    const Key key{static_cast<std::uint32_t>(reader.integer(image, "session_uid")), path, space, alpha};
    if (const auto found = textures.find(key); found != textures.end()) {
        const ImageTexture cached = found->second;
        const Scene::Texture* known = needsTexels ? texels(reader, diagnostics, scene, cached.texture) : scene.find(cached.texture);
        //! The world reads its texels without the decode that material lookups do, so it takes its own sRGB copy, and they take their own.
        if (known
            && (needsTexels ? !known->data.empty() && NoorRHI::getFormatInfo(known->format).blockExtent == 1 && !known->srgb
                                  && known->alpha == AlphaChange::None && known->limit == 0 && known->conversion.empty()
                            : !isHardwareSrgb(known->format)))
            return cached;
    }

    ImageTexture result;
    result.associated = isAssociated(mode, alpha, space);
    std::optional<Scene::Texture> texture;
    std::string problem;
    if (source == "TILED") {
        texture = readTiles(reader, image, name, space, limit, !needsTexels, change, result);
        problem = "no tile of it has a readable file";
    } else if (reader.flag(image, "is_dirty")) {
        //! A painted image that is not saved yet differs from its file, so its texels come from Blender.
        texture = readPixels(reader, image, name, space, change);
        problem = "it has no pixels";
    } else {
        std::span<const std::byte> encoded;
        Core::MappedFile mapped;
        const Object packed = source == "FILE" ? reader.find(image, "packed_file") : Object();
        if (!packed && file && mapped.open(path))
            encoded = mapped.getBytes();
        //! Blender gives Python a copy of the packed bytes, so only a decode that the cache does not have reads them.
        Object data;
        const auto fetch = [&] {
            if (packed && !data) {
                data = reader.get(packed, "data");
                encoded = reader.bytes(data);
            }
        };
        //! Images that pack one file share it by path and size; a file is known by its size and time, else by the address of its packed file.
        std::error_code sizeError;
        std::error_code timeError;
        const std::uintmax_t bytes = packed ? std::uintmax_t(reader.integer(packed, "size")) : std::filesystem::file_size(path, sizeError);
        const std::int64_t time = packed ? path.empty() ? std::int64_t(reader.pointer(packed)) : 0
                                         : std::int64_t(std::filesystem::last_write_time(path, timeError).time_since_epoch().count());
        if (reader.failed())
            return {};
        const bool available = packed ? bytes != 0 : !encoded.empty();
        const bool known = available && !sizeError && !timeError;
        //! The GPU converts the texels of another colour space whose conversion is a curve and a matrix.
        const bool converts = !isDirect(space) && !needsTexels && gpuConversion(reader, space);
        if (available && (isDirect(space) || converts) && !needsTexels) {
            result.texture = scene.addTexture(Scene::Texture{.name = name});
            textures.insert_or_assign(key, result);
            const std::uint32_t texels = limit;
            //! The blocks of a DDS file go to the GPU as they are, when alpha changes nothing and nothing converts them.
            const bool shared = change == AlphaChange::None && !converts;
            const auto begin = [&encoded, &fetch, name, texels, change, shared](std::shared_ptr<const Core::MappedFile> owned) {
                fetch();
                return std::async(std::launch::async,
                                  [encoded, name, texels, change, shared, owned = std::move(owned)] {
                                      Decoded output;
                                      if (shared)
                                          if (std::optional<Scene::Texture> blocks =
                                                  Materials::TextureCache::decodeBlocks(name, encoded, Materials::ColorSpace::NonColor, texels)) {
                                              output.translucent = !shared;
                                              output.texture = std::move(*blocks);
                                              return std::make_shared<const Decoded>(std::move(output));
                                          }
                                      std::expected<Scene::Texture, Core::Error> texture =
                                          Materials::TextureCache::decode(name, encoded, Materials::ColorSpace::NonColor);
                                      if (!texture)
                                          return std::make_shared<const Decoded>(std::move(output));
                                      output.translucent = changeAlpha(*texture, change, true);
                                      output.texture = std::move(*texture);
                                      return std::make_shared<const Decoded>(std::move(output));
                                  })
                    .share();
            };
            auto owned = packed ? nullptr : std::make_shared<const Core::MappedFile>(std::move(mapped));
            //! The decode does not depend on the colour space, so all uses of an image with the same alpha share it.
            const DecodeKey decodeKey{path, bytes, time, std::uint8_t(change), texels, shared, {}};
            const DecodeResult decoded = known ? cachedDecode(decodeKey, [&] { return begin(std::move(owned)); }) : begin(std::move(owned));
            //! The packed data that a decode reads stays until the decode ends.
            pending.push_back({key, result, image, data, space, decoded});
            return result;
        }
        //! An image in another colour space that the GPU cannot convert converts on the CPU once, and later syncs take the converted texels.
        if (known && !needsTexels && !isDirect(space)) {
            const DecodeKey convertKey{path, bytes, time, std::uint8_t(change), 0, false, space};
            const DecodeResult converted = cachedDecode(convertKey, [&] {
                fetch();
                Decoded output{encoded.empty() ? std::nullopt : decode(reader, name, encoded, space, true, change), true};
                std::promise<std::shared_ptr<const Decoded>> ready;
                ready.set_value(std::make_shared<const Decoded>(std::move(output)));
                return ready.get_future().share();
            });
            texture = converted.get()->texture;
            change = AlphaChange::None;
            if (texture)
                texture->name = name;
        } else {
            fetch();
            if (!encoded.empty())
                texture = decode(reader, name, encoded, space, !needsTexels, change);
        }
        if (reader.failed())
            return {};
        if (!texture && (!encoded.empty() || !file))
            texture = readPixels(reader, image, name, space, change);
        problem = encoded.empty() && file ? std::format("there is no file at '{}'", path) : "it has no pixels";
    }
    if (reader.failed())
        return {};
    if (!texture) {
        diagnostics.warn(std::format("image '{}' is magenta, because {}", name, problem));
        texture = Materials::TextureCache::fromRgba8(name, 1, 1, missingTexel, false);
    }
    resize(*texture, source == "TILED" ? 0 : limit, resolution, !needsTexels);
    const bool translucent = changeAlpha(*texture, change, !needsTexels);
    if (!needsTexels)
        decodeInShader(*texture);
    result.texture = scene.addTexture(std::move(*texture));
    textures.insert_or_assign(key, result);
    if (!translucent)
        textures.insert_or_assign(Key{std::get<0>(key), path, space, alpha == AlphaUse::Straight ? AlphaUse::Premultiplied : AlphaUse::Straight}, result);
    return result;
}

std::expected<Scene::TextureHandle, Core::Error> TextureTable::ies(Scene::Scene& scene, const std::string& name, const std::string_view profile) {
    const std::size_t key = std::hash<std::string_view>{}(profile);
    if (const auto found = iesTables.find(key); found != iesTables.end())
        return found->second;
    std::expected<Materials::IesProfile, Core::Error> parsed = Materials::parseIes(profile);
    if (!parsed)
        return std::unexpected(std::move(parsed.error()));
    const Scene::TextureHandle texture = scene.addTexture(Materials::makeIesTexture(*parsed, name));
    iesTables.emplace(key, texture);
    return texture;
}

Scene::TextureHandle TextureTable::file(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, const std::string& path, const bool needsTexels) {
    const auto key = std::make_pair(path, needsTexels);
    if (const auto found = files.find(key); found != files.end() && scene.find(found->second))
        return found->second;
    const std::string name = std::filesystem::path(path).filename().string();
    const Object decoded = reader.helper("file_texels", std::array{reader.string(path)});
    if (reader.failed())
        return {};
    std::optional<Scene::Texture> texture;
    if (decoded) {
        const Values size = reader.values(reader.at(decoded, 0));
        const std::span<const std::byte> bytes = reader.bytes(reader.at(decoded, 1));
        const auto width = static_cast<std::uint32_t>(size.values[0]);
        const auto height = static_cast<std::uint32_t>(size.values[1]);
        if (reader.failed())
            return {};
        texture =
            Materials::TextureCache::fromRgbaFloat(name, width, height, std::span(reinterpret_cast<const float*>(bytes.data()), bytes.size() / sizeof(float)));
        Materials::TextureCache::toHalfFloats(*texture);
    } else {
        diagnostics.warn(std::format("image '{}' is magenta, because this Blender cannot give its texels", name));
        texture = Materials::TextureCache::fromRgba8(name, 1, 1, missingTexel, false);
    }
    resize(*texture, limit, resolution, !needsTexels);
    const Scene::TextureHandle handle = scene.addTexture(std::move(*texture));
    files.insert_or_assign(key, handle);
    return handle;
}

Scene::TextureHandle TextureTable::sky(Scene::Scene& scene, const std::string& name, const SkySettings& settings) {
    if (const auto found = skyTables.find(settings); found != skyTables.end())
        return found->second;
    const Scene::TextureHandle texture = scene.addTexture(makeSkyTexture(settings, name));
    skyTables.emplace(settings, texture);
    return texture;
}

}
