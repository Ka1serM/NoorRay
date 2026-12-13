#include "NoorRay/Gpu/TextureTable.h"

#include <algorithm>
#include <bit>
#include <unordered_set>
#include <utility>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Resources/Buffer.h"
#include "NoorRay/Shaders/Materials/MaterialRecords.h"
#include "NoorRay/Shaders/Materials/TextureRecords.h"
#include "NoorRayShadersVariants.h"

namespace NoorRay::Gpu {

namespace {

constexpr bool hasBorder = NOORRAY_SAMPLER_BORDER;

NoorRHI::AddressMode toAddressMode(const Scene::TextureWrap wrap) {
    switch (wrap) {
    case Scene::TextureWrap::Extend:
        return NoorRHI::AddressMode::ClampToEdge;
    case Scene::TextureWrap::Clip:
        return hasBorder ? NoorRHI::AddressMode::ClampToBorder : NoorRHI::AddressMode::ClampToEdge;
    case Scene::TextureWrap::Mirror:
        return NoorRHI::AddressMode::MirroredRepeat;
    default:
        return NoorRHI::AddressMode::Repeat;
    }
}

//! Smaller textures copy their texels, as reading host memory in place costs an import of its pages.
constexpr std::size_t minHostBytes = std::size_t{4} << 20;

//! The number of the largest levels that the texture limit leaves out; the smallest level stays.
std::uint32_t droppedLevels(const Scene::Texture& texture, const std::uint32_t mipLevels) {
    std::uint32_t dropped = 0;
    while (texture.limit != 0 && dropped + 1 < mipLevels && std::max(texture.width >> dropped, texture.height >> dropped) > texture.limit)
        ++dropped;
    return dropped;
}

bool isRgba8(const NoorRHI::ImageFormat format) {
    return format == NoorRHI::ImageFormat::Rgba8Srgb || format == NoorRHI::ImageFormat::Rgba8Unorm;
}

//! The layout of texels of a format in the buffer of the prepare pass.
std::uint32_t texelLayoutOf(const NoorRHI::ImageFormat format) {
    switch (format) {
    case NoorRHI::ImageFormat::Rgba16Unorm:
        return Shaders::texelLayoutRgba16Unorm;
    case NoorRHI::ImageFormat::Rgba16Float:
        return Shaders::texelLayoutRgba16Float;
    case NoorRHI::ImageFormat::Rgba32Float:
        return Shaders::texelLayoutRgba32Float;
    default:
        return Shaders::texelLayoutRgba8;
    }
}

std::uint32_t wordsOf(const std::uint32_t layout) {
    if (layout == Shaders::texelLayoutRgba8)
        return 1;
    return layout == Shaders::texelLayoutRgba32Float ? 4 : 2;
}

static_assert(Shaders::texelCurveSize == Scene::conversionCurveSize && Shaders::texelMatrixSize == Scene::conversionMatrixSize);

//! True when the format has no alpha, so that it samples alpha 1.
bool hasNoAlpha(const NoorRHI::ImageFormat format) {
    using enum NoorRHI::ImageFormat;
    return format == Bc4Unorm || format == Bc5Unorm || format == Bc6hUfloat || format == Bc6hSfloat;
}

bool isOpaqueTexture(const Scene::Texture& texture) {
    return texture.opaque || texture.alpha == Scene::AlphaChange::Opaque || hasNoAlpha(texture.format);
}

std::uint32_t channelFillOf(const NoorRHI::ImageFormat format) {
    if (format == NoorRHI::ImageFormat::Bc4Unorm)
        return Shaders::textureChannelGray;
    return format == NoorRHI::ImageFormat::Bc5Unorm ? Shaders::textureChannelNormalZ : 0u;
}

std::size_t getSamplerIndex(const Scene::TextureWrap wrap, const Scene::TextureFilter filter) {
    const std::size_t nearest = filter == Scene::TextureFilter::Closest ? 1 : 0;
    return static_cast<std::size_t>(wrap) * 2 + nearest;
}

}

TextureTable::~TextureTable() {
    if (!kept)
        return;
    kept->entries.clear();
    for (auto& [key, texture] : sources)
        if (const auto found = images.find(key); found != images.end()) {
            //! A const read, as a write would copy the bytes that the scene shares.
            const std::byte* bytes = std::as_const(texture.data).data();
            kept->entries.try_emplace(bytes, KeptImages::Entry{std::move(texture), found->second});
        }
}

std::expected<void, Core::Error> TextureTable::open(NoorRHI::Device& device, const std::shared_ptr<KeptImages>& keptImages) {
    kept = keptImages;
    for (std::uint8_t wrap = 0; wrap < 4; ++wrap)
        for (std::uint8_t nearest = 0; nearest < 2; ++nearest) {
            const NoorRHI::AddressMode mode = toAddressMode(static_cast<Scene::TextureWrap>(wrap));
            const NoorRHI::SamplerDesc desc{.filter = nearest ? NoorRHI::Filter::Nearest : NoorRHI::Filter::Linear,
                                            .addressU = mode,
                                            .addressV = mode,
                                            .addressW = mode,
                                            .maxAnisotropy = nearest ? 1.0f : 8.0f};
            if (auto opened = samplers[wrap * 2 + nearest].open(device, desc); !opened)
                return Core::fail(std::move(opened.error()));
        }
    return {};
}

std::expected<NoorRHI::Image, Core::Error> TextureTable::prepareTexels(NoorRHI::Device& device, const Scene::Texture& texture, const std::uint32_t mipLevels,
                                                                       const std::uint32_t dropped, const bool compressed) {
    const bool srgb = texture.format == NoorRHI::ImageFormat::Rgba8Srgb;
    const bool converts = !texture.conversion.empty();
    //! RGBA8 texels stay bytes; the others and converted ones become half floats.
    const NoorRHI::ImageFormat target = isRgba8(texture.format) && !converts ? texture.format : NoorRHI::ImageFormat::Rgba16Float;
    const NoorRHI::ImageFormat format = compressed ? srgb ? NoorRHI::ImageFormat::Bc7Srgb : NoorRHI::ImageFormat::Bc7Unorm : target;
    const std::uint32_t sourceLayout = texelLayoutOf(texture.format);
    const std::uint32_t layout = texelLayoutOf(target);
    const std::uint32_t words = wordsOf(layout);
    const auto widthOf = [&](const std::uint32_t level) { return std::max(texture.width >> level, 1u); };
    const auto heightOf = [&](const std::uint32_t level) { return std::max(texture.height >> level, 1u); };
    const std::size_t baseWords = std::size_t{texture.width} * texture.height * wordsOf(sourceLayout);
    if (texture.data.size() < baseWords * 4 || (converts && texture.conversion.size() != Shaders::texelMatrixSize + 3 * Shaders::texelCurveSize))
        return Core::fail(Core::ErrorCode::InvalidArgument, "texture '" + texture.name + "': its texels or its conversion are too short");
    NoorRHI::Image result;
    const NoorRHI::ImageDesc desc{.width = widthOf(dropped),
                                  .height = heightOf(dropped),
                                  .format = format,
                                  .usage = compressed ? NoorRHI::ImageUsage::Bindless : NoorRHI::ImageUsage::Sampled | NoorRHI::ImageUsage::Bindless,
                                  .mipLevels = mipLevels - dropped,
                                  .name = texture.name};
    if (auto opened = Core::check(result.open(device, desc)); !opened)
        return std::unexpected(std::move(opened.error()));
    //! The texels of the file: host memory that the GPU reads in place where it can, else a copy at the start of the buffer.
    const std::span<const std::uint32_t> base(reinterpret_cast<const std::uint32_t*>(std::as_const(texture.data).data()), baseWords);
    NoorRHI::Buffer<std::uint32_t> host;
    const bool inPlace = device.getFeatures().hostBuffers && base.size_bytes() >= minHostBytes && host.openHost(device, base);
    //! A level that copies to the image as it is has the rows of a copy; the base level replaces the copied texels when layout and rows match.
    struct Level {
        std::size_t offset = 0;
        std::uint32_t stride = 0;
        std::size_t blocks = 0;
    };
    std::vector<Level> levels(mipLevels);
    bool sharesBase = false;
    std::size_t wordCount = inPlace ? 0 : base.size();
    std::size_t blockBytes = 0;
    for (std::uint32_t level = 0; level < mipLevels; ++level) {
        const bool copied = !compressed && level >= dropped;
        levels[level].stride = copied ? NoorRHI::getCopyRowPitch(format, widthOf(level)) / (words * 4) : widthOf(level);
        if (level == 0)
            sharesBase = !inPlace && sourceLayout == layout && levels[0].stride == texture.width;
        if (level != 0 || !sharesBase) {
            levels[level].offset = wordCount;
            wordCount += std::size_t{levels[level].stride} * heightOf(level) * words;
        }
        if (compressed && level >= dropped) {
            levels[level].blocks = blockBytes / sizeof(NoorRHI::uint4);
            blockBytes += NoorRHI::getCopyLevelByteSize(format, widthOf(level), heightOf(level));
        }
    }
    NoorRHI::Buffer<std::uint32_t> texels;
    if (auto opened = Core::check(texels.open(device, wordCount)); !opened)
        return std::unexpected(std::move(opened.error()));
    NoorRHI::Buffer<NoorRHI::uint4> blocks;
    if (compressed)
        if (auto opened = Core::check(blocks.open(device, blockBytes / sizeof(NoorRHI::uint4))); !opened)
            return std::unexpected(std::move(opened.error()));
    NoorRHI::Buffer<float> conversion;
    if (converts)
        if (auto opened = Core::check(conversion.open(device, texture.conversion.size())); !opened)
            return std::unexpected(std::move(opened.error()));
    if (compressed && !encoder)
        if (auto opened = Core::check(encoder.open(device, *Shaders::encodeBc7[0])); !opened)
            return std::unexpected(std::move(opened.error()));
    if (!preparer)
        if (auto opened = Core::check(preparer.open(device, *Shaders::prepareTexels[0])); !opened)
            return std::unexpected(std::move(opened.error()));
    NoorRHI::CommandList list(device);
    if (!inPlace)
        list.upload(texels, base);
    if (converts)
        list.upload(conversion, std::span<const float>(texture.conversion));
    //! Levels filter from the alpha-changed base level, so no level holds colours that alpha hides.
    const auto prepare = [&](const std::uint32_t level, const std::uint32_t change) {
        const std::uint32_t from = level == 0 ? 0 : level - 1;
        const NoorRHI::Ptr<std::uint32_t> source = level != 0 ? texels.getPtr() + levels[from].offset : inPlace ? host.getPtr() : texels.getPtr();
        const std::uint32_t sourceStride = level == 0 ? texture.width : levels[from].stride;
        list.dispatch(preparer, NoorRHI::DispatchSize{widthOf(level), heightOf(level), 1},
                      Shaders::TexelPrepareArguments{source, texels.getPtr() + levels[level].offset, converts ? conversion.getPtr() : NoorRHI::Ptr<float>{},
                                                     widthOf(from), heightOf(from), sourceStride, widthOf(level), heightOf(level), levels[level].stride, level,
                                                     change, srgb ? 1u : 0u, sourceLayout, layout, converts ? 1u : 0u});
    };
    if (texture.alpha != Scene::AlphaChange::None || !sharesBase || converts)
        prepare(0, texture.alpha == Scene::AlphaChange::Opaque     ? Shaders::texelChangeOpaque
                   : texture.alpha == Scene::AlphaChange::Multiply ? Shaders::texelChangeMultiply
                                                                   : Shaders::texelChangeNone);
    for (std::uint32_t level = 1; level < mipLevels; ++level)
        prepare(level, Shaders::texelChangeNone);
    for (std::uint32_t level = dropped; level < mipLevels; ++level) {
        if (!compressed) {
            list.copy(texels, levels[level].offset, result, level - dropped);
            continue;
        }
        const std::uint32_t rowBlocks = NoorRHI::getCopyRowPitch(format, widthOf(level)) / sizeof(NoorRHI::uint4);
        list.dispatch(encoder, NoorRHI::DispatchSize{(widthOf(level) + 3) / 4, (heightOf(level) + 3) / 4, 1},
                      Shaders::Bc7EncodeArguments{texels.getPtr() + levels[level].offset, levels[level].stride, widthOf(level), heightOf(level), rowBlocks,
                                                  blocks.getPtr() + levels[level].blocks});
        list.copy(blocks, levels[level].blocks, result, level - dropped);
    }
    auto token = Core::check(device.submit(std::move(list)));
    if (!token)
        return std::unexpected(std::move(token.error()));
    //! The texels and the blocks of a large texture take several times its memory, so they go before the next texture opens its own.
    if (auto waited = Core::check(device.wait(*token)); !waited)
        return std::unexpected(std::move(waited.error()));
    return result;
}

bool TextureTable::willBeOpaque(const Scene::TextureHandle handle, const Scene::Texture& texture) const {
    if (images.contains(getKey(handle)))
        return isOpaque(handle);
    return isOpaqueTexture(texture);
}

std::expected<void, Core::Error> TextureTable::update(NoorRHI::Device& device, const Scene::Scene& scene) {
    const Core::SlotMap<Scene::Texture>& textures = scene.getTextures();
    std::unordered_set<std::uint64_t> live;
    //! The images by the bytes they hold, so that textures that share their bytes upload them once.
    struct Uploaded {
        std::shared_ptr<NoorRHI::Image> image;
        const Scene::Texture* texture = nullptr;
        bool opaque = false;
    };
    std::unordered_map<const std::byte*, Uploaded> byBytes;
    const auto sameKind = [](const Scene::Texture& texture, const Scene::Texture& other) {
        return texture.format == other.format && texture.width == other.width && texture.height == other.height && texture.levels == other.levels
               && texture.alpha == other.alpha && texture.limit == other.limit && texture.compact == other.compact && texture.conversion == other.conversion;
    };
    for (std::uint32_t dense = 0; dense < textures.size(); ++dense) {
        const std::uint64_t key = getKey(textures.keyAt(dense));
        live.insert(key);
        const Scene::Texture& texture = textures.getValues()[dense];
        if (texture.srgb)
            srgb.insert(key);
        else
            srgb.erase(key);
        if (const std::uint32_t fill = channelFillOf(texture.format); fill != 0)
            channelFills.insert_or_assign(key, fill);
        else
            channelFills.erase(key);
        const std::byte* bytes = texture.data.empty() ? nullptr : texture.data.data();
        if (const auto found = images.find(key); found != images.end()) {
            if (bytes)
                byBytes.try_emplace(bytes, Uploaded{found->second, &texture, opaque.contains(key)});
            continue;
        }
        if (bytes)
            if (const auto shared = byBytes.find(bytes); shared != byBytes.end() && sameKind(texture, *shared->second.texture)) {
                if (shared->second.opaque)
                    opaque.insert(key);
                images.emplace(key, shared->second.image);
                continue;
            }
        const bool isOpaque = isOpaqueTexture(texture);
        if (isOpaque)
            opaque.insert(key);
        std::shared_ptr<NoorRHI::Image> image;
        if (kept && bytes)
            if (const auto found = kept->entries.find(bytes); found != kept->entries.end() && sameKind(texture, found->second.texture))
                image = found->second.image;
        if (!image) {
            std::expected<NoorRHI::Image, Core::Error> made = makeImage(device, texture);
            if (!made)
                return std::unexpected(std::move(made.error()));
            image = std::make_shared<NoorRHI::Image>(std::move(*made));
        }
        if (bytes) {
            byBytes.try_emplace(bytes, Uploaded{image, &texture, isOpaque});
            sources.insert_or_assign(key, texture);
        }
        images.emplace(key, std::move(image));
    }
    //! The kept images that the first textures did not take hold memory that the scene does not use.
    if (kept && !live.empty())
        kept->entries.clear();
    std::erase_if(images, [&](const auto& entry) { return !live.contains(entry.first); });
    std::erase_if(sources, [&](const auto& entry) { return !live.contains(entry.first); });
    std::erase_if(opaque, [&](const std::uint64_t key) { return !live.contains(key); });
    std::erase_if(srgb, [&](const std::uint64_t key) { return !live.contains(key); });
    std::erase_if(channelFills, [&](const auto& entry) { return !live.contains(entry.first); });
    return {};
}

std::expected<NoorRHI::Image, Core::Error> TextureTable::makeImage(NoorRHI::Device& device, const Scene::Texture& texture) {
    const auto failed = [&](const std::string& message) { return Core::fail(Core::ErrorCode::Gpu, "texture '" + texture.name + "': " + message); };
    //! Block-compressed textures bring their own levels, as the GPU cannot filter blocks into new ones.
    const bool blocks = NoorRHI::getFormatInfo(texture.format).blockExtent > 1;
    const auto mipLevels =
        blocks ? static_cast<std::uint32_t>(texture.levels.size()) : static_cast<std::uint32_t>(std::bit_width(std::max(texture.width, texture.height)));
    const std::uint32_t dropped = droppedLevels(texture, mipLevels);
    //! BC7 keeps an RGBA8 texture at a quarter of its memory; a texture smaller than a block has none to save.
    if (Scene::isPreparedOnGpu(texture)) {
        const bool compressed = isRgba8(texture.format) && texture.conversion.empty() && device.getFeatures().blockCompression
                                && std::size_t{std::max(texture.width >> dropped, 1u)} * std::max(texture.height >> dropped, 1u) >= 16;
        std::expected<NoorRHI::Image, Core::Error> prepared = prepareTexels(device, texture, mipLevels, dropped, compressed);
        if (!prepared)
            return failed(prepared.error().message);
        return prepared;
    }
    const auto open = [&](NoorRHI::Image& image, const std::uint32_t level) {
        const NoorRHI::ImageDesc desc{.width = std::max(texture.width >> level, 1u),
                                      .height = std::max(texture.height >> level, 1u),
                                      .format = texture.format,
                                      .usage = NoorRHI::ImageUsage::Sampled | NoorRHI::ImageUsage::Bindless,
                                      .mipLevels = mipLevels - level,
                                      .name = texture.name};
        return image.open(device, desc);
    };
    NoorRHI::Image image;
    if (auto opened = open(image, 0); !opened)
        return failed(opened.error().message);
    if (auto uploaded = image.upload(texture.data); !uploaded)
        return failed(uploaded.error().message);
    if (dropped == 0)
        return image;
    //! The levels within the limit move to a smaller image on the GPU.
    NoorRHI::Image kept;
    if (auto opened = open(kept, dropped); !opened)
        return failed(opened.error().message);
    NoorRHI::CommandList list(device);
    for (std::uint32_t level = dropped; level < mipLevels; ++level)
        list.copy(image, kept, NoorRHI::ImageCopy{.sourceLevel = level, .destinationLevel = level - dropped});
    auto token = Core::check(device.submit(std::move(list)));
    if (!token)
        return std::unexpected(std::move(token.error()));
    if (auto waited = Core::check(device.wait(*token)); !waited)
        return std::unexpected(std::move(waited.error()));
    return kept;
}

std::uint32_t TextureTable::getChannelFill(const Scene::TextureHandle handle) const {
    const auto found = channelFills.find(getKey(handle));
    return found != channelFills.end() ? found->second : 0u;
}

NoorRHI::TextureHandle TextureTable::getTexture(const Scene::TextureHandle handle) const {
    const auto found = images.find(getKey(handle));
    return found == images.end() ? NoorRHI::TextureHandle{} : found->second->getSampledHandle();
}

NoorRHI::SamplerHandle TextureTable::getSampler(const Scene::TextureWrap wrap, const Scene::TextureFilter filter) const {
    return samplers[getSamplerIndex(wrap, filter)].getHandle();
}

std::size_t TextureTable::getByteSize() const {
    std::size_t bytes = 0;
    std::unordered_set<const NoorRHI::Image*> counted;
    for (const auto& [key, image] : images)
        if (counted.insert(image.get()).second)
            bytes += image->getByteSize();
    return bytes;
}

}
