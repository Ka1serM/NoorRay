#include "NoorRay/Gpu/TextureTable.h"

#include <algorithm>
#include <bit>
#include <unordered_set>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Resources/Buffer.h"
#include "NoorRay/Materials/TextureCache.h"
#include "NoorRay/Shaders/Materials/TextureRecords.h"
#include "NoorRayShadersVariants.h"

namespace NoorRay::Gpu {

namespace {

NoorRHI::AddressMode toAddressMode(const Scene::TextureWrap wrap, const bool hasBorder) {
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

std::size_t getSamplerIndex(const Scene::TextureWrap wrap, const Scene::TextureFilter filter) {
    const std::size_t nearest = filter == Scene::TextureFilter::Closest ? 1 : 0;
    return static_cast<std::size_t>(wrap) * 2 + nearest;
}

}

std::expected<void, Core::Error> TextureTable::open(NoorRHI::Device& device) {
    //! WebGPU has no border colour, so Clip falls back to the edge texel there.
    constexpr bool hasBorder = !NOORRAY_WEBGPU;
    for (std::uint8_t wrap = 0; wrap < 4; ++wrap)
        for (std::uint8_t nearest = 0; nearest < 2; ++nearest) {
            const NoorRHI::AddressMode mode = toAddressMode(static_cast<Scene::TextureWrap>(wrap), hasBorder);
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

std::expected<NoorRHI::Image, Core::Error> TextureTable::compress(NoorRHI::Device& device, const Scene::Texture& texture, const std::uint32_t mipLevels) {
    const bool srgb = texture.format == NoorRHI::ImageFormat::Rgba8Srgb;
    const NoorRHI::ImageFormat format = srgb ? NoorRHI::ImageFormat::Bc7Srgb : NoorRHI::ImageFormat::Bc7Unorm;
    NoorRHI::Image source;
    const NoorRHI::ImageDesc sourceDesc{.width = texture.width,
                                        .height = texture.height,
                                        .format = texture.format,
                                        .usage = NoorRHI::ImageUsage::Bindless,
                                        .mipLevels = mipLevels,
                                        .name = texture.name};
    if (auto opened = Core::check(source.open(device, sourceDesc)); !opened)
        return std::unexpected(std::move(opened.error()));
    if (auto uploaded = Core::check(source.upload(texture.data)); !uploaded)
        return std::unexpected(std::move(uploaded.error()));
    NoorRHI::Image result;
    const NoorRHI::ImageDesc desc{.width = texture.width,
                                  .height = texture.height,
                                  .format = format,
                                  .usage = NoorRHI::ImageUsage::Bindless,
                                  .mipLevels = mipLevels,
                                  .name = texture.name};
    if (auto opened = Core::check(result.open(device, desc)); !opened)
        return std::unexpected(std::move(opened.error()));
    std::vector<std::size_t> offsets;
    std::size_t bytes = 0;
    for (std::uint32_t level = 0; level < mipLevels; ++level) {
        offsets.push_back(bytes);
        bytes += NoorRHI::getCopyLevelByteSize(format, std::max(texture.width >> level, 1u), std::max(texture.height >> level, 1u));
    }
    NoorRHI::Buffer<NoorRHI::uint4> blocks;
    if (auto opened = Core::check(blocks.open(device, bytes / sizeof(NoorRHI::uint4))); !opened)
        return std::unexpected(std::move(opened.error()));
    if (!encoder)
        if (auto opened = Core::check(encoder.open(device, *Shaders::encodeBc7[0])); !opened)
            return std::unexpected(std::move(opened.error()));
    NoorRHI::CommandList list(device);
    for (std::uint32_t level = 0; level < mipLevels; ++level) {
        const std::uint32_t width = std::max(texture.width >> level, 1u);
        const std::uint32_t height = std::max(texture.height >> level, 1u);
        const std::uint32_t rowBlocks = NoorRHI::getCopyRowPitch(format, width) / sizeof(NoorRHI::uint4);
        const std::size_t first = offsets[level] / sizeof(NoorRHI::uint4);
        list.dispatch(encoder, NoorRHI::DispatchSize{(width + 3) / 4, (height + 3) / 4, 1},
                      Shaders::Bc7EncodeArguments{source.getSampledHandle(), level, width, height, rowBlocks, srgb ? 1u : 0u, blocks.getPtr() + first});
        list.copy(blocks, first, result, level);
    }
    auto token = Core::check(device.submit(std::move(list)));
    if (!token)
        return std::unexpected(std::move(token.error()));
    //! The uncompressed source and the blocks of a large texture take several times its memory, so they go before the next texture opens its own.
    if (auto waited = Core::check(device.wait(*token)); !waited)
        return std::unexpected(std::move(waited.error()));
    return result;
}

std::expected<void, Core::Error> TextureTable::update(NoorRHI::Device& device, const Scene::Scene& scene) {
    const Core::SlotMap<Scene::Texture>& textures = scene.getTextures();
    std::unordered_set<std::uint64_t> live;
    for (std::uint32_t dense = 0; dense < textures.size(); ++dense) {
        const std::uint64_t key = getKey(textures.keyAt(dense));
        live.insert(key);
        if (images.contains(key))
            continue;
        const Scene::Texture& texture = textures.getValues()[dense];
        if (Materials::TextureCache::hasOpaqueAlpha(texture))
            opaque.insert(key);
        //! Block-compressed textures bring their own levels, as the GPU cannot filter blocks into new ones.
        const bool blocks = NoorRHI::getFormatInfo(texture.format).blockExtent > 1;
        const auto mipLevels =
            blocks ? static_cast<std::uint32_t>(texture.levels.size()) : static_cast<std::uint32_t>(std::bit_width(std::max(texture.width, texture.height)));
        //! BC7 keeps an RGBA8 texture at a quarter of its memory; a 1x1 texture has no block to save.
        const bool rgba8 = texture.format == NoorRHI::ImageFormat::Rgba8Srgb || texture.format == NoorRHI::ImageFormat::Rgba8Unorm;
        if (device.getFeatures().blockCompression && rgba8 && texture.levels.size() == 1 && texture.width * texture.height >= 16) {
            std::expected<NoorRHI::Image, Core::Error> compressed = compress(device, texture, mipLevels);
            if (!compressed)
                return Core::fail(Core::ErrorCode::Gpu, "texture '" + texture.name + "': " + compressed.error().message);
            images.emplace(key, std::move(*compressed));
            continue;
        }
        const NoorRHI::ImageDesc desc{.width = texture.width,
                                      .height = texture.height,
                                      .format = texture.format,
                                      .usage = NoorRHI::ImageUsage::Bindless,
                                      .mipLevels = mipLevels,
                                      .name = texture.name};
        NoorRHI::Image image;
        if (auto opened = image.open(device, desc); !opened)
            return Core::fail(Core::ErrorCode::Gpu, "texture '" + texture.name + "': " + opened.error().message);
        if (auto uploaded = image.upload(texture.data); !uploaded)
            return Core::fail(Core::ErrorCode::Gpu, "texture '" + texture.name + "': " + uploaded.error().message);
        images.emplace(key, std::move(image));
    }
    std::erase_if(images, [&](const auto& entry) { return !live.contains(entry.first); });
    std::erase_if(opaque, [&](const std::uint64_t key) { return !live.contains(key); });
    return {};
}

NoorRHI::TextureHandle TextureTable::getTexture(const Scene::TextureHandle handle) const {
    const auto found = images.find(getKey(handle));
    return found == images.end() ? NoorRHI::TextureHandle{} : found->second.getSampledHandle();
}

NoorRHI::SamplerHandle TextureTable::getSampler(const Scene::TextureWrap wrap, const Scene::TextureFilter filter) const {
    return samplers[getSamplerIndex(wrap, filter)].getHandle();
}

std::size_t TextureTable::getByteSize() const {
    std::size_t bytes = 0;
    for (const auto& [key, image] : images)
        bytes += image.getByteSize();
    return bytes;
}

}
