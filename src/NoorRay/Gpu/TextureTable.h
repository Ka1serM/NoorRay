#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "NoorRHI/Pipelines/Pipeline.h"
#include "NoorRHI/Resources/Image.h"
#include "NoorRHI/Resources/Sampler.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Gpu {

//! Images a closed session left on its device, reused by the next session; each entry holds its bytes so no other bytes take their address.
struct KeptImages {
    struct Entry {
        Scene::Texture texture;
        std::shared_ptr<NoorRHI::Image> image;
    };
    std::unordered_map<const std::byte*, Entry> entries;
};

//! Kept by handle so adding a texture uploads only it; textures sharing their bytes, as the colour and data use of an image, share one image.
class TextureTable {
public:
    TextureTable() = default;
    TextureTable(const TextureTable&) = delete;
    TextureTable& operator=(const TextureTable&) = delete;
    //! Leaves the images to the kept images of the device.
    ~TextureTable();
    //! The kept images, when there are any, give their images to the textures with the same bytes and take this table's images when it closes.
    [[nodiscard]] std::expected<void, Core::Error> open(NoorRHI::Device& device, const std::shared_ptr<KeptImages>& keptImages = nullptr);
    [[nodiscard]] std::expected<void, Core::Error> update(NoorRHI::Device& device, const Scene::Scene& scene);

    NoorRHI::TextureHandle getTexture(Scene::TextureHandle handle) const;
    //! True when every texel of the texture has alpha 1.
    bool isOpaque(const Scene::TextureHandle handle) const { return opaque.contains(getKey(handle)); }
    //! isOpaque after the next update: a texture without an image yet is opaque as its upload will find it.
    bool willBeOpaque(Scene::TextureHandle handle, const Scene::Texture& texture) const;
    //! True when a lookup of the texture decodes sRGB-encoded texels after the filter.
    bool isSrgb(const Scene::TextureHandle handle) const { return srgb.contains(getKey(handle)); }
    //! The textureChannel bits that fill the channels a one- or two-channel format lacks, as Blender loads it.
    std::uint32_t getChannelFill(Scene::TextureHandle handle) const;
    NoorRHI::SamplerHandle getSampler(Scene::TextureWrap wrap, Scene::TextureFilter filter) const;
    std::size_t getByteSize() const;

private:
    //! The image of a texture, BC7 when it is unconverted RGBA8 and the device has block compression, without the levels above its limit.
    [[nodiscard]] std::expected<NoorRHI::Image, Core::Error> makeImage(NoorRHI::Device& device, const Scene::Texture& texture);
    //! One upload: the GPU changes alpha, converts, filters, drops levels above the limit and encodes RGBA8 as BC7 when compressed.
    [[nodiscard]] std::expected<NoorRHI::Image, Core::Error> prepareTexels(NoorRHI::Device& device, const Scene::Texture& texture, std::uint32_t mipLevels,
                                                                           std::uint32_t dropped, bool compressed);

    static std::uint64_t getKey(const Scene::TextureHandle handle) { return std::uint64_t{handle.generation} << 32 | handle.index; }

    std::unordered_map<std::uint64_t, std::shared_ptr<NoorRHI::Image>> images;
    //! The textures of the images that hold bytes, which the kept images take with them.
    std::unordered_map<std::uint64_t, Scene::Texture> sources;
    std::shared_ptr<KeptImages> kept;
    std::unordered_set<std::uint64_t> opaque;
    std::unordered_set<std::uint64_t> srgb;
    std::unordered_map<std::uint64_t, std::uint32_t> channelFills;
    std::array<NoorRHI::Sampler, 8> samplers;
    NoorRHI::ComputePipeline encoder;
    NoorRHI::ComputePipeline preparer;
};

}
