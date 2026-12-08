#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "NoorRHI/Pipelines/Pipeline.h"
#include "NoorRHI/Resources/Image.h"
#include "NoorRHI/Resources/Sampler.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Gpu {

//! One sampled image per scene texture, kept by handle so that adding a texture uploads only that texture, and one sampler per wrap and filter mode.
class TextureTable {
public:
    [[nodiscard]] std::expected<void, Core::Error> open(NoorRHI::Device& device);
    [[nodiscard]] std::expected<void, Core::Error> update(NoorRHI::Device& device, const Scene::Scene& scene);

    NoorRHI::TextureHandle getTexture(Scene::TextureHandle handle) const;
    //! True when every texel of the texture has alpha 1.
    bool isOpaque(const Scene::TextureHandle handle) const { return opaque.contains(getKey(handle)); }
    NoorRHI::SamplerHandle getSampler(Scene::TextureWrap wrap, Scene::TextureFilter filter) const;
    std::size_t getByteSize() const;

private:
    //! An RGBA8 texture as a BC7 image with a full mip chain, encoded on the GPU from the mips of a temporary RGBA8 image.
    [[nodiscard]] std::expected<NoorRHI::Image, Core::Error> compress(NoorRHI::Device& device, const Scene::Texture& texture, std::uint32_t mipLevels);

    static std::uint64_t getKey(const Scene::TextureHandle handle) { return std::uint64_t{handle.generation} << 32 | handle.index; }

    std::unordered_map<std::uint64_t, NoorRHI::Image> images;
    std::unordered_set<std::uint64_t> opaque;
    std::array<NoorRHI::Sampler, 8> samplers;
    NoorRHI::ComputePipeline encoder;
};

}
