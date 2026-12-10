#pragma once

#include <cstdint>
#include <expected>
#include <span>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Pipelines/Pipeline.h"
#include "NoorRHI/Resources/Buffer.h"
#include "NoorRHI/Resources/Image.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Gpu/GraphBakes.h"
#include "NoorRay/Scene/Scene.h"
#include "NoorRay/Shaders/Common/GpuRecords.h"

namespace NoorRay::Gpu {

class TextureTable;

//! The device bakes a world graph into RGB9E5 images and builds the luminance pyramid that samples the map, all in one submission with nothing sent back.
class EnvironmentBuffers {
public:
    //! The pyramid base is the largest power of two at most this wide and at most the map width, by half that.
    static constexpr std::uint32_t maxWidth = 1024;

    [[nodiscard]] std::expected<void, Core::Error> update(NoorRHI::Device& device, const Scene::Scene& scene, const TextureTable& textures, GraphBakes& bakes);
    void fill(Shaders::SceneData& record) const;
    //! The factor of the environment weight against the lights; the device multiplies in the mean luminance of a map.
    float getSelectionScale() const { return selectionScale; }
    std::uint32_t getHidden() const { return hidden; }

private:
    [[nodiscard]] std::expected<void, Core::Error> bake(NoorRHI::Device& device, const Scene::Scene& scene, const TextureTable& textures, GraphBakes& bakes);
    //! Records the pyramid of a map of mapWidth by mapHeight texels.
    [[nodiscard]] std::expected<void, Core::Error> measure(NoorRHI::Device& device, NoorRHI::CommandList& list, NoorRHI::TextureHandle map,
                                                           std::uint32_t mapWidth, std::uint32_t mapHeight);

    //! The baked maps of a world graph: for all rays, and for camera rays when the graph reads the ray type.
    NoorRHI::Image image;
    NoorRHI::Image cameraImage;
    std::uint64_t bakedKey = 0;
    NoorRHI::ComputePipeline cellPipeline;
    NoorRHI::ComputePipeline pyramidPipeline;
    NoorRHI::Buffer<float> pyramid;
    //! The map that the pyramid weighs.
    std::uint64_t measuredKey = 0;
    NoorRHI::TextureHandle texture;
    NoorRHI::SamplerHandle sampler;
    NoorRHI::SamplerHandle nearest;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    Core::float3 color;
    float strength = 0.0f;
    float rotation = 0.0f;
    std::uint32_t hidden = 0;
    float cameraView = Shaders::environmentTransparent;
    float selectionScale = 0.0f;
};

}
