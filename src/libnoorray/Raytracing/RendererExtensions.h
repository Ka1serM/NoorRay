#pragma once

#include <cstdint>
#include <string>
#include <vector>

// What a renderer extension adds without the renderer knowing about it: a
// kind of geometry with hit stages of its own, images its stages write, and
// the settings those stages read. Extensions are objects that outlive every
// scene and renderer that refers to them, by address.

// A setting an extension's shaders read as Frame::extensionSettings[slot].
// Its value comes from RenderSettings::custom under `name`.
struct RenderSetting
{
    std::string name;
    // Unique among all registered settings, below nr::graphics::ExtensionSettingCount.
    uint32_t slot{};
    float defaultValue{};
    float min{};
    float max{};
    // When not empty the value is the index of one of these.
    std::vector<std::string> options;
};

// Geometry drawn by hit stages of its own instead of a compiled MaterialX
// surface. A material that names a renderable type (Material::renderable)
// carries the type's parameters, and a mesh drawn with it is traced by the
// renderers that support the type. Both stages have entry point "main".
struct RenderableType
{
    std::string name;
    std::vector<std::uint32_t> closestHit;
    std::vector<std::uint32_t> anyHit;
    // The TLAS visibility mask of its instances: one bit outside
    // nr::graphics::RaytracingMaskMesh, unique among registered types.
    std::uint8_t rayMask{};
    std::vector<RenderSetting> settings;
};

// An image of the renderer's output resolution that hit stages write at
// DispatchRaysIndex() through Frame::extensionAovImages. The viewport shows it
// as BufferVisualization::CustomAov + its index among the registered AOVs.
struct AovType
{
    std::string name;
    // Unique among all registered AOVs, below nr::graphics::ExtensionAovCount:
    // the index of the image in Frame::extensionAovImages.
    std::uint32_t slot{};
    // The value that displays as white.
    float displayRange{1.0f};
    // While it is shown, the renderer traces one ray through the centre of
    // each pixel and lens, with no bounces.
    bool primaryRaysOnly{};
};

struct RendererExtensions
{
    std::vector<const RenderableType*> renderables;
    std::vector<const AovType*> aovs;

    // Throws when the extensions' settings, ray masks or AOVs collide or do not
    // fit in the frame record.
    void validate() const;
};
