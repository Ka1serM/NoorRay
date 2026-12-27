#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <noorrhi/noorrhi.hpp>

#include "Shared/Material.h"
#include "Materials/MaterialX/SlangMaterialCompiler.h"
#include "Raytracing/RendererExtensions.h"

// A parameter-block word that holds a scene texture's descriptor handle.
struct MaterialTextureWord
{
    std::uint32_t word{};
    // Index into the scene's textures; one that does not resolve samples white.
    std::uint32_t texture{~0u};
};

// A material's MaterialX surface compiled for the realtime renderer.
struct MaterialShaderProgram
{
    std::shared_ptr<const nr::materialx::MaterialShader> shader;
    std::vector<std::uint32_t> parameters;
    std::vector<MaterialTextureWord> textures;
    // The opacity may be below one somewhere, with this material's values:
    // its geometry is traced with the shader's any-hit stages.
    bool transparent{};
};

// Host-side material resource. The shader record from Shared/Material.h is
// reached through the inherited `data` member; this object owns the published
// buffer and the compiled realtime program that feeds it.
struct Material : noorrhi::Shared<nr::graphics::Material>
{
    // Asset name for inspectors, independent of the editable MaterialX file.
    std::string name;
    MaterialShaderProgram shaderProgram;
    // What draws the material: its MaterialX surface compiled to hit shaders,
    // or, when set, the hit stages of this renderable type, for which the
    // program's parameters are whatever the type reads.
    const RenderableType* renderable{};
    // Set once the material runtime published its program.
    bool compiled{};
    // Index into the owning scene's materials.
    uint32_t sceneIndex{~0u};
    // The scene's material revision when this material's document last
    // changed; a compile of an older document is stale.
    std::uint64_t revision{};

    void upload(noorrhi::Device& device,
        const std::function<std::uint32_t(std::uint32_t)>& resolveTexture);
    bool isSurface() const { return !renderable; }
    void releaseGpu() { shaderParameters = {}; release(); }

    noorrhi::Buffer<std::uint32_t> shaderParameters;
};
