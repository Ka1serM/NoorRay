#include "gaussian/GaussianRenderables.h"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

#include <cmrc/cmrc.hpp>

#include "Realtime/EmbeddedShaders.h"
#include "Scene/Import/AssetPath.h"
#include "Scene/Import/SceneImporter.h"
#include "gaussian/GaussianAbi.h"
#include "gaussian/GaussianCloud.h"
#include "gaussian/GaussianReader.h"

CMRC_DECLARE(noorray_gaussian_shaders);

namespace nr::gaussian {
namespace {

constexpr std::uint8_t SplatRayMask = 0x02;

std::vector<std::uint32_t> shaderWords(const std::string& path)
{
    return spirvWords(cmrc::noorray_gaussian_shaders::get_filesystem().open(path), path);
}

void importGaussianScene(Scene& scene, const std::string& filepath)
{
    const std::filesystem::path filePath = noorray::resolveAssetPath(filepath);
    if (!std::filesystem::exists(filePath))
        throw std::runtime_error("File not found: " + filepath);

    const std::string name = SceneImporter::nameFromPath(filePath.filename().string());
    auto cloud = std::make_unique<GaussianCloud>(scene, name, GaussianReader::read(filePath.string()));
    cloud->setSource("gaussian", filePath.string());
    scene.add(std::move(cloud));
}

}

const RenderableType& splatRenderable()
{
    static const RenderableType type{
        .name = "Gaussian Splat",
        .closestHit = shaderWords("Gaussian/GaussianHit.spv"),
        .anyHit = shaderWords("Gaussian/GaussianAnyHit.spv"),
        .rayMask = SplatRayMask,
        .settings = {
            {"gaussian.shadingMode", GaussianShadingModeSetting,
                static_cast<float>(GaussianShadingDirectColor), 0.0f, 1.0f,
                {"Global Illumination", "Direct Color"}},
            {"gaussian.shDegree", GaussianShDegreeSetting, 3.0f, 0.0f, 3.0f, {}},
        },
    };
    return type;
}

const AovType& proxyOverdrawAov()
{
    static const AovType aov{
        .name = "Proxy Overdraw",
        .slot = GaussianOverdrawAov,
        .displayRange = 1024.0f,
        .primaryRaysOnly = true,
    };
    return aov;
}

RendererExtensions rendererExtensions()
{
    return {{&splatRenderable()}, {&proxyOverdrawAov()}};
}

void registerImportFormat()
{
    SceneImporter::RegisterFormat({
        .sourceTypes = {"gaussian", "ply", "splat", "ksplat", "spz", "sog"},
        .extensions = {".ply", ".splat", ".ksplat", ".spz", ".sog"},
        .importFile = importGaussianScene,
    });
}

}
