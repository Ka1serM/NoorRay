#pragma once

#include <expected>
#include <filesystem>
#include <optional>

#include "NoorRay/Core/Error.h"
#include "NoorRay/Format/Animation.h"
#include "NoorRay/Render/RenderOptions.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Import {

//! Chooses the importer by file extension, adds the file's contents to the scene and gives the file's animation.
class SceneImporter {
public:
    //! options takes the render settings of a .nrs file that keeps them.
    [[nodiscard]] static std::expected<Format::Animation, Core::Error> import(const std::filesystem::path& path, Scene::Scene& scene,
                                                                              std::optional<Render::RenderOptions>* options = nullptr);
    static bool isSupported(const std::filesystem::path& path);
};

}
