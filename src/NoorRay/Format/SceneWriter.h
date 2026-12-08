#pragma once

#include <expected>
#include <filesystem>
#include <optional>

#include "NoorRay/Core/Error.h"
#include "NoorRay/Format/AnimationData.h"
#include "NoorRay/Render/RenderOptions.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Format {

class SceneWriter {
public:
    //! options are the render settings that the file keeps, if any.
    [[nodiscard]] static std::expected<void, Core::Error> write(const Scene::Scene& scene, const std::filesystem::path& path,
                                                                const std::optional<Render::RenderOptions>& options = std::nullopt);
    [[nodiscard]] static std::expected<void, Core::Error> write(const Scene::Scene& scene, const AnimationData& animation, const std::filesystem::path& path,
                                                                const std::optional<Render::RenderOptions>& options = std::nullopt);
};

}
