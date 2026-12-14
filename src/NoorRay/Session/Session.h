#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "NoorRHI/Commands/CommandList.h"
#include "NoorRHI/Resources/Readback.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Format/Animation.h"
#include "NoorRay/Gpu/GpuScene.h"
#include "NoorRay/Render/MotionBlur.h"
#include "NoorRay/Render/RenderOptions.h"
#include "NoorRay/Render/Renderer.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Session {

using PickResult = std::variant<std::monostate, Scene::InstanceHandle, Scene::GaussianCloudHandle>;

//! The scene, its GPU data and the renderer on one device: the API of the app, the command line tool and the Python module.
class Session {
public:
    //! Shares another session's pipelines on the device, as the material previews do, and takes the texture images a closed session kept.
    [[nodiscard]] std::expected<void, Core::Error> open(NoorRHI::Device& device, std::uint32_t width, std::uint32_t height,
                                                        const std::shared_ptr<Render::PipelineCache>& pipelines = nullptr,
                                                        const std::shared_ptr<Gpu::KeptImages>& keptImages = nullptr);
    //! A session holds the animation of one file; importing a second animated file fails.
    [[nodiscard]] std::expected<void, Core::Error> importFile(const std::filesystem::path& path);
    //! The render settings that saveFile writes: those of the last .nrs file that keeps them, or those that setSceneOptions gave since.
    const std::optional<Render::RenderOptions>& getSceneOptions() const { return sceneOptions; }
    void setSceneOptions(const Render::RenderOptions& options) { sceneOptions = options; }
    [[nodiscard]] std::expected<void, Core::Error> setFrame(int frame);
    //! Blurs the keyed motion of the animation over the shutter about each of its frames; the current frame takes it at once.
    [[nodiscard]] std::expected<void, Core::Error> setMotionBlur(const Render::MotionBlur& blur);
    const Render::MotionBlur& getMotionBlur() const { return motionBlur; }
    [[nodiscard]] std::expected<void, Core::Error> saveFile(const std::filesystem::path& path) const;
    [[nodiscard]] std::expected<void, Core::Error> resize(std::uint32_t width, std::uint32_t height);
    void clear();

    //! Decodes the image into the slot; colour slots read it as sRGB, the others as data. The slot's value is the factor of the texture.
    [[nodiscard]] std::expected<void, Core::Error> loadMaterialTexture(Scene::MaterialHandle material, Scene::TextureSlot slot,
                                                                       const std::filesystem::path& path);
    //! Empties the slot and removes the texture from the scene when nothing else uses it.
    void clearMaterialTexture(Scene::MaterialHandle material, Scene::TextureSlot slot);

    //! Uploads the scene changes before the frame's list opens; after a traced frame, changes that need new kernels wait while those compile.
    [[nodiscard]] std::expected<void, Core::Error> update();
    //! True while the last update kept the scene changes for later, so that the scene must keep the data that they upload.
    bool isHolding() const { return holding; }
    //! Applies the scene changes that update has not, and records one frame into the renderer's display image.
    [[nodiscard]] std::expected<void, Core::Error> record(NoorRHI::CommandList& list);

    //! Copies the primary object id under the pixel; takePick gives the object once the GPU has written it.
    void requestPick(NoorRHI::CommandList& list, std::uint32_t x, std::uint32_t y);
    std::optional<PickResult> takePick();

    //! The shutter times in [0, 1] at evenly spaced quantiles of the shutter curve for motion blur; empty opens the shutter evenly.
    void setShutter(std::vector<float> quantiles) { gpuScene.setShutter(std::move(quantiles)); }

    Scene::Scene& getScene() { return scene; }
    const Scene::Scene& getScene() const { return scene; }
    Render::Renderer& getRenderer() { return renderer; }
    const Render::Renderer& getRenderer() const { return renderer; }
    const Gpu::GpuScene& getGpuScene() const { return gpuScene; }
    void setExactVolumeDensity(const bool exact) { gpuScene.setExactVolumeDensity(exact); }
    const Format::Animation& getAnimation() const { return animation; }
    NoorRHI::Device& getDevice() const { return *device; }

private:
    [[nodiscard]] std::expected<void, Core::Error> ensureCamera();
    //! True when the kernels of the scene changes are ready, or the frames do not wait for them.
    [[nodiscard]] std::expected<bool, Core::Error> isNextReady();

    NoorRHI::Device* device = nullptr;
    Scene::Scene scene;
    Format::Animation animation;
    std::optional<Render::RenderOptions> sceneOptions;
    Render::MotionBlur motionBlur;
    //! The frame of the animation that the scene shows.
    int frame = 0;
    Gpu::GpuScene gpuScene;
    Render::Renderer renderer;
    //! True from update to the record of the same frame.
    bool updated = false;
    bool holding = false;
    //! The camera of the last held frame, so that a camera move restarts the film while the scene waits.
    std::optional<Scene::Camera> heldCamera;
    NoorRHI::Readback<std::uint32_t> pickReadback;
    bool pickPending = false;
};

}
