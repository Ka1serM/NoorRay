#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Resources/Readback.h"
#include "NoorRay.Python/Blender/SceneSync.h"
#include "NoorRay.Python/GlInterop.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Render/PipelineCache.h"
#include "NoorRay/Render/RenderOptions.h"
#include "NoorRay/Session/Session.h"

namespace NoorRay::Python {

//! The Blender add-on passes every setting, so the defaults matter only to the app.
using EngineSettings = Render::RenderOptions;

//! A camera as a view and projection matrix give it: the shift is the image centre in normalized device coordinates.
struct CameraView {
    Core::Transform transform;
    bool orthographic = false;
    float verticalFov = 0.6981317f;
    float orthographicHeight = 10.0f;
    Core::float2 shift;
    float near = 0.01f;
    float far = 10000.0f;
    //! The width over the height of the view, which a film kept at its old size during a resize does not have; 0 takes the film's.
    float aspect = 0.0f;
    //! A view through the camera of the scene has its depth of field.
    bool throughCamera = false;
    //! The part of the image of the scene camera that the film covers, for a panoramic camera.
    std::optional<Core::float4> window;
};

//! A geometry pass of the first camera sample of each pixel, or the film before its denoise.
enum class FilmPass : std::uint8_t { Depth, Normal, DiffuseColor, NoisyImage };

struct FrameRange {
    int first = 0;
    int last = 0;
};

//! Writes a depsgraph as a .nrs file and returns the warnings: its current frame, or the animation of the frames. The caller holds the GIL.
[[nodiscard]] std::expected<std::vector<std::string>, Core::Error> exportScene(const Object& depsgraph, const std::filesystem::path& path, bool approximate,
                                                                               std::optional<FrameRange> frames, const std::optional<EngineSettings>& options);

//! The device of an engine, which all engines share, and the pipelines and kept texture images that it takes alone and leaves to the next engine.
class KeptDevice {
public:
    KeptDevice() = default;
    KeptDevice(const KeptDevice&) = delete;
    KeptDevice& operator=(const KeptDevice&) = delete;
    ~KeptDevice();
    //! Takes the shared device, made once: by prepareDevice when the add-on loads, else by the first engine.
    [[nodiscard]] std::expected<void, Core::Error> open();

    NoorRHI::Device device;
    std::shared_ptr<Render::PipelineCache> pipelines;
    //! The texture images of the last closed engine; after the device, so that they go first.
    std::shared_ptr<Gpu::KeptImages> images;
    //! True when the engine could not finish its frames, as after a GPU fault: the device is not shared any longer.
    bool lost = false;
};

//! An engine that opens while the thread compiles the viewport kernels waits for it.
void prepareDevice();
//! Frees the shared device of the module; the module calls it when Python ends.
void releaseDevice();

//! A device and a session for one Python object: the Blender render engine creates one per viewport and one per final render.
class Engine {
public:
    Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    ~Engine();
    [[nodiscard]] std::expected<void, Core::Error> open(std::uint32_t width, std::uint32_t height);
    //! Brings the scene to the Blender depsgraph; it reads the depsgraph through bpy, so the caller holds the GIL.
    [[nodiscard]] std::expected<void, Core::Error> sync(const Object& depsgraph, bool approximate);
    //! Reads the transforms and the deformed vertices at the time of the depsgraph as motion key key of keys, after a sync at the frame.
    [[nodiscard]] std::expected<void, Core::Error> syncMotion(const Object& depsgraph, std::uint32_t key, std::uint32_t keys);
    //! The lighting of a rendered viewport, which the next sync applies.
    void setLighting(ViewportLighting lighting) { blender.setLighting(std::move(lighting)); }
    //! The shutter times in [0, 1] at evenly spaced quantiles of the shutter curve; none turns motion blur off and removes the motion keys.
    void setShutter(std::vector<float> quantiles);
    //! A frame of an animation render job; the frame right after the last one of the job continues its denoiser history (Renderer::setFilmContinues).
    struct AnimationFrame {
        std::uint64_t job = 0;
        std::int64_t frame = 0;
        bool operator==(const AnimationFrame&) const = default;
    };
    //! Whether the frame goes on from the last frame of the session.
    bool continuesAnimation(const AnimationFrame& frame) const { return lastAnimationFrame == AnimationFrame{frame.job, frame.frame - 1}; }
    void setAnimationFrame(const std::optional<AnimationFrame>& frame);
    //! A frame that would repeat the samples of the last film keeps that film, as a second denoiser pass over the same samples changes it.
    bool holdsFrame() const { return held; }
    [[nodiscard]] std::expected<void, Core::Error> resize(std::uint32_t width, std::uint32_t height);
    void configure(const EngineSettings& settings);
    //! A call with a new view restarts the accumulation; later syncs keep the view.
    [[nodiscard]] std::expected<void, Core::Error> setCamera(const CameraView& view);
    //! Sets the part of the image that the film covers: left, top, right and bottom from 0 to 1.
    [[nodiscard]] std::expected<void, Core::Error> crop(Core::float4 window);
    //! Moves the camera of the scene to one eye of a stereo view: its transform and its horizontal sensor offset in metres.
    [[nodiscard]] std::expected<void, Core::Error> setEye(const Core::Transform& transform, float offsetX);
    //! Renders one frame; a viewport with shared images waits up to a limit for the GPU and OpenGL, and returns false without a frame past it.
    [[nodiscard]] std::expected<bool, Core::Error> render();
    //! Renders frames until the film is complete, polling at most every interval; returns false when poll stopped the film.
    [[nodiscard]] std::expected<bool, Core::Error> renderFilm(const std::function<bool()>& poll, std::chrono::nanoseconds interval);
    //! Denoises a final render that stopped before its samples; a complete one is denoised already.
    [[nodiscard]] std::expected<void, Core::Error> denoise();
    //! Writes the linear RGBA film, top row first.
    [[nodiscard]] std::expected<void, Core::Error> read(std::span<float> pixels);
    //! Writes a pass in Blender's space, top row first: one float per pixel for depth, four for the noisy image, else three.
    [[nodiscard]] std::expected<void, Core::Error> readPass(FilmPass pass, std::span<float> values);
    //! Shares two film images with the current OpenGL context, which render and presentGl then need; the target is the last drawn RGBA16F texture.
    [[nodiscard]] std::expected<void, Core::Error> openGl();
    //! Copies the last rendered frame into the OpenGL target on the GPU, top row first; without a new frame the target keeps the last one.
    [[nodiscard]] std::expected<bool, Core::Error> presentGl();
    //! Renders into two images that the CPU copies, for a Blender that cannot share images, as with its Vulkan backend; readCopy then reads them.
    [[nodiscard]] std::expected<void, Core::Error> openCopy();
    //! Writes the newest finished frame as RGBA half floats, top row first, 8 bytes per pixel; false when there is no new frame to copy yet.
    [[nodiscard]] std::expected<bool, Core::Error> readCopy(std::span<std::uint32_t> pixels);
    //! True when a redraw has work: a finished frame to show, or room for the next frame. It needs no OpenGL context, so a timer can ask it.
    bool isReady();
    //! True when a rendered frame waits for readCopy or presentGl.
    bool isCopyPending() const {
        return std::ranges::any_of(copySerials, [](const std::uint64_t serial) { return serial != 0; });
    }

    //! A change restarts the film in the next render; the viewport completes after samples realtime frames, or samples accumulated ones once it is still.
    bool isComplete() const { return !changed && session.getRenderer().isComplete(); }
    std::uint32_t getSampleCount() const { return session.getRenderer().getSampleCount(); }
    std::string getCompileNotice() const { return session.getRenderer().getCompileNotice(); }
    Render::CompileProgress getCompileProgress() const { return session.getRenderer().getCompileProgress(); }
    //! The size of the last resize, also before the next render opens it.
    std::uint32_t getWidth() const { return session.getRenderer().getRequestedWidth(); }
    std::uint32_t getHeight() const { return session.getRenderer().getRequestedHeight(); }
    //! The warnings of the last sync.
    std::span<const std::string> getWarnings() const { return warnings; }

private:
    void setProjection(Scene::Camera& camera, const CameraView& view) const;
    //! The view keeps its own place; only a view through the scene camera, or a final render, takes the motion keys of the camera.
    void applyCameraMotion();
    [[nodiscard]] std::expected<void, Core::Error> submit(NoorRHI::CommandList&& list);
    //! Drops the finished frames from inFlight, and notes whether the last of them was slow.
    void retireFinished();

    //! The first member, so that it ends after the session.
    KeptDevice kept;
    Session::Session session;
    NoorRHI::Readback<NoorRHI::float4> film;
    //! The display-size copy of the DLSS-RR image, which read downloads.
    NoorRHI::Buffer<NoorRHI::float4> upscaled;
    //! The render writes one image while OpenGL copies the other.
    std::array<NoorRHI::Image, GlInterop::slotCount> shared;
    GlInterop gl;
    //! The slot of the last frame that wrote a shared image.
    std::size_t sharedSlot = 0;
    //! True when render writes the images of shared for readCopy instead of OpenGL.
    bool copies = false;
    //! The half-float frames of the shared images, which the GPU writes while the CPU reads the other.
    std::array<NoorRHI::Buffer<NoorRHI::uint2>, GlInterop::slotCount> packed;
    std::array<NoorRHI::Readback<NoorRHI::uint2>, GlInterop::slotCount> copied;
    //! The frames of the shared images, and the order of those that wait for readCopy or presentGl; 0 has none.
    std::array<NoorRHI::Token, GlInterop::slotCount> copyTokens{};
    std::array<std::uint64_t, GlInterop::slotCount> copySerials{};
    std::uint64_t copySerial = 0;
    //! True once readCopy wrote a frame of the current images.
    bool copyShown = false;
    //! The frames that render submitted without a wait, oldest first.
    std::deque<NoorRHI::Token> inFlight;
    //! When render submitted each frame of inFlight.
    std::deque<std::chrono::steady_clock::time_point> submitted;
    //! True when the last finished frame took longer than a redraw should wait: presentGl then shows only finished frames.
    bool slow = false;
    SceneSync blender;
    std::vector<std::string> warnings;
    std::optional<CameraView> view;
    std::optional<Core::float4> window;
    bool changed = true;
    std::optional<AnimationFrame> lastAnimationFrame;
    std::optional<Render::RendererSettings> filmSettings;
    std::optional<std::vector<float>> shutterQuantiles;
    bool held = false;
    //! The frames since the last change, for DLSS-RR.
    std::uint32_t frames = 0;
};

}
