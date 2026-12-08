#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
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

//! A geometry pass of the first camera sample of each pixel.
enum class FilmPass : std::uint8_t { Depth, Normal, DiffuseColor };

struct FrameRange {
    int first = 0;
    int last = 0;
};

//! Writes a depsgraph as a .nrs file and returns the warnings: its current frame, or the animation of the frames. The caller holds the GIL.
[[nodiscard]] std::expected<std::vector<std::string>, Core::Error> exportScene(const Object& depsgraph, const std::filesystem::path& path, bool approximate,
                                                                               std::optional<FrameRange> frames, const std::optional<EngineSettings>& options);

//! The device and pipelines of an engine. A Vulkan device takes seconds to make, so the destructor keeps one idle device for the next engine.
class KeptDevice {
public:
    KeptDevice() = default;
    KeptDevice(const KeptDevice&) = delete;
    KeptDevice& operator=(const KeptDevice&) = delete;
    ~KeptDevice();
    //! Takes the idle device when there is one, else makes a device.
    [[nodiscard]] std::expected<void, Core::Error> open();

    NoorRHI::Device device;
    std::shared_ptr<Render::PipelineCache> pipelines;
};

//! Makes the idle device on a thread, so that the first engine does not wait for it; an engine that opens meanwhile waits for the thread.
void prepareIdleDevice();
//! Frees the idle device; the module calls it when Python ends.
void releaseIdleDevice();

//! A device and a session for one Python object: the Blender render engine creates one per viewport and one per final render.
class Engine {
public:
    [[nodiscard]] std::expected<void, Core::Error> open(std::uint32_t width, std::uint32_t height);
    //! Brings the scene to the Blender depsgraph; it reads the depsgraph through bpy, so the caller holds the GIL.
    [[nodiscard]] std::expected<void, Core::Error> sync(const Object& depsgraph, bool approximate);
    //! Reads the transforms at the time of the depsgraph as motion key key of keys, after a sync at the frame.
    [[nodiscard]] std::expected<void, Core::Error> syncMotion(const Object& depsgraph, std::uint32_t key, std::uint32_t keys);
    //! The shutter times in [0, 1] at evenly spaced quantiles of the shutter curve; none turns motion blur off and removes the motion keys.
    void setShutter(std::vector<float> quantiles);
    [[nodiscard]] std::expected<void, Core::Error> resize(std::uint32_t width, std::uint32_t height);
    void configure(const EngineSettings& settings);
    //! A call with a new view restarts the accumulation; later syncs keep the view.
    [[nodiscard]] std::expected<void, Core::Error> setCamera(const CameraView& view);
    //! Sets the part of the image that the film covers: left, top, right and bottom from 0 to 1.
    [[nodiscard]] std::expected<void, Core::Error> crop(Core::float4 window);
    //! Moves the camera of the scene to one eye of a stereo view: its transform and its horizontal sensor offset in metres.
    [[nodiscard]] std::expected<void, Core::Error> setEye(const Core::Transform& transform, float offsetX);
    [[nodiscard]] std::expected<void, Core::Error> render();
    //! Denoises a final render that stopped before its samples; a complete one is denoised already.
    [[nodiscard]] std::expected<void, Core::Error> denoise();
    //! Writes the linear RGBA film, top row first.
    [[nodiscard]] std::expected<void, Core::Error> read(std::span<float> pixels);
    //! Writes a geometry pass in Blender's space, top row first: one float per pixel for depth, else three.
    [[nodiscard]] std::expected<void, Core::Error> readPass(FilmPass pass, std::span<float> values);
    //! Shares two film images with the current OpenGL context, which render and presentGl then need; the target is the last drawn RGBA16F texture.
    [[nodiscard]] std::expected<void, Core::Error> openGl();
    //! Copies the last rendered frame into the OpenGL target on the GPU, top row first; without a new frame the target keeps the last one.
    [[nodiscard]] std::expected<bool, Core::Error> presentGl();
    //! Renders into two images that the CPU copies, for a Blender that cannot share images, as with its Vulkan backend; readCopy then reads them.
    [[nodiscard]] std::expected<void, Core::Error> openCopy();
    //! Writes the newest finished frame as RGBA half floats, top row first, 8 bytes per pixel; false when there is no new frame to copy yet.
    [[nodiscard]] std::expected<bool, Core::Error> readCopy(std::span<std::uint32_t> pixels);
    //! True when a rendered frame waits for readCopy.
    bool isCopyPending() const {
        return std::ranges::any_of(copySerials, [](const std::uint64_t serial) { return serial != 0; });
    }

    //! A change restarts the film in the next render; the viewport completes after samples realtime frames, or samples accumulated ones once it is still.
    bool isComplete() const { return !changed && session.getRenderer().isComplete(); }
    std::uint32_t getSampleCount() const { return session.getRenderer().getSampleCount(); }
    std::string getCompileNotice() const { return session.getRenderer().getCompileNotice(); }
    //! The size of the last resize, also before the next render opens it.
    std::uint32_t getWidth() const { return session.getRenderer().getRequestedWidth(); }
    std::uint32_t getHeight() const { return session.getRenderer().getRequestedHeight(); }
    //! The warnings of the last sync.
    std::span<const std::string> getWarnings() const { return warnings; }

private:
    void setProjection(Scene::Camera& camera, const CameraView& view) const;
    [[nodiscard]] std::expected<void, Core::Error> submit(NoorRHI::CommandList&& list);

    //! The first member, so that it ends after the session.
    KeptDevice kept;
    Session::Session session;
    NoorRHI::Readback<NoorRHI::float4> film;
    //! The display-size copy of the DLSS-RR image, which read downloads.
    NoorRHI::Buffer<NoorRHI::float4> upscaled;
    //! The render writes one image while OpenGL copies the other.
    std::array<NoorRHI::Image, GlInterop::slotCount> shared;
    GlInterop gl;
    std::size_t sharedSlot = 0;
    //! True when the image of sharedSlot holds a frame that presentGl has not copied yet.
    bool sharedPending = false;
    //! True when render writes the images of shared for readCopy instead of OpenGL.
    bool copies = false;
    //! The half-float frames of the shared images, which the GPU writes while the CPU reads the other.
    std::array<NoorRHI::Buffer<NoorRHI::uint2>, GlInterop::slotCount> packed;
    std::array<NoorRHI::Readback<NoorRHI::uint2>, GlInterop::slotCount> copied;
    std::array<NoorRHI::Token, GlInterop::slotCount> copyTokens{};
    //! The order of the frames that wait for readCopy; 0 has none.
    std::array<std::uint64_t, GlInterop::slotCount> copySerials{};
    std::uint64_t copySerial = 0;
    //! True once readCopy wrote a frame of the current images.
    bool copyShown = false;
    //! The frames that render submitted without a wait, oldest first.
    std::deque<NoorRHI::Token> inFlight;
    SceneSync blender;
    std::vector<std::string> warnings;
    std::optional<CameraView> view;
    std::optional<Core::float4> window;
    bool changed = true;
    //! The frames since the last change, for DLSS-RR.
    std::uint32_t frames = 0;
};

}
