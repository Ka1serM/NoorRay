#include "NoorRay.Python/Engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <thread>
#include <utility>

#include "NoorRay/Core/CacheDirectory.h"
#include "NoorRay/Core/Log.h"
#include "NoorRay/Format/AnimationRecorder.h"
#include "NoorRay/Format/SceneWriter.h"
#include "NoorRay/Render/Upscale/DlssRr.h"

namespace NoorRay::Python {

namespace {

//! Shared by every engine as the device locks its queues, memory and descriptors; the caches and kept images hold one scene, so one engine takes them.
struct SharedDevice {
    std::mutex mutex;
    NoorRHI::Device device;
    //! The pipeline caches of closed engines and of the warm-up, which the next engines take; the first holds the most compiled kernels.
    std::vector<std::shared_ptr<Render::PipelineCache>> pipelines;
    std::shared_ptr<Gpu::KeptImages> images;
    std::thread preparing;
};

//! The CPU records the next frame while the GPU renders one; more frames would only add latency.
constexpr std::size_t framesInFlight = 2;
//! Frames up to this show in step with redraws; a longer wait would hold Blender's whole interface, so the viewport then shows finished frames only.
constexpr std::chrono::milliseconds syncLimit{100};
//! A closed engine leaves at most this many pipeline caches; each holds the kernels of one scene.
constexpr std::size_t keptPipelineCaches = 2;
//! The warm-up renders until its kernels are compiled, but no longer than this.
constexpr std::chrono::seconds warmUpLimit{120};

SharedDevice& getSharedDevice() {
    static SharedDevice shared;
    return shared;
}

std::expected<void, Core::Error> makeDevice(NoorRHI::Device& device) {
    std::expected<std::filesystem::path, Core::Error> cache = Core::getCacheDirectory();
    if (!cache)
        return std::unexpected(std::move(cache.error()));
    //! OpenDLSS-RR needs its Vulkan extensions when the device is made, so the device asks for them before the denoiser is known.
    static const Render::DlssRrExtensions extensions;
    return Core::check(device.open({.enableValidation = std::getenv("NOORRAY_VALIDATION") != nullptr,
                                    .applicationName = "NoorRay",
                                    .extensions = &extensions,
                                    .pipelineDirectory = *cache,
                                    .needs = {.adapterLimits = true, .indirectDraws = true, .optionalFeatures = true}}));
}

//! Renders a small empty scene with the default settings until its kernels are compiled, so that the first viewport starts with them.
std::expected<void, Core::Error> warmPipelines(NoorRHI::Device& device, const std::shared_ptr<Render::PipelineCache>& pipelines) {
    Session::Session session;
    if (auto opened = session.open(device, 64, 64, pipelines); !opened)
        return opened;
    session.getRenderer().setSettings(Render::RenderOptions{}.toRendererSettings());
    const auto deadline = std::chrono::steady_clock::now() + warmUpLimit;
    for (int frame = 0;; ++frame) {
        if (auto updated = session.update(); !updated)
            return updated;
        NoorRHI::CommandList list(device);
        if (auto recorded = session.record(list); !recorded)
            return recorded;
        auto token = Core::check(device.submit(std::move(list)));
        if (!token)
            return std::unexpected(std::move(token.error()));
        if (auto waited = Core::check(device.wait(*token)); !waited)
            return waited;
        if ((frame >= 2 && session.getRenderer().getCompileNotice().empty()) || std::chrono::steady_clock::now() > deadline)
            return {};
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

//! Waits for the thread that prepares the device, outside the lock that the thread takes.
void finishPreparing(SharedDevice& shared) {
    std::unique_lock lock(shared.mutex);
    std::thread preparing = std::move(shared.preparing);
    lock.unlock();
    if (preparing.joinable())
        preparing.join();
}

}

std::expected<void, Core::Error> KeptDevice::open() {
    SharedDevice& shared = getSharedDevice();
    //! An engine that opens while the add-on still prepares the device waits for it, and for its kernels, instead of making them a second time.
    finishPreparing(shared);
    std::lock_guard lock(shared.mutex);
    if (!shared.device)
        if (auto made = makeDevice(shared.device); !made) {
            shared.device = {};
            return made;
        }
    device = shared.device;
    if (!shared.pipelines.empty()) {
        pipelines = std::move(shared.pipelines.front());
        shared.pipelines.erase(shared.pipelines.begin());
    } else {
        pipelines = std::make_shared<Render::PipelineCache>();
    }
    images = shared.images ? std::move(shared.images) : std::make_shared<Gpu::KeptImages>();
    return {};
}

KeptDevice::~KeptDevice() {
    if (!device)
        return;
    SharedDevice& shared = getSharedDevice();
    std::lock_guard lock(shared.mutex);
    //! A device that lost itself, as after a GPU fault, is not given to the next engine, which makes a new one; the engines that still hold it end with it.
    if (lost) {
        shared.device = {};
        shared.pipelines.clear();
        shared.images.reset();
        return;
    }
    if (!shared.images)
        shared.images = std::move(images);
    if (pipelines && shared.pipelines.size() < keptPipelineCaches)
        shared.pipelines.push_back(std::move(pipelines));
}

void prepareDevice() {
    SharedDevice& shared = getSharedDevice();
    std::lock_guard lock(shared.mutex);
    if (shared.device || shared.preparing.joinable())
        return;
    shared.preparing = std::thread([&shared] {
        std::lock_guard prepared(shared.mutex);
        if (shared.device)
            return;
        //! The engine that opens next makes the device again and reports the error.
        if (auto made = makeDevice(shared.device); !made) {
            shared.device = {};
            Core::Log::warning("the device could not be prepared: {}", made.error().message);
            return;
        }
        auto pipelines = std::make_shared<Render::PipelineCache>();
        const auto start = std::chrono::steady_clock::now();
        if (auto warmed = warmPipelines(shared.device, pipelines); !warmed) {
            Core::Log::warning("the kernels could not be compiled ahead: {}", warmed.error().message);
            return;
        }
        shared.pipelines.insert(shared.pipelines.begin(), std::move(pipelines));
        Core::Log::info("the device and its kernels are ready, {} ms after the add-on loaded",
                        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
    });
}

void releaseDevice() {
    SharedDevice& shared = getSharedDevice();
    finishPreparing(shared);
    std::lock_guard lock(shared.mutex);
    shared.pipelines.clear();
    shared.images.reset();
    shared.device = {};
}

Engine::~Engine() {
    //! The device is shared, so the engine waits for its own frames only; its resources go to the device, which frees them after the GPU used them.
    for (const NoorRHI::Token token : inFlight)
        if (!kept.device.isFinished(token) && !kept.device.wait(token))
            kept.lost = true;
}

std::expected<void, Core::Error> Engine::open(const std::uint32_t width, const std::uint32_t height) {
    if (auto opened = kept.open(); !opened)
        return opened;
    return session.open(kept.device, width, height, kept.pipelines, kept.images);
}

namespace {

//! The sync of the frame that Blender is at, as the capsule of its frame change handler.
class FrameExport {
public:
    FrameExport(const Object& depsgraph, const bool approximate) : depsgraph(depsgraph), approximate(approximate) {}
    FrameExport(const FrameExport&) = delete;
    FrameExport& operator=(const FrameExport&) = delete;

    //! Records each frame of the range.
    [[nodiscard]] std::expected<void, Core::Error> record(FrameRange range);
    Format::RecordedAnimation take(const float framesPerSecond) { return recorder.take(framesPerSecond); }
    std::vector<std::string> takeWarnings() { return std::move(warnings); }

private:
    static PyObject* onFrame(PyObject* capsule, PyObject* arguments);
    void sync();
    [[nodiscard]] std::expected<void, Core::Error> recordFrame(const Object& blenderScene, int target, bool first);
    [[nodiscard]] std::expected<void, Core::Error> setFrame(const Object& blenderScene);

    const Object& depsgraph;
    bool approximate;
    Reader reader;
    Scene::Scene scene;
    SceneSync blender;
    Format::AnimationRecorder recorder;
    std::vector<std::string> warnings;
    int frame = 0;
    bool synced = false;
    std::optional<Core::Error> error;
};

//! Blender clears the updates of a depsgraph after its frame change handlers, and it calls them once for the depsgraph of each view layer.
PyObject* FrameExport::onFrame(PyObject* capsule, PyObject* arguments) {
    auto& self = *static_cast<FrameExport*>(PyCapsule_GetPointer(capsule, nullptr));
    PyObject* scene = nullptr;
    PyObject* changed = nullptr;
    if (!PyArg_UnpackTuple(arguments, "frame_change_post", 2, 2, &scene, &changed))
        return nullptr;
    if (changed != Py_None && self.reader.pointer(Object::borrow(changed)) == self.reader.pointer(self.depsgraph))
        self.sync();
    Py_RETURN_NONE;
}

void FrameExport::sync() {
    if (error || synced)
        return;
    std::expected<void, Core::Error> read = blender.sync(scene, depsgraph, approximate);
    if (!read) {
        error = Core::Error{read.error().code, std::format("frame {}: {}", frame, read.error().message)};
        return;
    }
    for (std::string& warning : blender.takeWarnings())
        if (!std::ranges::contains(warnings, warning))
            warnings.push_back(std::move(warning));
    synced = true;
}

//! Blender switches to the camera of a timeline marker after the frame change handlers, and a first sync learns instance attributes while it reads instances.
std::expected<void, Core::Error> FrameExport::recordFrame(const Object& blenderScene, const int target, const bool first) {
    const auto camera = [&] {
        const Object current = reader.find(blenderScene, "camera");
        return current ? reader.pointer(current) : 0;
    };
    frame = target;
    const std::uintptr_t before = camera();
    std::expected<void, Core::Error> result = setFrame(blenderScene);
    if (result && (first || camera() != before))
        result = setFrame(blenderScene);
    if (!result)
        return result;
    recorder.record(scene, frame);
    scene.takeChange();
    return {};
}

std::expected<void, Core::Error> FrameExport::setFrame(const Object& blenderScene) {
    synced = false;
    reader.call(blenderScene, "frame_set", std::array{Object(PyLong_FromLong(frame))});
    if (std::expected<void, Core::Error> read = reader.takeError(); !read)
        return read;
    if (error)
        return std::unexpected(*error);
    if (!synced)
        return Core::fail(Core::ErrorCode::InvalidState, std::format("frame {} did not evaluate the depsgraph of the export", frame));
    return {};
}

std::expected<void, Core::Error> FrameExport::record(const FrameRange range) {
    static PyMethodDef method{"noorray_export_frame", onFrame, METH_VARARGS, nullptr};
    const Object capsule(PyCapsule_New(this, nullptr, nullptr));
    const Object handler(PyCFunction_New(&method, capsule.get()));
    const Object blenderScene = reader.get(depsgraph, "scene");
    const Object handlers = reader.get(reader.get(reader.get(reader.module("bpy"), "app"), "handlers"), "frame_change_post");
    const Object current(PyLong_FromLong(reader.integer(blenderScene, "frame_current")));
    const Object subframe(PyFloat_FromDouble(reader.number(blenderScene, "frame_subframe")));
    reader.call(handlers, "append", std::array{handler});
    std::expected<void, Core::Error> result = reader.takeError();
    if (!result)
        return result;
    for (int next = range.first; next <= range.last && result; ++next)
        result = recordFrame(blenderScene, next, next == range.first);
    reader.call(handlers, "remove", std::array{handler});
    reader.call(reader.get(blenderScene, "frame_set"), current, "subframe", subframe);
    std::expected<void, Core::Error> restored = reader.takeError();
    return result ? restored : result;
}

std::expected<std::vector<std::string>, Core::Error> exportAnimation(const Object& depsgraph, const std::filesystem::path& path, const bool approximate,
                                                                     const FrameRange frames, const std::optional<EngineSettings>& options) {
    Reader reader;
    const Object render = reader.get(reader.get(depsgraph, "scene"), "render");
    const float framesPerSecond = reader.number(render, "fps") / reader.number(render, "fps_base");
    if (std::expected<void, Core::Error> read = reader.takeError(); !read)
        return std::unexpected(std::move(read.error()));
    FrameExport frameExport(depsgraph, approximate);
    if (std::expected<void, Core::Error> recorded = frameExport.record(frames); !recorded)
        return std::unexpected(std::move(recorded.error()));
    const Format::RecordedAnimation recorded = frameExport.take(framesPerSecond);
    if (std::expected<void, Core::Error> written = Format::SceneWriter::write(recorded.scene, recorded.animation, path, options); !written)
        return std::unexpected(std::move(written.error()));
    return frameExport.takeWarnings();
}

}

std::expected<std::vector<std::string>, Core::Error> exportScene(const Object& depsgraph, const std::filesystem::path& path, const bool approximate,
                                                                 const std::optional<FrameRange> frames, const std::optional<EngineSettings>& options) {
    if (frames)
        return exportAnimation(depsgraph, path, approximate, *frames, options);
    Scene::Scene scene;
    SceneSync blender;
    if (std::expected<void, Core::Error> synced = blender.sync(scene, depsgraph, approximate); !synced)
        return std::unexpected(std::move(synced.error()));
    if (std::expected<void, Core::Error> written = Format::SceneWriter::write(scene, path, options); !written)
        return std::unexpected(std::move(written.error()));
    return blender.takeWarnings();
}

std::expected<void, Core::Error> Engine::sync(const Object& depsgraph, const bool approximate) {
    changed = true;
    std::expected<void, Core::Error> synced = blender.sync(session.getScene(), depsgraph, approximate);
    warnings = blender.takeWarnings();
    if (!synced)
        return synced;
    if (window)
        return crop(*window);
    if (!view)
        return {};
    //! A sync that cleared the scene adds the Blender camera again; an unchanged view changes nothing.
    return setCamera(*view);
}

std::expected<void, Core::Error> Engine::syncMotion(const Object& depsgraph, const std::uint32_t key, const std::uint32_t keys) {
    std::expected<void, Core::Error> read = blender.syncMotion(session.getScene(), depsgraph, key, keys);
    if (!read || key + 1 != keys)
        return read;
    applyCameraMotion();
    session.getRenderer().restartAccumulation();
    changed = true;
    return {};
}

void Engine::setShutter(std::vector<float> quantiles) {
    //! The sync of each frame sets the shutter again, which restarts the film only when it changed.
    if (shutterQuantiles == quantiles)
        return;
    shutterQuantiles = quantiles;
    if (quantiles.empty())
        blender.clearMotion(session.getScene());
    session.setShutter(std::move(quantiles));
    session.getRenderer().restartAccumulation();
    changed = true;
}

void Engine::applyCameraMotion() {
    Scene::Scene& scene = session.getScene();
    if (scene.findActiveCamera())
        scene.setCameraMotion(scene.getActiveCamera(), !view || view->throughCamera ? blender.getCameraMotion() : std::vector<Core::Transform>{});
}

std::expected<void, Core::Error> Engine::resize(const std::uint32_t width, const std::uint32_t height) {
    if (width == getWidth() && height == getHeight())
        return {};
    changed = true;
    return session.resize(width, height);
}

void Engine::configure(const EngineSettings& settings) {
    Render::RendererSettings renderer = settings.toRendererSettings();
    renderer.display = session.getRenderer().getSettings().display;
    session.getRenderer().setSettings(renderer);
    changed = true;
}

std::expected<void, Core::Error> Engine::setCamera(const CameraView& view) {
    Scene::Scene& scene = session.getScene();
    if (!scene.findActiveCamera())
        return Core::fail(Core::ErrorCode::InvalidState, "the scene has no camera");
    Scene::Camera camera = blender.getCamera();
    camera.transform = view.transform;
    camera.previousTransform = view.transform;
    camera.pixelAspect = 1.0f;
    if (!view.throughCamera)
        camera.fStop = 0.0f;
    if (view.window)
        camera.window = *view.window;
    else
        setProjection(camera, view);
    scene.setCamera(scene.getActiveCamera(), camera);
    blender.keepCamera();
    this->view = view;
    applyCameraMotion();
    changed = true;
    return {};
}

void Engine::setProjection(Scene::Camera& camera, const CameraView& view) const {
    //! The zoom of the view widens the sensor but keeps the lens, and with it the aperture.
    const float focal = camera.getFocalLength();
    camera.type = view.orthographic ? Scene::CameraType::Orthographic : Scene::CameraType::Perspective;
    camera.sensor.height = 2.0f * focal * std::tan(0.5f * view.verticalFov);
    camera.verticalFov = view.verticalFov;
    camera.orthographicHeight = view.orthographicHeight;
    const float filmAspect = float(getWidth()) / float(std::max(getHeight(), 1u));
    const float aspect = view.aspect > 0.0f ? view.aspect : filmAspect;
    camera.sensor.width = camera.sensor.height * aspect;
    //! The GPU camera takes its width from the film, so a film that keeps its old size during a resize gets non-square pixels instead.
    camera.pixelAspect = aspect / filmAspect;
    camera.sensor.offset = {0.5f * view.shift.x * camera.sensor.width, 0.5f * view.shift.y * camera.sensor.height};
    camera.near = view.near;
    camera.far = view.far;
}

std::expected<void, Core::Error> Engine::setEye(const Core::Transform& transform, const float offsetX) {
    Scene::Scene& scene = session.getScene();
    const Scene::Camera* active = scene.findActiveCamera();
    if (!active)
        return Core::fail(Core::ErrorCode::InvalidState, "the scene has no camera");
    Scene::Camera camera = *active;
    //! The eye keeps its place beside the camera at each motion key.
    const Core::Transform eye = blender.getCamera().transform.inverse() * transform;
    std::vector<Core::Transform> motion;
    for (const Core::Transform& key : blender.getCameraMotion())
        motion.push_back(key * eye);
    camera.transform = transform;
    camera.previousTransform = transform;
    camera.sensor.offset.x = offsetX;
    scene.setCamera(scene.getActiveCamera(), camera);
    scene.setCameraMotion(scene.getActiveCamera(), std::move(motion));
    changed = true;
    return {};
}

std::expected<void, Core::Error> Engine::crop(const Core::float4 window) {
    Scene::Scene& scene = session.getScene();
    const Scene::Camera* active = scene.findActiveCamera();
    if (!active)
        return Core::fail(Core::ErrorCode::InvalidState, "the scene has no camera");
    Scene::Camera camera = *active;
    camera.window = window;
    scene.setCamera(scene.getActiveCamera(), camera);
    this->window = window;
    changed = true;
    return {};
}

std::expected<bool, Core::Error> Engine::render() {
    Render::Renderer& renderer = session.getRenderer();
    const std::size_t slot = (sharedSlot + 1) % GlInterop::slotCount;
    const bool shares = (gl.isOpen() || copies) && shared[slot].getWidth() == getWidth() && shared[slot].getHeight() == getHeight();
    retireFinished();
    //! Blender's main thread draws every window, so past syncLimit the frame is skipped and the next redraw tries again.
    if (shares) {
        //! A frame that presentGl or readCopy has not taken yet stays: overwritten, a viewport that renders faster than it presents shows nothing.
        if (copySerials[slot] != 0)
            return false;
        if (!copies) {
            std::expected<bool, Core::Error> done = gl.waitForCopy(slot, slow ? std::chrono::nanoseconds::zero() : std::chrono::nanoseconds(syncLimit));
            if (!done)
                return std::unexpected(std::move(done.error()));
            if (!*done)
                return false;
        }
        retireFinished();
        if (inFlight.size() >= framesInFlight)
            return false;
    }
    renderer.setSharedOutput(shares ? &shared[slot] : nullptr);
    if (auto updated = session.update(); !updated)
        return std::unexpected(std::move(updated.error()));
    NoorRHI::CommandList list(kept.device);
    if (changed)
        frames = 0;
    if (auto recorded = session.record(list); !recorded)
        return std::unexpected(std::move(recorded.error()));
    if (changed && !session.isHolding())
        session.getScene().releaseTextureData();
    changed = session.isHolding();
    ++frames;
    const bool wrote = shares && renderer.wroteSharedOutput();
    if (wrote && copies) {
        if (auto packed = renderer.recordPackedCopy(list, shared[slot], this->packed[slot]); !packed)
            return std::unexpected(std::move(packed.error()));
        list.download(this->packed[slot], copied[slot]);
    }
    //! The CPU records the next frame while the GPU renders this one.
    auto token = Core::check(kept.device.submit(std::move(list)));
    if (!token)
        return std::unexpected(std::move(token.error()));
    inFlight.push_back(*token);
    submitted.push_back(std::chrono::steady_clock::now());
    if (wrote) {
        sharedSlot = slot;
        copyTokens[slot] = *token;
        copySerials[slot] = ++copySerial;
    }
    //! A final render, or a viewport without shared images, waits when more than framesInFlight frames are in flight.
    for (; inFlight.size() > framesInFlight; inFlight.pop_front(), submitted.pop_front())
        if (auto waited = Core::check(kept.device.wait(inFlight.front())); !waited)
            return std::unexpected(std::move(waited.error()));
    return true;
}

void Engine::retireFinished() {
    for (; !inFlight.empty() && kept.device.isFinished(inFlight.front()); inFlight.pop_front(), submitted.pop_front())
        slow = std::chrono::steady_clock::now() - submitted.front() > syncLimit;
}

void Engine::setAnimationFrame(const std::optional<AnimationFrame>& frame) {
    Render::Renderer& renderer = session.getRenderer();
    const bool continues = frame && continuesAnimation(*frame);
    held = continues && filmSettings == renderer.getSettings() && session.getScene().getChange().isEmpty() && session.getGpuScene().isSettled()
           && !session.isHolding() && renderer.isComplete();
    renderer.setFilmContinues(continues);
    filmSettings = frame ? std::optional(renderer.getSettings()) : std::nullopt;
    lastAnimationFrame = frame;
}

std::expected<bool, Core::Error> Engine::renderFilm(const std::function<bool()>& poll, const std::chrono::nanoseconds interval) {
    if (held)
        return true;
    auto polled = std::chrono::steady_clock::now();
    do {
        if (auto rendered = render(); !rendered)
            return std::unexpected(std::move(rendered.error()));
        if (const auto now = std::chrono::steady_clock::now(); now - polled >= interval) {
            polled = now;
            if (!poll())
                return false;
        }
    } while (!isComplete());
    return true;
}

std::expected<void, Core::Error> Engine::denoise() {
    if (held)
        return {};
    NoorRHI::CommandList list(kept.device);
    if (auto recorded = session.getRenderer().recordFilmDenoise(list); !recorded)
        return recorded;
    return submit(std::move(list));
}

std::expected<void, Core::Error> Engine::read(const std::span<float> pixels) {
    Render::Renderer& renderer = session.getRenderer();
    const std::size_t size = std::size_t{renderer.getWidth()} * renderer.getHeight();
    if (pixels.size() != size * 4)
        return Core::fail(Core::ErrorCode::InvalidArgument, "the pixel buffer does not have four floats for each pixel of the image");
    NoorRHI::CommandList list(kept.device);
    //! DLSS-RR resolves to the display size into its own image; the output of the targets then has the render size.
    const NoorRHI::Buffer<NoorRHI::float4>* source = &renderer.getTargets().getOutput();
    if (const NoorRHI::Buffer<NoorRHI::float4>* mean = renderer.getStillMean())
        source = mean;
    else if (renderer.getFrameSettings().upscales()) {
        if (!upscaled || upscaled.getSize() != size)
            if (auto opened = Core::check(upscaled.open(kept.device, size)); !opened)
                return opened;
        if (auto copied = renderer.recordUpscaledCopy(list, upscaled); !copied)
            return copied;
        source = &upscaled;
    }
    if (!film || film.getSize() != size)
        if (auto opened = Core::check(film.open(kept.device, size)); !opened)
            return opened;
    list.download(*source, film);
    if (auto submitted = submit(std::move(list)); !submitted)
        return submitted;
    auto values = Core::check(film.read());
    if (!values)
        return std::unexpected(values.error());
    static_assert(sizeof(NoorRHI::float4) == 4 * sizeof(float));
    std::memcpy(pixels.data(), values->data(), pixels.size_bytes());
    return {};
}

std::expected<void, Core::Error> Engine::readPass(const FilmPass pass, const std::span<float> values) {
    const Render::Targets& targets = session.getRenderer().getTargets();
    const std::size_t width = targets.getWidth();
    const std::size_t count = targets.getPixelCount();
    const std::size_t channels = pass == FilmPass::Depth ? 1 : pass == FilmPass::NoisyImage ? 4 : 3;
    if (values.size() != count * channels)
        return Core::fail(Core::ErrorCode::InvalidArgument, "the pass buffer does not have the size of the film");
    //! The denoise of a film writes to its own image, so the output of the targets keeps the film mean.
    const NoorRHI::Buffer<NoorRHI::float4>& source = pass == FilmPass::DiffuseColor ? targets.getAlbedo()
                                                     : pass == FilmPass::NoisyImage ? targets.getOutput()
                                                                                    : targets.getNormalDepth();
    if (!film || film.getSize() != count)
        if (auto opened = Core::check(film.open(kept.device, count)); !opened)
            return opened;
    NoorRHI::CommandList list(kept.device);
    list.download(source, film);
    if (auto submitted = submit(std::move(list)); !submitted)
        return submitted;
    auto read = Core::check(film.read());
    if (!read)
        return std::unexpected(read.error());
    const Shaders::CameraRecord& camera = session.getRenderer().getCameraRecord();
    const bool perspective = camera.meta.x == Shaders::cameraTypePerspective;
    for (std::size_t index = 0; index < count; ++index) {
        const NoorRHI::float4 value = (*read)[index];
        const bool hit = value.w > 0.0f;
        if (pass == FilmPass::Depth) {
            const float x = (float(index % width) + 0.5f) / float(width) - 0.5f;
            const float y = 0.5f - (float(index / width) + 0.5f) / float(targets.getHeight());
            const float focal = camera.projection.x;
            const float cosine = focal / std::hypot(x * camera.sensor.x + camera.sensor.z, y * camera.sensor.y + camera.sensor.w, focal);
            //! The rays start at the near plane, and Blender's depth of a pixel without a surface is 1e10.
            values[index] = hit ? value.w * (perspective ? cosine : 1.0f) + camera.clip.x : 1e10f;
        } else if (pass == FilmPass::Normal) {
            values[index * 3] = hit ? value.x : 0.0f;
            values[index * 3 + 1] = hit ? -value.z : 0.0f;
            values[index * 3 + 2] = hit ? value.y : 0.0f;
        } else if (pass == FilmPass::NoisyImage) {
            std::memcpy(&values[index * 4], &value, sizeof(value));
        } else {
            values[index * 3] = value.x;
            values[index * 3 + 1] = value.y;
            values[index * 3 + 2] = value.z;
        }
    }
    return {};
}

std::expected<void, Core::Error> Engine::openGl() {
    const NoorRHI::ImageDesc desc{
        .width = getWidth(),
        .height = getHeight(),
        .format = NoorRHI::ImageFormat::Rgba16Float,
        .usage = NoorRHI::ImageUsage::Storage | NoorRHI::ImageUsage::ExternalMemory,
        .name = "NoorRay OpenGL film",
    };
    for (NoorRHI::Image& image : shared)
        if (auto opened = Core::check(image.open(kept.device, desc)); !opened)
            return opened;
    copySerials = {};
    copies = false;
    //! The new images hold no frame, so the next render traces one even when the film was complete.
    session.getRenderer().restartAccumulation();
    changed = true;
    return gl.open(kept.device, shared);
}

std::expected<void, Core::Error> Engine::openCopy() {
    const NoorRHI::ImageDesc desc{
        .width = getWidth(),
        .height = getHeight(),
        .format = NoorRHI::ImageFormat::Rgba16Float,
        .usage = NoorRHI::ImageUsage::Storage,
        .name = "NoorRay copied film",
    };
    const std::size_t pixels = std::size_t{desc.width} * desc.height;
    for (std::size_t slot = 0; slot < GlInterop::slotCount; ++slot) {
        if (auto opened = Core::check(shared[slot].open(kept.device, desc)); !opened)
            return opened;
        if (auto opened = Core::check(packed[slot].open(kept.device, pixels)); !opened)
            return opened;
        if (auto opened = Core::check(copied[slot].open(kept.device, pixels)); !opened)
            return opened;
    }
    copySerials = {};
    copyShown = false;
    copies = true;
    //! The new images hold no frame, so the next render traces one even when the film was complete.
    session.getRenderer().restartAccumulation();
    changed = true;
    return {};
}

std::expected<bool, Core::Error> Engine::readCopy(const std::span<std::uint32_t> pixels) {
    if (!copies)
        return Core::fail(Core::ErrorCode::InvalidState, "the copied film is not open");
    if (pixels.size() != copied[0].getSize() * 2)
        return Core::fail(Core::ErrorCode::InvalidArgument, "the pixel buffer does not have two 32-bit words for each pixel of the copied film");
    //! The newest finished frame wins; only when none is finished and nothing shows yet does the CPU wait, for the newest.
    std::optional<std::size_t> newest;
    std::optional<std::size_t> finished;
    for (std::size_t slot = 0; slot < GlInterop::slotCount; ++slot) {
        if (copySerials[slot] == 0)
            continue;
        if (!newest || copySerials[slot] > copySerials[*newest])
            newest = slot;
        if (kept.device.isFinished(copyTokens[slot]) && (!finished || copySerials[slot] > copySerials[*finished]))
            finished = slot;
    }
    if (!finished && newest && !copyShown) {
        if (auto waited = Core::check(kept.device.wait(copyTokens[*newest])); !waited)
            return std::unexpected(std::move(waited.error()));
        finished = newest;
    }
    if (!finished)
        return false;
    auto values = Core::check(copied[*finished].read());
    if (!values)
        return std::unexpected(std::move(values.error()));
    std::memcpy(pixels.data(), values->data(), pixels.size_bytes());
    const std::uint64_t serial = copySerials[*finished];
    for (std::uint64_t& waiting : copySerials)
        if (waiting <= serial)
            waiting = 0;
    copyShown = true;
    return true;
}

bool Engine::isReady() {
    retireFinished();
    for (std::size_t slot = 0; slot < GlInterop::slotCount; ++slot)
        if (copySerials[slot] != 0 && kept.device.isFinished(copyTokens[slot]))
            return true;
    if (isComplete())
        return false;
    const std::size_t slot = (sharedSlot + 1) % GlInterop::slotCount;
    return inFlight.size() < framesInFlight && copySerials[slot] == 0;
}

std::expected<bool, Core::Error> Engine::presentGl() {
    if (!gl.isOpen())
        return Core::fail(Core::ErrorCode::InvalidState, "the OpenGL film is not open");
    //! Past the limit only a finished frame, so OpenGL waits for nothing and the target keeps the last frame while the GPU renders the next.
    std::optional<std::size_t> finished;
    for (std::size_t slot = 0; slot < GlInterop::slotCount; ++slot)
        if (copySerials[slot] != 0 && (!slow || kept.device.isFinished(copyTokens[slot])) && (!finished || copySerials[slot] > copySerials[*finished]))
            finished = slot;
    if (!finished)
        return false;
    if (auto presented = gl.present(*finished); !presented)
        return std::unexpected(std::move(presented.error()));
    const std::uint64_t serial = copySerials[*finished];
    for (std::uint64_t& waiting : copySerials)
        if (waiting <= serial)
            waiting = 0;
    return true;
}

std::expected<void, Core::Error> Engine::submit(NoorRHI::CommandList&& list) {
    auto token = Core::check(kept.device.submit(std::move(list)));
    if (!token)
        return std::unexpected(token.error());
    return Core::check(kept.device.wait(*token));
}

}
