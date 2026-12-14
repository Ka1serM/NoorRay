#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <Python.h>

#include "NoorRay.Python/Engine.h"
#include "NoorRay/Render/Denoise/DenoiserPlugin.h"
#include "NoorRay/Render/MotionBlur.h"
#include "NoorRay/Render/Upscale/DlssRr.h"

namespace {

using NoorRay::Python::CameraView;
using NoorRay::Python::Engine;
using NoorRay::Python::EngineSettings;
using NoorRay::Python::FilmPass;
namespace Core = NoorRay::Core;

//! Off, or the OpenDLSS-RR plugin.
std::optional<NoorRay::Render::Denoiser> parseDenoiser(const std::string_view name) {
    using NoorRay::Render::Denoiser;
    if (name == "off")
        return Denoiser::Off;
    if (name == "open_dlss_rr")
        return Denoiser::OpenDlssRr;
    return std::nullopt;
}

std::optional<NoorRay::Render::Reuse> parseReuse(const std::string_view name) {
    using NoorRay::Render::Reuse;
    if (name == "off")
        return Reuse::Off;
    if (name == "di")
        return Reuse::Di;
    if (name == "pt")
        return Reuse::Pt;
    return std::nullopt;
}

std::optional<NoorRay::Render::GaussianShading> parseGaussianShading(const std::string_view name) {
    using NoorRay::Render::GaussianShading;
    if (name == "off")
        return GaussianShading::Off;
    if (name == "emissive")
        return GaussianShading::Emissive;
    if (name == "scattering")
        return GaussianShading::Scattering;
    return std::nullopt;
}

std::optional<NoorRay::Render::ShutterPosition> parseShutterPosition(const std::string_view name) {
    using NoorRay::Render::ShutterPosition;
    if (name == "start")
        return ShutterPosition::Start;
    if (name == "center")
        return ShutterPosition::Center;
    if (name == "end")
        return ShutterPosition::End;
    return std::nullopt;
}

//! The floats of a Python sequence; nullopt with the Python error set.
std::optional<std::vector<float>> floatsOf(PyObject* sequence) {
    const Py_ssize_t count = PySequence_Size(sequence);
    if (count < 0)
        return std::nullopt;
    std::vector<float> values;
    values.reserve(static_cast<std::size_t>(count));
    for (Py_ssize_t index = 0; index < count; ++index) {
        const NoorRay::Python::Object item(PySequence_GetItem(sequence, index));
        const double value = item ? PyFloat_AsDouble(item.get()) : -1.0;
        if (value == -1.0 && PyErr_Occurred())
            return std::nullopt;
        values.push_back(static_cast<float>(value));
    }
    return values;
}

PyObject* floatList(const std::span<const float> values) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (!list)
        return nullptr;
    for (std::size_t index = 0; index < values.size(); ++index) {
        //! PyList_SetItem steals the value, and a null value fails it.
        if (PyList_SetItem(list, static_cast<Py_ssize_t>(index), PyFloat_FromDouble(values[index])) != 0) {
            Py_DECREF(list);
            return nullptr;
        }
    }
    return list;
}

//! The motion blur of the keywords shutter, shutter_position, motion_steps and shutter_curve, the weights of the shutter curve at evenly spaced times.
std::optional<NoorRay::Render::MotionBlur> parseMotionBlur(const bool enabled, const float shutter, const char* position, const unsigned int steps,
                                                           PyObject* curve) {
    const std::optional<NoorRay::Render::ShutterPosition> parsed = parseShutterPosition(position);
    if (!parsed) {
        PyErr_Format(PyExc_ValueError, "the shutter_position must be start, center or end, not %s", position);
        return std::nullopt;
    }
    NoorRay::Render::MotionBlur blur{.enabled = enabled, .shutter = shutter, .position = *parsed, .steps = steps};
    if (curve == Py_None)
        return blur;
    const std::optional<std::vector<float>> weights = floatsOf(curve);
    if (!weights)
        return std::nullopt;
    blur.curve = NoorRay::Render::shutterQuantiles(*weights);
    //! A curve without area closes the shutter, as in Cycles.
    if (blur.curve.empty())
        blur.enabled = false;
    return blur;
}

bool isBuilt(const NoorRay::Render::Denoiser denoiser) {
    return denoiser != NoorRay::Render::Denoiser::OpenDlssRr || NoorRay::Render::DlssRr::isBuilt();
}

struct EngineObject {
    PyObject_HEAD std::unique_ptr<Engine> engine;
};

Engine& engineOf(PyObject* self) {
    return *reinterpret_cast<EngineObject*>(self)->engine;
}

PyObject* raise(const NoorRay::Core::Error& error) {
    PyErr_SetString(PyExc_RuntimeError, error.message.c_str());
    return nullptr;
}

PyObject* result(const std::expected<void, NoorRay::Core::Error>& outcome) {
    if (!outcome)
        return raise(outcome.error());
    Py_RETURN_NONE;
}

template <class Function>
auto withoutGil(Function&& function) {
    PyThreadState* state = PyEval_SaveThread();
    auto value = function();
    PyEval_RestoreThread(state);
    return value;
}

class BufferView {
public:
    ~BufferView() {
        if (opened)
            PyBuffer_Release(&view);
    }

    bool open(PyObject* object, const int flags) {
        opened = PyObject_GetBuffer(object, &view, flags) == 0;
        return opened;
    }

    Py_buffer view{};

private:
    bool opened = false;
};

PyObject* newEngine(PyTypeObject* type, PyObject*, PyObject*) {
    auto* allocate = reinterpret_cast<allocfunc>(PyType_GetSlot(type, Py_tp_alloc));
    PyObject* self = allocate(type, 0);
    if (!self)
        return nullptr;
    new (&reinterpret_cast<EngineObject*>(self)->engine) std::unique_ptr<Engine>(std::make_unique<Engine>());
    return self;
}

void deleteEngine(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    std::destroy_at(&reinterpret_cast<EngineObject*>(self)->engine);
    auto* release = reinterpret_cast<freefunc>(PyType_GetSlot(type, Py_tp_free));
    release(self);
    Py_DECREF(type);
}

int initEngine(PyObject* self, PyObject* arguments, PyObject* keywords) {
    static const char* names[] = {"width", "height", nullptr};
    unsigned int width = 0;
    unsigned int height = 0;
    if (!PyArg_ParseTupleAndKeywords(arguments, keywords, "II", const_cast<char**>(names), &width, &height))
        return -1;
    const std::expected<void, NoorRay::Core::Error> opened = withoutGil([&] { return engineOf(self).open(width, height); });
    if (opened)
        return 0;
    raise(opened.error());
    return -1;
}

PyObject* sync(PyObject* self, PyObject* arguments, PyObject* keywords) {
    static const char* names[] = {"depsgraph", "approximate", nullptr};
    PyObject* depsgraph = nullptr;
    int approximate = 0;
    if (!PyArg_ParseTupleAndKeywords(arguments, keywords, "O|$p", const_cast<char**>(names), &depsgraph, &approximate))
        return nullptr;
    return result(engineOf(self).sync(NoorRay::Python::Object::borrow(depsgraph), approximate != 0));
}

PyObject* syncMotion(PyObject* self, PyObject* arguments) {
    PyObject* depsgraph = nullptr;
    unsigned int key = 0;
    unsigned int keys = 0;
    if (!PyArg_ParseTuple(arguments, "OII", &depsgraph, &key, &keys))
        return nullptr;
    return result(engineOf(self).syncMotion(NoorRay::Python::Object::borrow(depsgraph), key, keys));
}

PyObject* setLighting(PyObject* self, PyObject* arguments, PyObject* keywords) {
    static const char* names[] = {"scene_world", "scene_lights", "studio_light", "rotation", "intensity", "background_alpha", nullptr};
    int sceneWorld = 1;
    int sceneLights = 1;
    const char* studioLight = "";
    float rotation = 0.0f;
    float intensity = 1.0f;
    float backgroundAlpha = 1.0f;
    if (!PyArg_ParseTupleAndKeywords(arguments, keywords, "|$ppsfff", const_cast<char**>(names), &sceneWorld, &sceneLights, &studioLight, &rotation, &intensity,
                                     &backgroundAlpha))
        return nullptr;
    engineOf(self).setLighting({.sceneWorld = sceneWorld != 0,
                                .sceneLights = sceneLights != 0,
                                .studioLight = studioLight,
                                .rotation = rotation,
                                .intensity = intensity,
                                .backgroundAlpha = backgroundAlpha});
    Py_RETURN_NONE;
}

PyObject* setShutter(PyObject* self, PyObject* argument) {
    std::optional<std::vector<float>> quantiles = floatsOf(argument);
    if (!quantiles)
        return nullptr;
    engineOf(self).setShutter(std::move(*quantiles));
    Py_RETURN_NONE;
}

PyObject* resize(PyObject* self, PyObject* arguments) {
    unsigned int width = 0;
    unsigned int height = 0;
    if (!PyArg_ParseTuple(arguments, "II", &width, &height))
        return nullptr;
    return result(engineOf(self).resize(width, height));
}

//! The keywords of Engine.configure and of the options of export_scene; nullopt with the Python error set.
std::optional<EngineSettings> parseSettings(PyObject* arguments, PyObject* keywords) {
    static const char* names[] = {"samples",
                                  "denoiser",
                                  "temporal",
                                  "max_bounces",
                                  "volume_bounces",
                                  "transparent_bounces",
                                  "diffuse_bounces",
                                  "glossy_bounces",
                                  "transmission_bounces",
                                  "filter_glossy",
                                  "clamp_direct",
                                  "clamp_indirect",
                                  "filter_width",
                                  "final",
                                  "light_tree",
                                  "seed",
                                  "reuse",
                                  "radiance_cache",
                                  "render_scale",
                                  "exposure",
                                  "gaussian_shading",
                                  "adaptive_threshold",
                                  "adaptive_min_samples",
                                  "motion_blur",
                                  "shutter",
                                  "shutter_position",
                                  "motion_steps",
                                  "shutter_curve",
                                  nullptr};
    EngineSettings settings;
    const char* denoiser = NoorRay::Render::DlssRr::isBuilt() ? "open_dlss_rr" : "off";
    int temporal = settings.temporal;
    int finalRender = settings.finalRender;
    int lightTree = settings.lightTree;
    const char* reuse = "off";
    const char* gaussianShading = "emissive";
    int radianceCache = settings.radianceCache;
    int motionBlur = settings.motionBlur.enabled;
    const char* shutterPosition = "center";
    PyObject* shutterCurve = Py_None;
    if (!PyArg_ParseTupleAndKeywords(arguments, keywords, "|$IspIIIIIIffffppIspffsfIpfsIO", const_cast<char**>(names), &settings.samples, &denoiser, &temporal,
                                     &settings.maxBounces, &settings.volumeBounces, &settings.transparentBounces, &settings.diffuseBounces,
                                     &settings.glossyBounces, &settings.transmissionBounces, &settings.filterGlossy, &settings.clampDirect,
                                     &settings.clampIndirect, &settings.filterWidth, &finalRender, &lightTree, &settings.seed, &reuse, &radianceCache,
                                     &settings.renderScale, &settings.exposure, &gaussianShading, &settings.adaptiveThreshold, &settings.adaptiveMinSamples,
                                     &motionBlur, &settings.motionBlur.shutter, &shutterPosition, &settings.motionBlur.steps, &shutterCurve))
        return std::nullopt;
    const std::optional<NoorRay::Render::MotionBlur> blur =
        parseMotionBlur(motionBlur != 0, settings.motionBlur.shutter, shutterPosition, settings.motionBlur.steps, shutterCurve);
    if (!blur)
        return std::nullopt;
    settings.motionBlur = *blur;
    const std::optional<NoorRay::Render::Denoiser> parsed = parseDenoiser(denoiser);
    if (!parsed) {
        PyErr_Format(PyExc_ValueError, "the denoiser must be off or open_dlss_rr, not %s", denoiser);
        return std::nullopt;
    }
    settings.denoiser = *parsed;
    settings.lightTree = lightTree != 0;
    const std::optional<NoorRay::Render::Reuse> parsedReuse = parseReuse(reuse);
    if (!parsedReuse) {
        PyErr_Format(PyExc_ValueError, "the reuse must be off, di or pt, not %s", reuse);
        return std::nullopt;
    }
    settings.reuse = *parsedReuse;
    const std::optional<NoorRay::Render::GaussianShading> parsedGaussianShading = parseGaussianShading(gaussianShading);
    if (!parsedGaussianShading) {
        PyErr_Format(PyExc_ValueError, "the gaussian_shading must be off, emissive or scattering, not %s", gaussianShading);
        return std::nullopt;
    }
    settings.gaussianShading = *parsedGaussianShading;
    settings.radianceCache = radianceCache != 0;
    settings.temporal = temporal != 0;
    settings.finalRender = finalRender != 0;
    return settings;
}

PyObject* configure(PyObject* self, PyObject* arguments, PyObject* keywords) {
    const std::optional<EngineSettings> settings = parseSettings(arguments, keywords);
    if (!settings)
        return nullptr;
    if (!isBuilt(settings->denoiser)) {
        PyErr_SetString(PyExc_RuntimeError, "this build of NoorRay does not have the chosen denoiser");
        return nullptr;
    }
    engineOf(self).configure(*settings);
    Py_RETURN_NONE;
}

constexpr const char* transformFormat = "(ffffffffffff)";

bool parseTransform(PyObject* rows, NoorRay::Core::Transform& transform) {
    float (&r)[3][4] = transform.rows;
    PyObject* arguments = PyTuple_Pack(1, rows);
    if (!arguments)
        return false;
    const bool parsed = PyArg_ParseTuple(arguments, transformFormat, &r[0][0], &r[0][1], &r[0][2], &r[0][3], &r[1][0], &r[1][1], &r[1][2], &r[1][3], &r[2][0],
                                         &r[2][1], &r[2][2], &r[2][3]);
    Py_DECREF(arguments);
    return parsed;
}

PyObject* setEye(PyObject* self, PyObject* arguments) {
    PyObject* rows = nullptr;
    float offsetX = 0.0f;
    if (!PyArg_ParseTuple(arguments, "Of", &rows, &offsetX))
        return nullptr;
    Core::Transform transform;
    if (!parseTransform(rows, transform))
        return nullptr;
    return result(engineOf(self).setEye(transform, offsetX));
}

PyObject* setCamera(PyObject* self, PyObject* arguments, PyObject* keywords) {
    static const char* names[] = {"transform", "orthographic", "vertical_fov", "orthographic_height", "shift_x", "shift_y", "near", "far", "through_camera",
                                  "window",    "aspect",       nullptr};
    CameraView view;
    PyObject* rows = nullptr;
    int orthographic = 0;
    int throughCamera = 0;
    Core::float4 window{0.0f, 0.0f, 0.0f, 0.0f};
    if (!PyArg_ParseTupleAndKeywords(arguments, keywords, "O|$pffffffp(ffff)f", const_cast<char**>(names), &rows, &orthographic, &view.verticalFov,
                                     &view.orthographicHeight, &view.shift.x, &view.shift.y, &view.near, &view.far, &throughCamera, &window.x, &window.y,
                                     &window.z, &window.w, &view.aspect))
        return nullptr;
    view.throughCamera = throughCamera != 0;
    if (window.z != window.x)
        view.window = window;
    if (!parseTransform(rows, view.transform))
        return nullptr;
    view.orthographic = orthographic != 0;
    return result(engineOf(self).setCamera(view));
}

PyObject* crop(PyObject* self, PyObject* arguments) {
    Core::float4 window{0.0f, 0.0f, 1.0f, 1.0f};
    if (!PyArg_ParseTuple(arguments, "ffff", &window.x, &window.y, &window.z, &window.w))
        return nullptr;
    return result(engineOf(self).crop(window));
}

PyObject* render(PyObject* self, PyObject*) {
    const std::expected<bool, NoorRay::Core::Error> rendered = withoutGil([&] { return engineOf(self).render(); });
    if (!rendered)
        return raise(rendered.error());
    return PyBool_FromLong(*rendered ? 1 : 0);
}

//! The poll of render_film runs with the GIL; an exception in it stops the film and goes to the caller.
PyObject* renderFilm(PyObject* self, PyObject* arguments, PyObject* keywords) {
    static const char* names[] = {"poll", "interval", nullptr};
    PyObject* poll = nullptr;
    double interval = 0.1;
    if (!PyArg_ParseTupleAndKeywords(arguments, keywords, "O|d", const_cast<char**>(names), &poll, &interval))
        return nullptr;
    if (!PyCallable_Check(poll)) {
        PyErr_SetString(PyExc_TypeError, "poll must be callable");
        return nullptr;
    }
    bool raised = false;
    const auto polls = [&] {
        const PyGILState_STATE state = PyGILState_Ensure();
        const NoorRay::Python::Object value(PyObject_CallNoArgs(poll));
        const int keeps = value ? PyObject_IsTrue(value.get()) : -1;
        raised = keeps < 0;
        PyGILState_Release(state);
        return keeps > 0;
    };
    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(std::max(interval, 0.0)));
    const std::expected<bool, NoorRay::Core::Error> rendered = withoutGil([&] { return engineOf(self).renderFilm(polls, period); });
    if (raised)
        return nullptr;
    if (!rendered)
        return raise(rendered.error());
    return PyBool_FromLong(*rendered ? 1 : 0);
}

//! None renders a frame alone; (job, frame) a frame of an animation render job.
PyObject* setAnimationFrame(PyObject* self, PyObject* argument) {
    if (argument == Py_None) {
        engineOf(self).setAnimationFrame(std::nullopt);
        Py_RETURN_NONE;
    }
    unsigned long long job = 0;
    long long frame = 0;
    if (!PyArg_ParseTuple(argument, "KL", &job, &frame))
        return nullptr;
    const bool continues = engineOf(self).continuesAnimation({job, frame});
    engineOf(self).setAnimationFrame(NoorRay::Python::Engine::AnimationFrame{job, frame});
    return PyBool_FromLong(continues ? 1 : 0);
}

PyObject* continuesAnimation(PyObject* self, PyObject* argument) {
    unsigned long long job = 0;
    long long frame = 0;
    if (!PyArg_ParseTuple(argument, "KL", &job, &frame))
        return nullptr;
    return PyBool_FromLong(engineOf(self).continuesAnimation({job, frame}) ? 1 : 0);
}

PyObject* denoise(PyObject* self, PyObject*) {
    return result(withoutGil([&] { return engineOf(self).denoise(); }));
}

std::optional<std::span<float>> floats(BufferView& buffer, PyObject* pixels) {
    if (!buffer.open(pixels, PyBUF_CONTIG | PyBUF_FORMAT))
        return std::nullopt;
    if (buffer.view.itemsize != sizeof(float) || (buffer.view.format && std::strcmp(buffer.view.format, "f") != 0)) {
        PyErr_SetString(PyExc_TypeError, "the pixel buffer must hold 32-bit floats");
        return std::nullopt;
    }
    return std::span<float>(static_cast<float*>(buffer.view.buf), static_cast<std::size_t>(buffer.view.len) / sizeof(float));
}

PyObject* read(PyObject* self, PyObject* pixels) {
    BufferView buffer;
    const std::optional<std::span<float>> values = floats(buffer, pixels);
    if (!values)
        return nullptr;
    return result(withoutGil([&] { return engineOf(self).read(*values); }));
}

std::optional<FilmPass> parsePass(const std::string_view name) {
    if (name == "Depth")
        return FilmPass::Depth;
    if (name == "Normal")
        return FilmPass::Normal;
    if (name == "Diffuse Color")
        return FilmPass::DiffuseColor;
    if (name == "Noisy Image")
        return FilmPass::NoisyImage;
    return std::nullopt;
}

PyObject* readPass(PyObject* self, PyObject* arguments) {
    const char* name = nullptr;
    PyObject* pixels = nullptr;
    if (!PyArg_ParseTuple(arguments, "sO", &name, &pixels))
        return nullptr;
    const std::optional<FilmPass> pass = parsePass(name);
    if (!pass) {
        PyErr_Format(PyExc_ValueError, "there is no pass %s", name);
        return nullptr;
    }
    BufferView buffer;
    const std::optional<std::span<float>> values = floats(buffer, pixels);
    if (!values)
        return nullptr;
    return result(withoutGil([&] { return engineOf(self).readPass(*pass, *values); }));
}

PyObject* openGl(PyObject* self, PyObject*) {
    return result(engineOf(self).openGl());
}

PyObject* presentGl(PyObject* self, PyObject*) {
    const std::expected<bool, NoorRay::Core::Error> presented = engineOf(self).presentGl();
    if (!presented)
        return raise(presented.error());
    return PyBool_FromLong(*presented ? 1 : 0);
}

PyObject* openCopy(PyObject* self, PyObject*) {
    return result(engineOf(self).openCopy());
}

PyObject* readCopy(PyObject* self, PyObject* pixels) {
    BufferView buffer;
    if (!buffer.open(pixels, PyBUF_CONTIG | PyBUF_FORMAT))
        return nullptr;
    if (buffer.view.itemsize != sizeof(std::uint32_t) || (buffer.view.format && std::strchr("IiLl", buffer.view.format[0]) == nullptr)) {
        PyErr_SetString(PyExc_TypeError, "the pixel buffer must hold 32-bit integers");
        return nullptr;
    }
    const std::span<std::uint32_t> words(static_cast<std::uint32_t*>(buffer.view.buf), static_cast<std::size_t>(buffer.view.len) / sizeof(std::uint32_t));
    const std::expected<bool, NoorRay::Core::Error> copied = withoutGil([&] { return engineOf(self).readCopy(words); });
    if (!copied)
        return raise(copied.error());
    return PyBool_FromLong(*copied);
}

PyObject* getCopyPending(PyObject* self, void*) {
    return PyBool_FromLong(engineOf(self).isCopyPending());
}

PyObject* getReady(PyObject* self, void*) {
    return PyBool_FromLong(engineOf(self).isReady());
}

PyObject* getComplete(PyObject* self, void*) {
    return PyBool_FromLong(engineOf(self).isComplete());
}

PyObject* getSamples(PyObject* self, void*) {
    return PyLong_FromUnsignedLong(engineOf(self).getSampleCount());
}

PyObject* getCompiling(PyObject* self, void*) {
    const std::string notice = engineOf(self).getCompileNotice();
    return PyUnicode_FromStringAndSize(notice.data(), static_cast<Py_ssize_t>(notice.size()));
}

PyObject* getCompileProgress(PyObject* self, void*) {
    const NoorRay::Render::CompileProgress progress = engineOf(self).getCompileProgress();
    return Py_BuildValue("(II)", progress.ready, progress.total);
}

PyObject* getWidth(PyObject* self, void*) {
    return PyLong_FromUnsignedLong(engineOf(self).getWidth());
}

PyObject* getHeight(PyObject* self, void*) {
    return PyLong_FromUnsignedLong(engineOf(self).getHeight());
}

PyObject* stringList(const std::span<const std::string> warnings) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(warnings.size()));
    if (!list)
        return nullptr;
    for (std::size_t index = 0; index < warnings.size(); ++index) {
        PyObject* text = PyUnicode_FromStringAndSize(warnings[index].data(), static_cast<Py_ssize_t>(warnings[index].size()));
        if (!text) {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SetItem(list, static_cast<Py_ssize_t>(index), text);
    }
    return list;
}

PyObject* getWarnings(PyObject* self, void*) {
    return stringList(engineOf(self).getWarnings());
}

PyObject* getDenoisers(PyObject*, PyObject*) {
    PyObject* list = PyList_New(0);
    if (!list)
        return nullptr;
    for (const char* name : {"off", "open_dlss_rr"})
        if (isBuilt(*parseDenoiser(name))) {
            PyObject* text = PyUnicode_FromString(name);
            if (!text || PyList_Append(list, text) != 0) {
                Py_XDECREF(text);
                Py_DECREF(list);
                return nullptr;
            }
            Py_DECREF(text);
        }
    return list;
}

PyObject* exportScene(PyObject*, PyObject* arguments, PyObject* keywords) {
    static const char* names[] = {"depsgraph", "path", "approximate", "frames", "options", nullptr};
    PyObject* depsgraph = nullptr;
    const char* path = nullptr;
    int approximate = 0;
    PyObject* range = Py_None;
    PyObject* options = Py_None;
    if (!PyArg_ParseTupleAndKeywords(arguments, keywords, "Os|$pOO", const_cast<char**>(names), &depsgraph, &path, &approximate, &range, &options))
        return nullptr;
    std::optional<EngineSettings> settings;
    if (options != Py_None) {
        if (!PyDict_Check(options)) {
            PyErr_SetString(PyExc_TypeError, "options must be None or a dict of the keywords of Engine.configure");
            return nullptr;
        }
        PyObject* none = PyTuple_New(0);
        settings = parseSettings(none, options);
        Py_DECREF(none);
        if (!settings)
            return nullptr;
    }
    std::optional<NoorRay::Python::FrameRange> frames;
    if (range != Py_None) {
        frames.emplace();
        if (!PyTuple_Check(range)) {
            PyErr_SetString(PyExc_TypeError, "frames must be None or a tuple of the first and the last frame");
            return nullptr;
        }
        if (!PyArg_ParseTuple(range, "ii", &frames->first, &frames->last))
            return nullptr;
        if (frames->last < frames->first) {
            PyErr_SetString(PyExc_ValueError, "the frame range ends before it starts");
            return nullptr;
        }
    }
    const std::expected<std::vector<std::string>, NoorRay::Core::Error> warnings = NoorRay::Python::exportScene(
        NoorRay::Python::Object::borrow(depsgraph), std::filesystem::path(reinterpret_cast<const char8_t*>(path)), approximate != 0, frames, settings);
    if (!warnings)
        return raise(warnings.error());
    return stringList(*warnings);
}

PyObject* motionBlur(PyObject*, PyObject* arguments, PyObject* keywords) {
    static const char* names[] = {"shutter", "shutter_position", "motion_steps", "shutter_curve", nullptr};
    NoorRay::Render::MotionBlur defaults;
    float shutter = defaults.shutter;
    const char* position = "center";
    unsigned int steps = defaults.steps;
    PyObject* curve = Py_None;
    if (!PyArg_ParseTupleAndKeywords(arguments, keywords, "|$fsIO", const_cast<char**>(names), &shutter, &position, &steps, &curve))
        return nullptr;
    const std::optional<NoorRay::Render::MotionBlur> blur = parseMotionBlur(true, shutter, position, steps, curve);
    if (!blur)
        return nullptr;
    const std::vector<float> offsets = blur->keyOffsets();
    const NoorRay::Python::Object keys(floatList(offsets));
    const NoorRay::Python::Object quantiles(floatList(offsets.empty() ? std::span<const float>{} : std::span<const float>(blur->curve)));
    if (!keys || !quantiles)
        return nullptr;
    return PyTuple_Pack(2, keys.get(), quantiles.get());
}

PyObject* prepare(PyObject*, PyObject*) {
    NoorRay::Python::prepareDevice();
    Py_RETURN_NONE;
}

PyObject* setHelpers(PyObject*, PyObject* module) {
    NoorRay::Python::Reader::setHelpers(NoorRay::Python::Object::borrow(module));
    Py_RETURN_NONE;
}

PyMethodDef moduleMethods[] = {
    {"set_helpers", setHelpers, METH_O, "Sets the Python module with the helper functions that a sync calls, or None."},
    {"export_scene", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(exportScene)), METH_VARARGS | METH_KEYWORDS,
     "Writes a depsgraph as a .nrs file: export_scene(depsgraph, path, *, approximate=False, frames=None, options=None). frames is None for the current "
     "frame, or the first and the last frame of an animation; options are the keywords of Engine.configure that the file keeps. Returns the warnings."},
    {"denoisers", getDenoisers, METH_NOARGS,
     "The denoisers of this build: off and open_dlss_rr; a build without the OpenDLSS-RR plugin, such as the web build, has no open_dlss_rr."},
    {"motion_blur", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(motionBlur)), METH_VARARGS | METH_KEYWORDS,
     "The motion keys of Cycles' Motion Blur: motion_blur(*, shutter=0.5, shutter_position='center', motion_steps=5, shutter_curve=None) gives the frame "
     "offsets of the keys and the shutter times of set_shutter, both empty without blur. shutter_curve holds the weights of the curve at evenly spaced times."},
    {"prepare", prepare, METH_NOARGS,
     "Makes the one Vulkan device of all engines on a thread and compiles the viewport kernels there, so that an Engine opens without the wait."},
    {nullptr, nullptr, 0, nullptr},
};

PyMethodDef engineMethods[] = {
    {"sync", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(sync)), METH_VARARGS | METH_KEYWORDS,
     "Brings the scene to a Blender depsgraph: sync(depsgraph, *, approximate=False). Unsupported nodes fail unless approximate is set."},
    {"sync_motion", syncMotion, METH_VARARGS,
     "Reads the object and camera transforms and the deformed mesh vertices of the depsgraph as motion key key of keys: sync_motion(depsgraph, key, keys). "
     "Call it after sync, for each key "
     "at its time; the last key gives the scene the keys."},
    {"set_lighting", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(setLighting)), METH_VARARGS | METH_KEYWORDS,
     "Sets the lighting of a rendered viewport, which the next sync applies: set_lighting(*, scene_world=True, scene_lights=True, studio_light='', "
     "rotation=0, intensity=1, background_alpha=1). Without the scene world the studio light file lights the scene, turned by rotation about z, "
     "and camera rays see it over the world colour by background_alpha; without the scene lights the light objects go."},
    {"set_shutter", setShutter, METH_O,
     "Sets the shutter times in [0, 1] at evenly spaced quantiles of the shutter curve, which the samples of motion blur take; an empty list turns motion "
     "blur off."},
    {"set_animation_frame", setAnimationFrame, METH_O,
     "Sets the frame of the final render that follows: (job, frame) in an animation render job, or None for a frame alone. A frame after the last one "
     "of the same job keeps the history of OpenDLSS-RR, so an animation denoises without flicker. Returns whether it goes on from the last frame."},
    {"continues_animation", continuesAnimation, METH_O, "Whether (job, frame) is the frame after the last animation frame of the session."},
    {"resize", resize, METH_VARARGS, "Resizes the film to width x height."},
    {"configure", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(configure)), METH_VARARGS | METH_KEYWORDS,
     "Sets the path tracer settings: samples (the frames of a final render; the samples of a still viewport, 0 has no limit), denoiser (see denoisers()), "
     "temporal, max_bounces, "
     "volume_bounces, transparent_bounces, clamp_direct and clamp_indirect (0 for none), filter_width (pixels of the Blackman-Harris pixel filter), "
     "final (wait for the kernels), light_tree (false picks lights by power), "
     "seed, reuse (off, di for ReSTIR DI or pt for ReSTIR PT), radiance_cache, render_scale (0.25 to 1, of DLSS-RR), exposure and "
     "gaussian_shading (off, emissive or scattering)."},
    {"set_camera", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(setCamera)), METH_VARARGS | METH_KEYWORDS,
     "Sets the active camera; every call restarts the accumulation."},
    {"set_eye", setEye, METH_VARARGS,
     "Moves the camera to one eye of a stereo view: set_eye(transform, offset_x) with the 3x4 rows of the eye in NoorRay's space and the sensor offset in "
     "metres."},
    {"crop", crop, METH_VARARGS, "Sets the part of the image that the film covers: crop(left, top, right, bottom), from 0 to 1 with the top at 0."},
    {"read_pass", readPass, METH_VARARGS,
     "Writes a geometry pass of the first samples, or the film before its denoise, top row first: read_pass(name, buffer), with Depth, Normal, "
     "Diffuse Color or Noisy Image."},
    {"render", render, METH_NOARGS,
     "Renders one frame; False without one when a viewport that shares its film still waits for the GPU or OpenGL, so the next redraw tries again."},
    {"render_film", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(renderFilm)), METH_VARARGS | METH_KEYWORDS,
     "Renders frames until the film is complete, at least one, without the GIL: render_film(poll, interval=0.1). poll() runs between frames at most "
     "every interval seconds, and False from it stops the film. Returns False when poll stopped it."},
    {"denoise", denoise, METH_NOARGS, "Denoises the film of a final render that stopped before its samples; a complete film is denoised already."},
    {"read", read, METH_O, "Writes the linear RGBA film, top row first, into a writable buffer of width * height * 4 floats."},
    {"open_gl", openGl, METH_NOARGS,
     "Shares the film with the current OpenGL context. Draw an RGBA16F GPUTexture of the film size just before: it becomes the target of present_gl."},
    {"present_gl", presentGl, METH_NOARGS,
     "Copies the last rendered frame into the target texture of open_gl on the GPU, top row first, without the CPU; False when no new frame was there."},
    {"open_copy", openCopy, METH_NOARGS, "Renders into images that read_copy copies, for a Blender that cannot share images, as with its Vulkan backend."},
    {"read_copy", readCopy, METH_O,
     "Writes the newest finished frame as RGBA half floats, top row first, into a writable buffer of width * height * 2 32-bit integers; False when "
     "there is no new frame."},
    {nullptr, nullptr, 0, nullptr},
};

PyGetSetDef engineProperties[] = {
    {"complete", getComplete, nullptr, "True when the film has the configured number of samples.", nullptr},
    {"samples", getSamples, nullptr, "The number of samples in the film.", nullptr},
    {"ready", getReady, nullptr, "True when a redraw of the viewport has work: a finished frame to show, or room for the next frame.", nullptr},
    {"copy_pending", getCopyPending, nullptr, "True when a rendered frame waits for read_copy or present_gl.", nullptr},
    {"compile_progress", getCompileProgress, nullptr, "The kernels of the next traced frame that are compiled and all of them, as (ready, total).", nullptr},
    {"compiling", getCompiling, nullptr, "What still compiles in the background and what the frames show until it is ready; empty when nothing does.", nullptr},
    {"width", getWidth, nullptr, "The width of the film.", nullptr},
    {"height", getHeight, nullptr, "The height of the film.", nullptr},
    {"warnings", getWarnings, nullptr, "The warnings of the last sync.", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyType_Slot engineSlots[] = {
    {Py_tp_new, reinterpret_cast<void*>(newEngine)},
    {Py_tp_init, reinterpret_cast<void*>(initEngine)},
    {Py_tp_dealloc, reinterpret_cast<void*>(deleteEngine)},
    {Py_tp_methods, engineMethods},
    {Py_tp_getset, engineProperties},
    {Py_tp_doc,
     const_cast<char*>("Engine(width, height): a Vulkan device, a NoorRay scene and its path tracer; a closed engine leaves its device to the next.")},
    {0, nullptr},
};

PyType_Spec engineSpec = {"noorray.Engine", sizeof(EngineObject), 0, Py_TPFLAGS_DEFAULT, engineSlots};

int executeModule(PyObject* module) {
    PyObject* type = PyType_FromSpec(&engineSpec);
    if (!type)
        return -1;
    const int added = PyModule_AddObjectRef(module, "Engine", type);
    Py_DECREF(type);
    return added;
}

PyModuleDef_Slot moduleSlots[] = {
    {Py_mod_exec, reinterpret_cast<void*>(executeModule)},
    {0, nullptr},
};

//! The shared device ends with the module, before Python ends.
void freeModule(void*) {
    NoorRay::Python::Reader::setHelpers({});
    NoorRay::Python::releaseDevice();
}

PyModuleDef moduleDefinition = {PyModuleDef_HEAD_INIT, "noorray", "The NoorRay path tracer.", 0, moduleMethods, moduleSlots, nullptr, nullptr, freeModule};

}

PyMODINIT_FUNC PyInit_noorray() {
    NoorRay::Render::prepareDenoiserPlugins();
    return PyModuleDef_Init(&moduleDefinition);
}
