#include "NoorRay.App/UI/Controllers/RenderSettingsController.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <format>
#include <optional>
#include <string_view>

#include "NoorRay.App/UI/Controls/FieldCommit.h"
#include "NoorRay.App/UI/Controls/ViewportElement.h"
#include "NoorRay.App/UI/Models/AppModel.h"
#include "NoorRay/Gpu/GaussianAccelerationStructure.h"
#include "NoorRay/Render/RenderOptions.h"
#include "NoorRay/Render/Upscale/DlssRr.h"
#include "RmlKit/UI/Models/Model.h"

namespace NoorRay::App {

namespace {

//! The denoiser names of the add-on, in the order of Render::Denoiser.
constexpr std::array<std::string_view, 2> denoiserNames{"off", "openDlssRr"};
constexpr std::array<std::string_view, 3> reuseNames{"off", "di", "pt"};
constexpr std::array<std::string_view, 3> gaussianShadingNames{"off", "emissive", "scattering"};
constexpr std::array<std::string_view, 4> upscaleQualityNames{"native", "quality", "performance", "ultraPerformance"};
constexpr std::array<std::string_view, 3> shutterPositionNames{"start", "center", "end"};

template <class Enum, std::size_t Count>
Rml::String nameOf(const std::array<std::string_view, Count>& names, const Enum value) {
    return Rml::String(names[static_cast<std::size_t>(value)]);
}

template <class Enum, std::size_t Count>
Enum valueOf(const std::array<std::string_view, Count>& names, const Rml::String& name) {
    const auto found = std::ranges::find(names, std::string_view(name));
    if (found == names.end())
        RmlKit::UI::fatal(std::format("the render setting value {} is unknown", name));
    return static_cast<Enum>(found - names.begin());
}

}

RenderSettingsController::RenderSettingsController(RmlKit::UI::Model& model, AppModel& app, Session::Session& session, ViewportElementInstancer& viewports)
    : model(model), app(app), session(session), viewports(viewports) {
    model.on("renderMode", [this](Rml::Event& event) { onApply(event); });
    model.on("renderApply", [this](Rml::Event& event) { onApply(event); });
    model.on("renderRestart", [this] { onRestart(); });
    app.renderSettings.openDlssRrBuilt = Render::DlssRr::isBuilt();
    if (!app.renderSettings.openDlssRrBuilt)
        app.renderSettings.denoiser = "off";
    app.renderSettings.gaussianTracingBuilt = Gpu::GaussianAccelerationStructure::isAvailable();
    viewports.getEvents().optionsOpened = [this](const Render::RenderOptions& options) {
        showOptions(options);
        apply(read());
    };
    //! The editor starts with the defaults of the Blender add-on and of Cycles.
    apply(read());
}

void RenderSettingsController::showOptions(const Render::RenderOptions& options) {
    RenderSettingsModel& shown = app.renderSettings;
    if (options.denoiser != Render::Denoiser::OpenDlssRr || shown.openDlssRrBuilt)
        shown.denoiser = nameOf(denoiserNames, options.denoiser);
    shown.lightTree = options.lightTree;
    if (shown.gaussianTracingBuilt)
        shown.gaussianShading = nameOf(gaussianShadingNames, options.gaussianShading);
    shown.seed = static_cast<int>(options.seed & 0x7fffffffu);
    shown.temporal = options.temporal;
    shown.reuse = nameOf(reuseNames, options.reuse);
    shown.radianceCache = options.radianceCache;
    const auto quality = std::ranges::min_element(
        Render::upscaleQualityScales, [&](const float a, const float b) { return std::abs(a - options.renderScale) < std::abs(b - options.renderScale); });
    shown.upscaleQuality = Rml::String(upscaleQualityNames[static_cast<std::size_t>(quality - Render::upscaleQualityScales.begin())]);
    shown.maxBounces = static_cast<int>(options.maxBounces);
    shown.diffuseBounces = static_cast<int>(options.diffuseBounces);
    shown.glossyBounces = static_cast<int>(options.glossyBounces);
    shown.transmissionBounces = static_cast<int>(options.transmissionBounces);
    shown.volumeBounces = static_cast<int>(options.volumeBounces);
    shown.transparentBounces = static_cast<int>(options.transparentBounces);
    shown.clampDirect = options.clampDirect;
    shown.clampIndirect = options.clampIndirect;
    shown.filterGlossy = options.filterGlossy;
    shown.filmExposure = options.exposure;
    shown.pixelFilter = options.filterWidth;
    shown.motionBlur = options.motionBlur.enabled;
    shown.shutter = options.motionBlur.shutter;
    shown.shutterPosition = nameOf(shutterPositionNames, options.motionBlur.position);
    shown.motionSteps = static_cast<int>(options.motionBlur.steps);
}

Render::RenderOptions RenderSettingsController::readOptions() const {
    const RenderSettingsModel& shown = app.renderSettings;
    Render::RenderOptions options;
    options.denoiser = valueOf<Render::Denoiser>(denoiserNames, shown.denoiser);
    options.lightTree = shown.lightTree;
    options.gaussianShading = valueOf<Render::GaussianShading>(gaussianShadingNames, shown.gaussianShading);
    options.seed = static_cast<std::uint32_t>(std::max(shown.seed, 0));
    options.temporal = shown.temporal;
    options.reuse = valueOf<Render::Reuse>(reuseNames, shown.reuse);
    options.radianceCache = shown.radianceCache;
    options.renderScale = Render::upscaleQualityScales[static_cast<std::size_t>(valueOf<Render::UpscaleQuality>(upscaleQualityNames, shown.upscaleQuality))];
    const auto bounces = [](const int value) { return static_cast<std::uint32_t>(std::clamp(value, 0, 1024)); };
    options.maxBounces = bounces(shown.maxBounces);
    options.diffuseBounces = bounces(shown.diffuseBounces);
    options.glossyBounces = bounces(shown.glossyBounces);
    options.transmissionBounces = bounces(shown.transmissionBounces);
    options.volumeBounces = bounces(shown.volumeBounces);
    options.transparentBounces = bounces(shown.transparentBounces);
    options.clampDirect = std::max<float>(shown.clampDirect, 0.0f);
    options.clampIndirect = std::max<float>(shown.clampIndirect, 0.0f);
    options.filterGlossy = std::max<float>(shown.filterGlossy, 0.0f);
    options.exposure = std::max<float>(shown.filmExposure, 0.0f);
    options.filterWidth = std::clamp<float>(shown.pixelFilter, 0.01f, 10.0f);
    options.motionBlur = readMotionBlur();
    //! The app has no final render, so the samples and the adaptive sampling of a scene file pass through to the file it saves.
    if (const std::optional<Render::RenderOptions>& stored = session.getSceneOptions()) {
        options.samples = stored->samples;
        options.adaptiveThreshold = stored->adaptiveThreshold;
        options.adaptiveMinSamples = stored->adaptiveMinSamples;
    } else {
        options.samples = Render::RenderOptions{}.samples;
    }
    return options;
}

Render::MotionBlur RenderSettingsController::readMotionBlur() const {
    const RenderSettingsModel& shown = app.renderSettings;
    return {.enabled = shown.motionBlur,
            .shutter = std::max<float>(shown.shutter, 0.0f),
            .position = valueOf<Render::ShutterPosition>(shutterPositionNames, shown.shutterPosition),
            .steps = static_cast<std::uint32_t>(std::clamp(shown.motionSteps, 2, 64)),
            .curve = session.getMotionBlur().curve};
}

Render::RendererSettings RenderSettingsController::read() const {
    Render::RenderOptions options = readOptions();
    //! The viewport stops after its own frame count; the samples of the options are those of a final render.
    options.samples = static_cast<std::uint32_t>(std::max(app.renderSettings.maxFrames, 0));
    Render::RendererSettings settings = options.toRendererSettings();
    settings.display = session.getRenderer().getSettings().display;
    if (app.renderSettings.mode == "raster")
        settings.shading = Render::Shading::Raster;
    return settings;
}

void RenderSettingsController::apply(const Render::RendererSettings& settings) {
    //! DLSS-RR keeps its history over camera moves, so a smaller viewport while moving only discards it.
    const Render::RendererSettings validated = settings.validated(false);
    const bool temporal = validated.temporal && validated.denoiser != Render::Denoiser::Off;
    viewports.setMotionDivisor(temporal ? 1 : app.renderSettings.motionDivisor);
    session.getRenderer().setSettings(settings);
    session.setSceneOptions(readOptions());
    if (std::expected<void, Core::Error> blurred = session.setMotionBlur(readMotionBlur()); !blurred && viewports.getEvents().error)
        viewports.getEvents().error(blurred.error().message);
    model.dirty("renderSettings");
    viewports.invalidate();
}

void RenderSettingsController::onApply(Rml::Event& event) {
    if (!FieldCommit::isCommit(event))
        return;
    apply(read());
}

void RenderSettingsController::onRestart() {
    session.getRenderer().restartAccumulation();
    viewports.invalidate();
}

}
