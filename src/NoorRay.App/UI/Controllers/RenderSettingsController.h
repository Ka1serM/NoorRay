#pragma once

#include <RmlUi/Core/DataModelHandle.h>
#include <RmlUi/Core/Event.h>
#include <RmlUi/Core/Types.h>

#include "NoorRay/Render/MotionBlur.h"
#include "NoorRay/Render/RenderOptions.h"
#include "NoorRay/Session/Session.h"

namespace RmlKit::UI {
class Model;
}

namespace NoorRay::App {

class AppModel;
class ViewportElementInstancer;

class RenderSettingsController {
public:
    RenderSettingsController(RmlKit::UI::Model& model, AppModel& app, Session::Session& session, ViewportElementInstancer& viewports);
    RenderSettingsController(const RenderSettingsController&) = delete;
    RenderSettingsController& operator=(const RenderSettingsController&) = delete;

private:
    void onApply(Rml::Event& event);
    void onRestart();

    Render::RenderOptions readOptions() const;
    //! Shows the render settings of an opened scene file; the viewport keeps its own frame count, as the add-on keeps its viewport samples.
    void showOptions(const Render::RenderOptions& options);
    //! The motion blur of the session, which the render settings show beside the renderer settings.
    Render::MotionBlur readMotionBlur() const;
    Render::RendererSettings read() const;
    void apply(const Render::RendererSettings& settings);

    RmlKit::UI::Model& model;
    AppModel& app;
    Session::Session& session;
    ViewportElementInstancer& viewports;
};

}
