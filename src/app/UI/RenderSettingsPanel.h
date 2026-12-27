#pragma once

#include <string>

#include "UI/ImGuiComponent.h"
#include "Raytracing/RendererExtensions.h"

class Scene;

class RenderSettingsPanel : public ImGuiComponent
{
public:
    // Offers the settings and AOV views of the extensions, which must outlive it.
    RenderSettingsPanel(std::string name, Scene& scene, const RendererExtensions& extensions);

    void renderUi() override;

private:
    Scene& scene;
    const RendererExtensions& extensions;
};
