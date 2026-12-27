#include "UI/RenderSettingsPanel.h"

#include <algorithm>
#include <cfloat>
#include <string>
#include <utility>
#include <vector>

#include <imgui.h>

#include "Shared/RenderSettings.h"
#include "Scene/Scene.h"
#include "UI/ImGuiManager.h"
#include "UI/MathInput.h"

RenderSettingsPanel::RenderSettingsPanel(std::string name, Scene& scene,
    const RendererExtensions& extensions)
    : ImGuiComponent(std::move(name)), scene(scene), extensions(extensions)
{
}

void RenderSettingsPanel::renderUi()
{
    RenderSettings& settings = scene.getRenderSettings();
    bool changed = false;

    ImGui::Begin(name.c_str());
    if (ImGui::BeginTable(
        "RenderSettingsTable", 2,
        ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoBordersInBody))
    {
        ImGui::TableSetupColumn("Label");
        ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch);

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted("Tonemapping");
        ImGui::TableSetColumnIndex(1);
        changed |= ImGui::Checkbox("##Tonemapping", &settings.tonemappingEnabled);

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted("Samples Per Pixel");
        ImGui::TableSetColumnIndex(1);
        ImGui::SetNextItemWidth(-FLT_MIN);
        changed |= MathInput::DragInt("##SamplesDrag", &settings.samples, 0.1f, 1, 64, "%d");

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted("Max Samples");
        ImGui::TableSetColumnIndex(1);
        ImGui::SetNextItemWidth(-FLT_MIN);
        changed |= MathInput::DragInt("##MaxSamples", &settings.maxSamples, 1.f, 1, 100000, "%d");

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted("Max Bounces");
        ImGui::TableSetColumnIndex(1);
        ImGui::SetNextItemWidth(-FLT_MIN);
        changed |= MathInput::DragInt("##MaxBounces", &settings.maxBounces, 0.1f, 1, 64, "%d");

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted("Indirect Light Clamp");
        ImGui::TableSetColumnIndex(1);
        ImGui::SetNextItemWidth(-FLT_MIN);
        changed |= MathInput::DragFloat(
            "##IndirectLightClamp", &settings.indirectLightClamp,
            0.1f, 0.0f, 100000.0f, "%.2f",
            ImGuiSliderFlags_AlwaysClamp);

        // Every realtime mode is one selector; a stage's first entry is Off.
        const auto stageCombo = [&changed]<class Mode>(const char* label, const char* id,
            Mode& mode, const auto& names) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(label);
            ImGui::TableSetColumnIndex(1);
            ImGui::SetNextItemWidth(-FLT_MIN);
            int value = static_cast<int>(mode);
            if (ImGui::Combo(id, &value, names, IM_ARRAYSIZE(names)))
            {
                mode = static_cast<Mode>(value);
                changed = true;
            }
        };
        static constexpr const char* kDenoiserModeNames[] = { "Off", "RELAX SH" };
        static constexpr const char* kUpscalerModeNames[] = { "Off", "Native AA", "Quality",
            "Balanced", "Performance", "Ultra Performance" };
        stageCombo("Denoiser", "##DenoiserMode", settings.denoiserMode, kDenoiserModeNames);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        stageCombo("Upscaler", "##UpscalerMode", settings.upscalerMode, kUpscalerModeNames);
        static constexpr const char* kLightingResolutionNames[] = { "Full", "Half", "Third", "Quarter", "3/4" };
        stageCombo("Lighting Resolution", "##LightingResolution", settings.lightingResolution,
            kLightingResolutionNames);

        for (const RenderableType* type : extensions.renderables)
            for (const RenderSetting& setting : type->settings)
            {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextUnformatted(setting.name.c_str());
                ImGui::TableSetColumnIndex(1);
                ImGui::SetNextItemWidth(-FLT_MIN);
                const std::string id = "##" + setting.name;
                const auto found = settings.custom.find(setting.name);
                float value = found == settings.custom.end() ? setting.defaultValue : found->second;
                bool edited = false;
                if (setting.options.empty())
                    edited = MathInput::SliderFloat(id.c_str(), &value, setting.min, setting.max, "%.2f");
                else
                {
                    int option = static_cast<int>(value);
                    const std::string& preview = setting.options[
                        std::clamp(option, 0, static_cast<int>(setting.options.size()) - 1)];
                    if (ImGui::BeginCombo(id.c_str(), preview.c_str()))
                    {
                        for (int i = 0; i < static_cast<int>(setting.options.size()); ++i)
                            if (ImGui::Selectable(setting.options[i].c_str(), i == option))
                            {
                                value = static_cast<float>(i);
                                edited = true;
                            }
                        ImGui::EndCombo();
                    }
                }
                if (edited)
                {
                    settings.custom[setting.name] = value;
                    changed = true;
                }
            }

        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted("Transparent Background");
        ImGui::TableSetColumnIndex(1);
        changed |= ImGui::Checkbox("##TransparentBg", &settings.transparentBackground);

        std::vector<const char*> bufferViewNames = {
            "Beauty", "Albedo", "Normal", "Cryptomatte", "Position"
        };
        for (const AovType* aov : extensions.aovs)
            bufferViewNames.push_back(aov->name.c_str());
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted("Buffer View");
        ImGui::TableSetColumnIndex(1);
        ImGui::SetNextItemWidth(-FLT_MIN);
        int bufVis = static_cast<int>(settings.bufferVisualization);
        if (ImGui::Combo("##BufferVis", &bufVis, bufferViewNames.data(),
                static_cast<int>(bufferViewNames.size())))
        {
            settings.bufferVisualization = static_cast<BufferVisualization>(bufVis);
            changed = true;
        }

        ImGui::EndTable();
    }

    if (changed)
        scene.setDirtyFlag(Accumulation);
    ImGui::End();
}
