#include "NoorRay.App/UI/Models/RenderSettingsModel.h"

namespace NoorRay::App {

void bind(Rml::DataModelConstructor& model, RenderSettingsModel& state) {
    auto fields = model.RegisterStruct<RenderSettingsModel>();
    fields.RegisterMember("motionDivisor", &RenderSettingsModel::motionDivisor);
    fields.RegisterMember("denoiser", &RenderSettingsModel::denoiser);
    fields.RegisterMember("openDlssRrBuilt", &RenderSettingsModel::openDlssRrBuilt);
    fields.RegisterMember("maxFrames", &RenderSettingsModel::maxFrames);
    fields.RegisterMember("renderSamples", &RenderSettingsModel::renderSamples);
    fields.RegisterMember("adaptiveSampling", &RenderSettingsModel::adaptiveSampling);
    fields.RegisterMember("adaptiveThreshold", &RenderSettingsModel::adaptiveThreshold);
    fields.RegisterMember("adaptiveMinSamples", &RenderSettingsModel::adaptiveMinSamples);
    fields.RegisterMember("lightTree", &RenderSettingsModel::lightTree);
    fields.RegisterMember("gaussianShading", &RenderSettingsModel::gaussianShading);
    fields.RegisterMember("gaussianTracingBuilt", &RenderSettingsModel::gaussianTracingBuilt);
    fields.RegisterMember("seed", &RenderSettingsModel::seed);
    fields.RegisterMember("animatedSeed", &RenderSettingsModel::animatedSeed);
    fields.RegisterMember("temporal", &RenderSettingsModel::temporal);
    fields.RegisterMember("reuse", &RenderSettingsModel::reuse);
    fields.RegisterMember("radianceCache", &RenderSettingsModel::radianceCache);
    fields.RegisterMember("upscaleQuality", &RenderSettingsModel::upscaleQuality);
    fields.RegisterMember("maxBounces", &RenderSettingsModel::maxBounces);
    fields.RegisterMember("diffuseBounces", &RenderSettingsModel::diffuseBounces);
    fields.RegisterMember("glossyBounces", &RenderSettingsModel::glossyBounces);
    fields.RegisterMember("transmissionBounces", &RenderSettingsModel::transmissionBounces);
    fields.RegisterMember("volumeBounces", &RenderSettingsModel::volumeBounces);
    fields.RegisterMember("transparentBounces", &RenderSettingsModel::transparentBounces);
    fields.RegisterMember("clampDirect", &RenderSettingsModel::clampDirect);
    fields.RegisterMember("clampIndirect", &RenderSettingsModel::clampIndirect);
    fields.RegisterMember("filterGlossy", &RenderSettingsModel::filterGlossy);
    fields.RegisterMember("filmExposure", &RenderSettingsModel::filmExposure);
    fields.RegisterMember("pixelFilter", &RenderSettingsModel::pixelFilter);
    fields.RegisterMember("viewTransform", &RenderSettingsModel::viewTransform);
    fields.RegisterMember("viewExposure", &RenderSettingsModel::viewExposure);
    model.Bind("renderSettings", &state);
}

}
