#pragma once

#include "Camera.h"
#include "Environment.h"
#include "Light.h"
#include "Material.h"
#include "RenderSettings.h"
#include "Scene.h"

#ifdef __cplusplus
namespace nr::graphics {
#endif

// Room for the settings (RenderSetting) and the AOVs (AovType) that renderer
// extensions register.
static const uint ExtensionSettingCount = 16u;
static const uint ExtensionAovCount = 8u;

struct Frame
{
    Scene scene;
    GpuPtr(uint) lens;
    GpuPtr(GpuPtr(Material)) materials;
    GpuPtr(PointLight) pointLights;
    uint pointLightCount;
    uint pointLightPadding;
    GpuPtr(SpotLight) spotLights;
    uint spotLightCount;
    uint spotLightPadding;
    GpuPtr(RectLight) rectLights;
    uint rectLightCount;
    uint rectLightPadding;
    GpuPtr(DirectionalLight) directionalLights;
    uint directionalLightCount;
    uint directionalLightPadding;
    GpuPtr(MeshLight) meshLights;
    uint meshLightCount;
    // Sum of every light's selection weight, for uniform-vs-weighted picking.
    float lightFiniteWeight;
    GpuPtr(uint) energyLuts;
    GpuPtr(uint) spectralTables;
    GpuPtr(Environment) environment;
    GpuPtr(float4) accumulation;
    uint64_t topLevelAS;
    // Bindless texture slots of the output images.
    uint colorImage;
    uint albedoImage;
    uint normalImage;
    uint positionImage;
    uint cryptomatteImage;
    // Bindless texture slots of the registered AOVs, by the slot each
    // declares, and a bit for each slot in use. The ray generation stage
    // clears them and hit stages write them at DispatchRaysIndex().
    uint extensionAovMask;
    uint extensionAovImages[ExtensionAovCount];
    uint materialSampler;
    // Added to the mip level of material textures sampled by ray differentials.
    float textureLodBias;
    // The realtime camera's near plane and orthographic far plane, which the
    // projection MaterialX materials read is built with.
    float nearPlane;
    float orthographicFarPlane;

    uint width;
    uint height;
    uint frameIndex;
    float gameTime;
    uint sampleIndex;
    float shutterOpen;
    float shutterClose;
    // The values of the registered settings, at the slots they declare.
    float extensionSettings[ExtensionSettingCount];
    uint maxBounces;
    float indirectLightClamp;
    uint transparentBackground;
    // The viewed AOV needs a measurement, not a beauty sample: one ray
    // through the pixel and lens centres, with no bounces.
    uint primaryRaysOnly;
    Camera camera;
};

#ifdef __cplusplus
} // namespace nr::graphics
#endif
