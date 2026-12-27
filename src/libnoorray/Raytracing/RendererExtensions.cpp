#include "Raytracing/RendererExtensions.h"

#include <bit>
#include <stdexcept>

#include "Shared/Frame.h"
#include "Shared/Raytracing.h"

void RendererExtensions::validate() const
{
    uint32_t usedAovSlots = 0;
    for (const AovType* aov : aovs) {
        if (aov->slot >= nr::graphics::ExtensionAovCount || (usedAovSlots >> aov->slot & 1u) != 0)
            throw std::invalid_argument("AOV " + aov->name + " has slot " + std::to_string(aov->slot)
                + ", which is out of range or taken");
        usedAovSlots |= 1u << aov->slot;
    }
    uint32_t usedMasks = nr::graphics::RaytracingMaskMesh;
    uint32_t usedSettingSlots = 0;
    for (const RenderableType* type : renderables) {
        if (!std::has_single_bit(static_cast<uint32_t>(type->rayMask))
                || (usedMasks & type->rayMask) != 0)
            throw std::invalid_argument("Renderable type " + type->name
                + " needs a ray mask of one bit that no mesh or other type uses");
        usedMasks |= type->rayMask;
        for (const RenderSetting& setting : type->settings) {
            if (setting.slot >= nr::graphics::ExtensionSettingCount
                    || (usedSettingSlots >> setting.slot & 1u) != 0)
                throw std::invalid_argument("Setting " + setting.name + " of renderable type "
                    + type->name + " has slot " + std::to_string(setting.slot)
                    + ", which is out of range or taken");
            usedSettingSlots |= 1u << setting.slot;
        }
    }
}
