#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "NoorRHI/Device/Device.h"
#include "NoorRHI/Device/Interop.h"
#include "NoorRHI/Resources/Image.h"
#include "NoorRay/Core/Error.h"

namespace NoorRay::Python {

//! Shows NoorRHI images in a Blender GPUTexture on the GPU; every call needs Blender's OpenGL context current, as it is in RenderEngine.view_draw.
class GlInterop {
public:
    //! The render writes one image while OpenGL copies the other.
    static constexpr std::size_t slotCount = 2;

    GlInterop() = default;
    GlInterop(const GlInterop&) = delete;
    GlInterop& operator=(const GlInterop&) = delete;
    //! The OpenGL objects outlive this until a later call with a current context frees them.
    ~GlInterop();

    //! Imports RGBA16F images opened with ImageUsage::ExternalMemory, and takes as target the one bound RGBA16F texture of their size.
    [[nodiscard]] std::expected<void, Core::Error> open(NoorRHI::Device& device, std::span<const NoorRHI::Image, slotCount> images);
    //! The CPU does not wait, but OpenGL draws nothing else until the Vulkan work is done, so present a running frame only while frames are short.
    [[nodiscard]] std::expected<void, Core::Error> present(std::size_t slot);
    //! True once OpenGL has read the image of the slot, so that Vulkan can write it again; it waits for the copy up to the limit.
    [[nodiscard]] std::expected<bool, Core::Error> waitForCopy(std::size_t slot, std::chrono::nanoseconds limit);
    bool isOpen() const { return target != 0; }

private:
    struct Slot {
        std::uint32_t memoryObject = 0;
        std::uint32_t texture = 0;
        //! The fence of the last copy from this slot.
        void* fence = nullptr;
        //! One semaphore per slot: a shared one could be signalled twice while OpenGL waits behind another viewport, losing a signal and hanging OpenGL.
        NoorRHI::Interop::SharedSemaphore signal;
        std::uint32_t semaphore = 0;
    };

    void release();

    std::array<Slot, slotCount> slots{};
    std::uint32_t target = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

}
