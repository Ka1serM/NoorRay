#pragma once

#include <cstdint>
#include <expected>
#include <utility>
#include <vector>

#include "NoorRHI/Pipelines/RayTracing.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Gpu {

class MeshBuffers;

class AccelerationStructures {
public:
    void markInstancesMoved() { instancesMoved = true; }
    void markInstanceSetChanged() { instanceSetChanged = true; }
    //! The NoorRHI flags of each instance in dense order; a change builds the TLAS again.
    void setInstanceFlags(std::vector<std::uint8_t> flags);
    //! The motion keys of the instances and, for each instance in dense order, its first key and key count; a change builds the TLAS again.
    void setMotion(std::vector<NoorRHI::MotionKey> keys, std::vector<NoorRHI::uint2> ranges);
    [[nodiscard]] std::expected<void, Core::Error> build(NoorRHI::Device& device, const Scene::Scene& scene, MeshBuffers& meshes);

    static std::uint8_t getMask(Scene::InstanceFlags flags);
    NoorRHI::AccelerationStructureHandle getTlas() const { return tlas ? tlas.getHandle() : NoorRHI::AccelerationStructureHandle{}; }
    bool isBuilt() const { return built; }
    bool isStale() const { return !built || instancesMoved || instanceSetChanged; }

private:
    NoorRHI::AccelerationStructure tlas;
    std::vector<NoorRHI::Instance> instances;
    std::vector<std::uint8_t> instanceFlags;
    std::vector<NoorRHI::MotionKey> motionKeys;
    std::vector<NoorRHI::uint2> motionRanges;
    bool built = false;
    bool instancesMoved = true;
    bool instanceSetChanged = true;
};

}
