#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "NoorRHI/Resources/Buffer.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Gpu/GraphBakes.h"
#include "NoorRay/Gpu/LightTree.h"
#include "NoorRay/Gpu/MaterialTable.h"
#include "NoorRay/Scene/Scene.h"
#include "NoorRay/Shaders/Common/GpuRecords.h"

namespace NoorRay::Gpu {

//! Analytic lights first, then one triangle light per triangle of each emissive instance. A light tree per light set samples them by importance.
class LightBuffers {
public:
    //! bakes holds the light shader of each light in dense order.
    [[nodiscard]] std::expected<void, Core::Error> update(NoorRHI::Device& device, const Scene::Scene& scene, std::span<const MaterialInfo> materials,
                                                          std::span<const LightBake> bakes);

    //! Moves the triangle lights of each instance that moved to its transform; the trees keep the synced bounds.
    [[nodiscard]] std::expected<void, Core::Error> moveEmitters(const Scene::Scene& scene, std::span<const Core::Transform> transforms,
                                                                std::span<const std::uint8_t> moved);
    //! Moves the lights with motion keys to time in [0, 1] of the shutter, or back to their transforms for a negative time.
    [[nodiscard]] std::expected<void, Core::Error> moveLights(NoorRHI::Device& device, const Scene::Scene& scene, std::span<const LightBake> bakes, float time);
    static Shaders::LightRecord makeRecord(const Scene::Light& light, const LightBake& bake, LightBounds& bounds);

    NoorRHI::Ptr<Shaders::LightRecord> getRecords() const { return records.getPtr(); }
    //! The sphere tree of the lights that rays can hit; triangle lights are not in it.
    NoorRHI::Ptr<Shaders::LightSphereNode> getSpheres() const { return spheres.getPtr(); }
    std::uint32_t getSphereCount() const { return sphereCount; }
    NoorRHI::Ptr<Shaders::LightTreeNode> getNodes() const { return nodes.getPtr(); }
    NoorRHI::Ptr<Shaders::LightTreeSet> getTreeSets() const { return treeSets.getPtr(); }
    NoorRHI::Ptr<NoorRHI::uint2> getTrails() const { return trails.getPtr(); }
    std::uint32_t getCount() const { return count; }
    bool areVisibleToCamera() const { return visibleToCamera; }
    //! Whether the trees leave out the triangle lights whose emission a graph evaluates, until weighBakedEmission reads what the device baked.
    bool awaitsEmission() const { return !pendingBounds.empty(); }
    //! After a frame that baked the emitters: weighs each evaluated triangle light by its baked emission and builds the trees again without the dark ones.
    [[nodiscard]] std::expected<void, Core::Error> weighBakedEmission(NoorRHI::Device& device);
    //! The first light of each instance in dense order, or invalidIndex when the instance does not emit.
    std::span<const std::uint32_t> getInstanceLights() const { return instanceLights; }
    NoorRHI::Ptr<std::uint32_t> getEmitterLights() const { return emitterLights.getPtr(); }
    NoorRHI::Ptr<NoorRHI::uint2> getEmitterRanges() const { return emitterRanges.getPtr(); }
    //! The graph programs with triangle lights to bake, and their light counts.
    std::span<const std::pair<std::uint32_t, std::uint32_t>> getEmitterPrograms() const { return emitterPrograms; }
    //! Changes when a light index can name another light than before (an emissive instance hidden); older light indices hold only while it stays.
    std::uint64_t getLayout() const { return layout; }
    //! Changes when the light trees are built again; a node index holds only while it stays.
    std::uint64_t getTrees() const { return trees; }

private:
    [[nodiscard]] std::expected<void, Core::Error> uploadSpheres(NoorRHI::Device& device);
    [[nodiscard]] std::expected<void, Core::Error> buildTrees(NoorRHI::Device& device, std::span<const LightBounds> lightBounds);

    NoorRHI::Buffer<Shaders::LightRecord> records;
    //! The records as update made them, which motion blur moves.
    std::vector<Shaders::LightRecord> hostRecords;
    NoorRHI::Buffer<Shaders::LightSphereNode> spheres;
    NoorRHI::Buffer<Shaders::LightTreeNode> nodes;
    NoorRHI::Buffer<Shaders::LightTreeSet> treeSets;
    NoorRHI::Buffer<NoorRHI::uint2> trails;
    NoorRHI::Buffer<std::uint32_t> emitterLights;
    bool visibleToCamera = false;
    std::vector<LightBounds> pendingBounds;
    std::uint32_t treeSetCount = 1;
    NoorRHI::Buffer<NoorRHI::uint2> emitterRanges;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> emitterPrograms;
    std::vector<std::uint32_t> instanceLights;
    std::uint32_t count = 0;
    std::uint32_t sphereCount = 0;
    std::uint64_t layout = 0;
    std::uint64_t trees = 0;
};

}
