#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "NoorRay/Core/Math.h"
#include "NoorRay/Scene/Material.h"
#include "NoorRay/Scene/SparseGrid.h"

namespace NoorRay::Scene {

//! Sparse is a volume of grids that the device builds into bricks of a 3D atlas.
enum class VolumeKind : std::uint8_t { Homogeneous, Grid, Sparse };

inline constexpr std::uint32_t noVolumeGrid = UINT32_MAX;

//! The ramp spans 0 to the grid's largest value; with perChannel each vector channel goes through its ramp channel, as a colour grid through a tint.
struct VolumeField {
    Core::float3 value{1.0f, 1.0f, 1.0f};
    std::uint32_t grid = noVolumeGrid;
    std::uint32_t first = 0;
    std::uint32_t count = 0;
    Core::float3 weights{1.0f, 0.0f, 0.0f};
    std::uint32_t perChannel = 0;

    bool isConstant() const { return count == 0; }
    bool operator==(const VolumeField&) const = default;
};

//! The blackbody colour and Stefan-Boltzmann power are at temperature times temperatureGrid; blackbody is below zero without one.
struct VolumeEmission {
    VolumeField color;
    VolumeField strength;
    VolumeField temperature;
    VolumeField temperatureGrid;
    float blackbody = -1.0f;

    bool operator==(const VolumeEmission&) const = default;
};

//! Coefficients are per metre in linear RGB. A grid stores half densities in x-fastest order inside the bounds.
struct Volume {
    std::string name;
    VolumeKind kind = VolumeKind::Homogeneous;
    Core::Transform transform;
    Core::Bounds bounds{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
    Core::float3 absorption{0.1f, 0.1f, 0.1f};
    Core::float3 scattering{0.5f, 0.5f, 0.5f};
    Core::float3 emission;
    //! The emission per metre that does not depend on the density.
    Core::float3 emissionRate;
    float anisotropy = 0.0f;
    //! The Draine alpha of the phase function of Cycles; 0 gives Henyey-Greenstein.
    float draineAlpha = 0.0f;
    float densityScale = 1.0f;
    Core::uint3 resolution;
    std::vector<std::uint16_t> density;
    //! The emission per metre of the voxels of resolution as RGB9E5, for a fire; empty for none.
    std::vector<std::uint32_t> emissionGrid;
    //! The share of each cell that the volume fills as halves, over the bounds, for a volume that is not a box; empty for a box.
    Core::uint3 maskResolution;
    std::vector<std::uint16_t> mask;
    //! A density node graph of a Grid volume: the device bakes its emission red at the voxel centres of resolution in place of density.
    std::shared_ptr<const Materials::Graph> densityGraph;
    std::vector<Core::float4> densityParameters;
    std::vector<MaterialTexture> densityTextures;
    //! The transform and bounds are in the index space of the first grid; a cell below clipping without emission is empty.
    std::vector<std::shared_ptr<const SparseGrid>> grids;
    std::vector<Core::float3> fieldValues;
    VolumeField densityField;
    VolumeField densityFactor;
    //! Scattering is per metre at colour 1 and absorption at colour 0, as Cycles; a constant colour is in the coefficients already and ignored here.
    VolumeField albedo;
    std::vector<VolumeEmission> emissionFields;
    float clipping = 0.0f;
    bool fullPrecision = false;
    //! The light set whose lights scatter in the volume.
    std::uint32_t lightSet = 0;
};

}
