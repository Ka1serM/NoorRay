#pragma once

#include <array>
#include <span>
#include <string_view>

#include "DiffRenderer/Methods/DirectVolume/DirectVolume.h"
#include "DiffRenderer/Methods/GaussianSplatting/GaussianSplatting.h"
#ifdef NOORRAY_GAUSSIAN_TRACING
#include "DiffRenderer/Methods/GaussianTracing/GaussianTracing.h"
#endif
#include "DiffRenderer/Methods/Mesh/MeshRasterization.h"
#include "DiffRenderer/Methods/Method.h"
#include "DiffRenderer/Methods/PathTraced/PathTracedMesh.h"
#include "DiffRenderer/Methods/SdfGrid/SdfGrid.h"
#include "DiffRenderer/Methods/SparseVoxels/SparseVoxels.h"
#include "DiffRenderer/Methods/VoxelGrid/VoxelGrid.h"

namespace DiffRenderer::Methods {

//! Owns one instance of every method; a method holds GPU resources only after its open.
class Catalog {
public:
    Catalog() = default;
    Catalog(const Catalog&) = delete;
    Catalog& operator=(const Catalog&) = delete;

    //! The benchmarked methods, one per algorithm; the CLI, the plugin and "all" list only these.
    std::span<Method* const> getAll() const { return all; }
    //! Finds a benchmarked or hidden method by id; hidden ones stay reachable for tests and explicit runs.
    Method* find(std::string_view id) const;
    const SdfGrid& getSdfGrid() const { return sdfGrid; }
    const MeshRasterization& getMeshRasterization() const { return meshRasterization; }
    const PathTracedMesh& getPathTracedMesh() const { return pathTracedMesh; }

private:
    GaussianSplatting gaussianSplatting;
    GaussianSplatting refinedSplatting{SplattingVariant::Refined};
    GaussianSplatting fasterSplatting{SplattingVariant::Faster};
    SdfGrid sdfGrid;
    VoxelGrid voxelGrid;
    SparseVoxels sparseVoxels;
    MeshRasterization meshRasterization;
    PathTracedMesh pathTracedMesh;
    DirectVolume directVolume;
#ifdef NOORRAY_GAUSSIAN_TRACING
    GaussianTracing gaussianTracing;
#endif
    std::array<Method*, 5> all{&meshRasterization, &fasterSplatting, &pathTracedMesh, &sdfGrid, &sparseVoxels};
#ifdef NOORRAY_GAUSSIAN_TRACING
    std::array<Method*, 5> hidden{&gaussianSplatting, &refinedSplatting, &gaussianTracing, &voxelGrid, &directVolume};
#else
    std::array<Method*, 4> hidden{&gaussianSplatting, &refinedSplatting, &voxelGrid, &directVolume};
#endif
};

}
