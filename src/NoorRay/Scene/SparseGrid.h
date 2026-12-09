#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "NoorRay/Core/Math.h"
#include "NoorRay/Core/SharedBytes.h"

namespace NoorRay::Scene {

//! A voxel index of a grid.
struct GridCoord {
    std::int32_t x = 0;
    std::int32_t y = 0;
    std::int32_t z = 0;

    bool operator==(const GridCoord&) const = default;
};

//! side is a multiple of 8; a grid of one channel has its value in x.
struct GridTile {
    GridCoord origin;
    std::uint32_t side = 0;
    Core::float3 value;
};

//! The device turns the values into bricks and the host never loops over them; voxel (i, j, k) is centred at (i, j, k), as in OpenVDB.
struct SparseGrid {
    std::string name;
    Core::Transform indexToObject;
    //! A dense grid: denseSize voxels x fastest from the voxel at origin; leaves and tiles are empty.
    GridCoord origin;
    Core::uint3 denseSize;
    //! The origin of each leaf, whose 512 values are in the order of OpenVDB, x << 6 | y << 3 | z.
    std::vector<GridCoord> leaves;
    std::vector<GridTile> tiles;
    //! 32-bit floats, channels per voxel: the dense voxels or 512 per leaf.
    Core::SharedBytes values;
    std::uint32_t channels = 1;
    //! The largest value of any channel, which the volume fields scale their ramps by.
    float maximum = 0.0f;
    //! Names the values: the file, its time and the grid, or a hash of the values; equal hashes are equal grids.
    std::uint64_t hash = 0;

    bool isDense() const { return denseSize.x != 0; }
};

}
