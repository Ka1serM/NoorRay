#include "SparseVoxelOctree.slang"

typealias FillArguments = SparseVoxelLayout::FillArguments;
typealias TopologyArguments = SparseVoxelLayout::TopologyArguments;

static const uint keyAxisBits = maxLevels + 1;
static const uint keepChild = 8;

void fillValues(uint3 id) {
    const FillArguments arguments = rootArguments<FillArguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads)
        arguments.values[index] = arguments.value;
}

//! The grid point of a corner at the finest level, 17 bits per axis, as in the grid points of SVRaster.
void writeCornerKeys(uint3 id) {
    const TopologyArguments arguments = rootArguments<TopologyArguments>();
    const Voxels voxels = arguments.voxels;
    for (uint index = id.x; index < voxels.count * 8; index += arguments.threads) {
        const uint voxel = index / 8;
        const uint level = voxels.levels[voxel];
        const uint3 point = (getCell(voxels.paths[voxel], level) + getCornerOffset(index % 8)) << (maxLevels - level);
        const uint64_t key = (uint64_t(point.x) << (2 * keyAxisBits)) | (uint64_t(point.y) << keyAxisBits) | uint64_t(point.z);
        arguments.keys[index] = uint2(uint(key), uint(key >> 32));
        arguments.values[index] = index;
    }
}

void markUniqueKeys(uint3 id) {
    const TopologyArguments arguments = rootArguments<TopologyArguments>();
    for (uint index = id.x; index < arguments.count; index += arguments.threads)
        arguments.flags[index] = index == 0 || any(arguments.keys[index] != arguments.keys[index - 1]) ? 1u : 0u;
}

void countUniqueKeys() {
    const TopologyArguments arguments = rootArguments<TopologyArguments>();
    const uint last = arguments.count - 1;
    arguments.gridCount[0] = arguments.ranks[last] + arguments.flags[last];
}

//! Links the corners to their grid point and sets each grid point to the mean of its corner values, as index_reduce with mean in SVRaster.
void linkGridCorners(uint3 id) {
    const TopologyArguments arguments = rootArguments<TopologyArguments>();
    const Voxels voxels = arguments.voxels;
    for (uint index = id.x; index < arguments.count; index += arguments.threads) {
        const uint point = arguments.ranks[index] + arguments.flags[index] - 1;
        voxels.corners[arguments.values[index]] = point;
        if (arguments.flags[index] == 0)
            continue;
        float sum = 0.0;
        uint members = 0;
        for (uint member = index; member < arguments.count && (member == index || arguments.flags[member] == 0); ++member, ++members)
            sum += arguments.cornerValues[arguments.values[member]];
        voxels.densities[point] = sum / float(members);
    }
}

//! The corner values of the voxels after a change: a kept voxel keeps its values, and a child takes the trilinear value of its parent at each corner.
void gatherCornerValues(uint3 id) {
    const TopologyArguments arguments = rootArguments<TopologyArguments>();
    for (uint index = id.x; index < arguments.count * 8; index += arguments.threads) {
        const uint voxel = index / 8;
        const uint corner = index % 8;
        const uint source = arguments.sources[voxel];
        const uint child = arguments.children[voxel];
        if (child == keepChild) {
            arguments.cornerValues[index] = arguments.sourceDensities[arguments.sourceCorners[source * 8 + corner]];
            continue;
        }
        const uint different = child ^ corner;
        float sum = 0.0;
        uint members = 0;
        for (uint subset = 0; subset < 8; ++subset) {
            if ((subset & ~different) != 0)
                continue;
            sum += arguments.sourceDensities[arguments.sourceCorners[source * 8 + (child ^ subset)]];
            ++members;
        }
        arguments.cornerValues[index] = sum / float(members);
    }
}
