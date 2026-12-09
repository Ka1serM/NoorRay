#include "NoorRay/Import/VdbFile.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

#include <tinyvdb_io.h>

namespace NoorRay::Import {

struct VdbFile::File {
    tvdb_file_t file{};
    bool opened = false;

    ~File() {
        if (opened)
            tvdb_file_close(&file);
    }
};

VdbFile::VdbFile() = default;
VdbFile::VdbFile(VdbFile&&) noexcept = default;
VdbFile& VdbFile::operator=(VdbFile&&) noexcept = default;
VdbFile::~VdbFile() = default;

namespace {

//! From OpenVDB index space to its world, which is the object space of a Blender volume.
Core::Transform indexToWorld(const tvdb_transform_t& transform) {
    Core::Transform result;
    if (transform.type == TVDB_TRANSFORM_AFFINE) {
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 4; ++column)
                result.rows[row][column] = static_cast<float>(transform.matrix[row][column]);
        return result;
    }
    const bool translates = transform.type == TVDB_TRANSFORM_UNIFORM_SCALE_TRANSLATE || transform.type == TVDB_TRANSFORM_SCALE_TRANSLATE
                            || transform.type == TVDB_TRANSFORM_TRANSLATION;
    for (int axis = 0; axis < 3; ++axis) {
        result.rows[axis][axis] = static_cast<float>(transform.scale_values[axis]);
        result.rows[axis][3] = translates ? static_cast<float>(transform.translation[axis]) : 0.0f;
    }
    return result;
}

float finite(const float value) {
    return std::isfinite(value) ? value : 0.0f;
}

//! The channels of a value type that renders: one for a number, a boolean or a mask, three for a vector; 0 for others.
std::uint32_t channelsOf(const tvdb_value_type_t type) {
    switch (type) {
    case TVDB_VALUE_BOOL:
    case TVDB_VALUE_INT32:
    case TVDB_VALUE_INT64:
    case TVDB_VALUE_FLOAT:
    case TVDB_VALUE_DOUBLE:
    case TVDB_VALUE_HALF:
        return 1;
    case TVDB_VALUE_VEC3I:
    case TVDB_VALUE_VEC3F:
    case TVDB_VALUE_VEC3D:
        return 3;
    default:
        return 0;
    }
}

template <class Value>
float component(const std::byte* bytes, const std::size_t index) {
    Value read{};
    std::memcpy(&read, bytes + index * sizeof(Value), sizeof(Value));
    return finite(static_cast<float>(read));
}

//! A value as TinyVDB holds it in a node buffer, as floats; a grid saved as half precision is already float there.
Core::float3 bufferValue(const std::byte* bytes, const tvdb_value_type_t type) {
    switch (type) {
    case TVDB_VALUE_BOOL:
        return {std::to_integer<std::uint8_t>(bytes[0]) != 0 ? 1.0f : 0.0f, 0.0f, 0.0f};
    case TVDB_VALUE_INT32:
        return {component<std::int32_t>(bytes, 0), 0.0f, 0.0f};
    case TVDB_VALUE_INT64:
        return {component<std::int64_t>(bytes, 0), 0.0f, 0.0f};
    case TVDB_VALUE_FLOAT:
        return {component<float>(bytes, 0), 0.0f, 0.0f};
    case TVDB_VALUE_DOUBLE:
        return {component<double>(bytes, 0), 0.0f, 0.0f};
    case TVDB_VALUE_VEC3I:
        return {component<std::int32_t>(bytes, 0), component<std::int32_t>(bytes, 1), component<std::int32_t>(bytes, 2)};
    case TVDB_VALUE_VEC3F:
        return {component<float>(bytes, 0), component<float>(bytes, 1), component<float>(bytes, 2)};
    case TVDB_VALUE_VEC3D:
        return {component<double>(bytes, 0), component<double>(bytes, 1), component<double>(bytes, 2)};
    default:
        return {};
    }
}

//! A root tile value, which TinyVDB reads into its value union and promotes from half to float.
Core::float3 tileValue(const tvdb_value_t& value) {
    switch (value.type) {
    case TVDB_VALUE_BOOL:
        return {value.u.b ? 1.0f : 0.0f, 0.0f, 0.0f};
    case TVDB_VALUE_INT32:
        return {float(value.u.i32), 0.0f, 0.0f};
    case TVDB_VALUE_INT64:
        return {float(value.u.i64), 0.0f, 0.0f};
    case TVDB_VALUE_FLOAT:
        return {finite(value.u.f), 0.0f, 0.0f};
    case TVDB_VALUE_DOUBLE:
        return {finite(float(value.u.d)), 0.0f, 0.0f};
    case TVDB_VALUE_VEC3I:
        return {float(value.u.vec3i[0]), float(value.u.vec3i[1]), float(value.u.vec3i[2])};
    case TVDB_VALUE_VEC3F:
        return {finite(value.u.vec3f[0]), finite(value.u.vec3f[1]), finite(value.u.vec3f[2])};
    case TVDB_VALUE_VEC3D:
        return {finite(float(value.u.vec3d[0])), finite(float(value.u.vec3d[1])), finite(float(value.u.vec3d[2]))};
    default:
        return {};
    }
}

float largest(const Core::float3 value, const std::uint32_t channels) {
    return channels == 1 ? value.x : std::max({value.x, value.y, value.z});
}

}

std::expected<void, Core::Error> VdbFile::open(const std::filesystem::path& path) {
    auto opened = std::make_unique<File>();
    tvdb_error_t error{};
    const std::u8string text = path.u8string();
    if (tvdb_file_open(&opened->file, reinterpret_cast<const char*>(text.c_str()), nullptr, &error) != TVDB_OK)
        return Core::fail(Core::ErrorCode::InvalidFile, std::format("the volume file '{}' does not open: {}", path.string(), error.message));
    opened->opened = true;
    file = std::move(opened);
    return {};
}

std::vector<std::string> VdbFile::getGridNames() const {
    std::vector<std::string> names;
    if (!file)
        return names;
    for (std::size_t index = 0; index < tvdb_grid_count(&file->file); ++index)
        names.emplace_back(tvdb_grid_name(&file->file, index));
    return names;
}

std::expected<std::optional<Scene::SparseGrid>, Core::Error> VdbFile::readGrid(const std::string& name, const std::uint64_t hash) {
    if (!file)
        return std::nullopt;
    tvdb_file_t& vdb = file->file;
    const auto find = [&](const std::string& wanted) -> std::size_t {
        for (std::size_t index = 0; index < tvdb_grid_count(&vdb); ++index)
            if (wanted == tvdb_grid_name(&vdb, index))
                return index;
        return SIZE_MAX;
    };
    const std::size_t index = find(name);
    if (index == SIZE_MAX)
        return std::nullopt;
    tvdb_error_t error{};
    if (tvdb_read_grid(&vdb, index, &error) != TVDB_OK)
        return Core::fail(Core::ErrorCode::InvalidFile, std::format("the volume grid '{}' does not read: {}", name, error.message));
    //! An instance has the transform of its own and the tree of its parent.
    const tvdb_grid_t& placed = vdb.grids[index];
    std::size_t source = index;
    if (placed.descriptor.instance_parent_name && placed.descriptor.instance_parent_name[0] != '\0') {
        source = SIZE_MAX;
        for (std::size_t other = 0; other < tvdb_grid_count(&vdb); ++other)
            if (vdb.grids[other].descriptor.unique_name && std::strcmp(vdb.grids[other].descriptor.unique_name, placed.descriptor.instance_parent_name) == 0)
                source = other;
        if (source == SIZE_MAX || tvdb_read_grid(&vdb, source, &error) != TVDB_OK)
            return Core::fail(Core::ErrorCode::InvalidFile, std::format("the volume grid '{}' is an instance of a grid that does not read", name));
    }
    const tvdb_tree_t& tree = vdb.grids[source].tree;
    const int levels = tree.layout.num_levels;
    const tvdb_value_type_t type = tree.layout.levels[0].value_type;
    const std::uint32_t channels = channelsOf(type);
    if (channels == 0 || tree.is_point_data_grid || tree.is_point_index_grid)
        return Core::fail(Core::ErrorCode::Unsupported,
                          std::format("the volume grid '{}' is of '{}', which holds no values that render", name, tvdb_grid_type_name(&vdb, source)));
    if (levels < 2 || tree.layout.levels[levels - 1].log2dim != 3)
        return Core::fail(Core::ErrorCode::Unsupported, std::format("the volume grid '{}' does not have leaves of 8^3 voxels", name));
    const std::size_t valueSize = tvdb_value_type_size(type);
    //! The side of a child of a node of each level, as a power of two: a root tile spans all levels below it.
    std::vector<int> childLog2(levels, 0);
    for (int level = levels - 2; level >= 0; --level)
        childLog2[level] = childLog2[level + 1] + tree.layout.levels[level + 1].log2dim;

    //! The reader leaves the origins of the nodes out: the root lists those of its children, and a node has its children in the order of its child mask.
    std::vector<Scene::GridCoord> origins(tree.num_nodes);
    std::vector<int> nodeLevels(tree.num_nodes, -1);
    std::vector<std::size_t> pending;
    for (std::size_t node = 0; node < tree.num_nodes; ++node) {
        if (tree.nodes[node].type != TVDB_NODE_ROOT)
            continue;
        nodeLevels[node] = 0;
        const tvdb_root_node_t& root = tree.nodes[node].u.root;
        for (std::uint32_t child = 0; child < root.num_children; ++child) {
            const std::size_t index = root.child_indices[child];
            if (index >= tree.num_nodes || nodeLevels[index] >= 0)
                continue;
            origins[index] = {root.child_origins[child * 3], root.child_origins[child * 3 + 1], root.child_origins[child * 3 + 2]};
            nodeLevels[index] = 1;
            pending.push_back(index);
        }
    }
    while (!pending.empty()) {
        const std::size_t node = pending.back();
        pending.pop_back();
        if (tree.nodes[node].type != TVDB_NODE_INTERNAL || nodeLevels[node] >= levels - 1)
            continue;
        const tvdb_internal_node_t& internal = tree.nodes[node].u.internal;
        const int log2 = internal.child_mask.log2dim;
        const int mask = (1 << log2) - 1;
        const int shift = childLog2[nodeLevels[node]];
        std::size_t child = 0;
        for (std::int32_t position = 0; position < internal.child_mask.bitsize && child < internal.num_children; ++position) {
            if (!tvdb_nodemask_is_on(&internal.child_mask, position))
                continue;
            const std::size_t index = internal.child_indices[child++];
            if (index >= tree.num_nodes || nodeLevels[index] >= 0)
                continue;
            const Scene::GridCoord& origin = origins[node];
            origins[index] = {origin.x + ((position >> (2 * log2)) << shift), origin.y + (((position >> log2) & mask) << shift),
                              origin.z + ((position & mask) << shift)};
            nodeLevels[index] = nodeLevels[node] + 1;
            pending.push_back(index);
        }
    }

    Scene::SparseGrid grid;
    grid.name = name;
    grid.indexToObject = indexToWorld(placed.transform);
    grid.hash = hash;
    grid.channels = channels;
    std::size_t leafCount = 0;
    for (std::size_t node = 0; node < tree.num_nodes; ++node)
        leafCount += tree.nodes[node].type == TVDB_NODE_LEAF && nodeLevels[node] >= 0;
    grid.leaves.reserve(leafCount);
    std::vector<std::byte> values(leafCount * 512 * channels * sizeof(float));
    float maximum = 0.0f;
    const auto addTile = [&](const Scene::GridCoord origin, const int log2Side, const Core::float3 value) {
        if (value.x == 0.0f && value.y == 0.0f && value.z == 0.0f)
            return;
        grid.tiles.push_back({origin, 1u << log2Side, value});
        maximum = std::max(maximum, largest(value, channels));
    };
    for (std::size_t node = 0; node < tree.num_nodes; ++node) {
        const tvdb_tree_node_t& item = tree.nodes[node];
        const Scene::GridCoord origin = origins[node];
        //! A node that the root does not reach is not part of the grid.
        if (nodeLevels[node] < 0)
            continue;
        if (item.type == TVDB_NODE_LEAF) {
            const tvdb_leaf_node_t& leaf = item.u.leaf;
            if (leaf.num_voxels != 512 || leaf.data_size < 512 * valueSize)
                return Core::fail(Core::ErrorCode::InvalidFile, std::format("the volume grid '{}' has a leaf without its values", name));
            auto* destination = reinterpret_cast<float*>(values.data()) + grid.leaves.size() * 512 * channels;
            const auto* bytes = reinterpret_cast<const std::byte*>(leaf.data);
            //! The values have to become one float array for the device in any case, so the largest comes with the copy.
            for (std::size_t voxel = 0; voxel < 512; ++voxel) {
                const Core::float3 value = bufferValue(bytes + voxel * valueSize, type);
                std::memcpy(destination + voxel * channels, &value, channels * sizeof(float));
                maximum = std::max(maximum, largest(value, channels));
            }
            grid.leaves.push_back(origin);
            continue;
        }
        if (item.type == TVDB_NODE_ROOT) {
            const tvdb_root_node_t& root = item.u.root;
            for (std::uint32_t tile = 0; tile < root.num_tiles; ++tile)
                if (root.tile_active[tile])
                    addTile({root.tile_origins[tile * 3], root.tile_origins[tile * 3 + 1], root.tile_origins[tile * 3 + 2]}, childLog2[0],
                            tileValue(root.tile_values[tile]));
            continue;
        }
        //! An active value of an internal node without a child is a tile of the size of a child.
        const tvdb_internal_node_t& internal = item.u.internal;
        const int log2 = internal.value_mask.log2dim;
        const int level = std::clamp(nodeLevels[node], 0, levels - 1);
        if (!internal.values || internal.values_size < (std::size_t{1} << (3 * log2)) * valueSize)
            continue;
        for (std::int32_t position = 0; position < internal.value_mask.bitsize; ++position) {
            if (!tvdb_nodemask_is_on(&internal.value_mask, position) || tvdb_nodemask_is_on(&internal.child_mask, position))
                continue;
            const int mask = (1 << log2) - 1;
            const Scene::GridCoord local{position >> (2 * log2), (position >> log2) & mask, position & mask};
            const int shift = childLog2[level];
            addTile({origin.x + (local.x << shift), origin.y + (local.y << shift), origin.z + (local.z << shift)}, shift,
                    bufferValue(reinterpret_cast<const std::byte*>(internal.values) + position * valueSize, type));
        }
    }
    grid.values = std::move(values);
    grid.maximum = maximum;
    if (grid.leaves.empty() && grid.tiles.empty())
        return std::nullopt;
    return grid;
}

}
