#include "NoorRay.Python/Blender/MeshReader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <numeric>
#include <ranges>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "NoorRay.Python/Blender/CyclesHash.h"
#include "NoorRay.Python/Blender/Parallel.h"
#include "NoorRay/Core/Hash.h"
#include "NoorRay/Import/MeshBuilder.h"
#include "NoorRay/Scene/MeshTopology.h"

namespace NoorRay::Python {

namespace {

static_assert(sizeof(Core::float3) == 3 * sizeof(float) && sizeof(Core::float2) == 2 * sizeof(float));

struct AttributeField {
    std::string_view type;
    const char* field;
    std::uint8_t components;
    bool integer;
};

constexpr AttributeField attributeFields[] = {
    {"FLOAT", "value", 1, false},  {"INT", "value", 1, true},  {"FLOAT_VECTOR", "vector", 3, false}, {"FLOAT2", "vector", 2, false},
    {"BOOLEAN", "value", 1, true}, {"INT8", "value", 1, true}, {"FLOAT_COLOR", "color", 4, false},   {"BYTE_COLOR", "color", 4, false},
};

//! Large blocks that scratch arrays hand back, as Blender's allocator returns large blocks to the system and a new block faults in each of its pages.
class BlockPool {
public:
    struct Block {
        std::unique_ptr<std::byte[]> bytes;
        std::size_t capacity = 0;
    };

    //! A pooled block of at least size bytes and at most twice that, else a new block.
    Block take(const std::size_t size) {
        if (size >= pooledSize) {
            const std::scoped_lock lock(mutex);
            const auto fits = [&](const Block& block) { return block.capacity >= size && block.capacity / 2 <= size; };
            auto best = blocks.end();
            for (auto block = blocks.begin(); block != blocks.end(); ++block)
                if (fits(*block) && (best == blocks.end() || block->capacity < best->capacity))
                    best = block;
            if (best != blocks.end()) {
                Block block = std::move(*best);
                blocks.erase(best);
                return block;
            }
        }
        return {std::make_unique_for_overwrite<std::byte[]>(size), size};
    }

    void give(Block block) {
        if (!block.bytes || block.capacity < pooledSize)
            return;
        const std::scoped_lock lock(mutex);
        blocks.push_back(std::move(block));
        if (blocks.size() > maximumBlocks)
            blocks.erase(std::ranges::min_element(blocks, {}, &Block::capacity));
    }

private:
    static constexpr std::size_t pooledSize = std::size_t(1) << 16;
    static constexpr std::size_t maximumBlocks = 32;
    std::mutex mutex;
    std::vector<Block> blocks;
};

BlockPool& blockPool() {
    static BlockPool pool;
    return pool;
}

//! An array that leaves its elements uninitialised, in a block of the pool.
template <class T>
    requires std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>
class Scratch {
public:
    explicit Scratch(const std::size_t count = 0) : block(blockPool().take(count * sizeof(T))), count(count) {}
    Scratch(Scratch&& other) noexcept : block(std::exchange(other.block, {})), count(std::exchange(other.count, 0)) {}
    Scratch& operator=(Scratch&& other) noexcept {
        if (this != &other) {
            blockPool().give(std::exchange(block, std::exchange(other.block, {})));
            count = std::exchange(other.count, 0);
        }
        return *this;
    }
    ~Scratch() { blockPool().give(std::move(block)); }

    T& operator[](const std::size_t index) { return begin()[index]; }
    const T& operator[](const std::size_t index) const { return begin()[index]; }
    std::size_t size() const { return count; }
    T* begin() const { return reinterpret_cast<T*>(block.bytes.get()); }
    T* end() const { return begin() + count; }
    std::span<T> span() const { return {begin(), count}; }

private:
    BlockPool::Block block;
    std::size_t count;
};

//! The values of a Blender collection in place when contiguous and aligned, else copied by foreach_get; a view holds until the next Python call.
template <class T>
std::span<const T> collectionValues(Reader& reader, const Object& data, const char* field, const std::size_t elementCount, const std::size_t components,
                                    Scratch<T>& copy) {
    const std::span<const std::byte> bytes = reader.elements(data, elementCount, components * sizeof(T));
    if (!bytes.empty() && reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(T) == 0)
        return {reinterpret_cast<const T*>(bytes.data()), elementCount * components};
    copy = Scratch<T>(elementCount * components);
    reader.foreachGet(data, field, copy.span());
    return copy.span();
}

//! Reads the values of a Blender collection into destination, in place when they are contiguous and aligned, else with foreach_get.
template <class T>
void readCollection(Reader& reader, const Object& data, const char* field, const std::size_t components, const std::span<T> destination) {
    const std::size_t elementCount = destination.size() / components;
    const std::span<const std::byte> bytes = reader.elements(data, elementCount, components * sizeof(T));
    if (!bytes.empty() && reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(T) == 0)
        std::memcpy(destination.data(), bytes.data(), bytes.size());
    else
        reader.foreachGet(data, field, destination);
}

std::span<float> floats(std::vector<Core::float3>& values) {
    return {reinterpret_cast<float*>(values.data()), values.size() * 3};
}

template <class T>
std::span<float> floats(const Scratch<T>& values) {
    return {reinterpret_cast<float*>(values.begin()), values.size() * sizeof(T) / sizeof(float)};
}

//! The items per chunk of the tangent loops, which take tens of nanoseconds per item.
constexpr std::size_t tangentGrain = 4096;

//! The bits of MeshBuilder::computeTangents in the corner domain for the triangle corners whose Blender corners triangleCorners gives, by vertex in parallel.
std::vector<std::uint32_t> cornerTangents(const std::span<const Core::float3> positions, const std::span<const std::uint32_t> triangleCorners,
                                          const std::span<const std::int32_t> cornerVertices, const std::span<const Core::float3> normals,
                                          const Scene::NormalSource normalSource, const std::span<const Core::float2> uvs) {
    const bool vertexNormals = normalSource == Scene::NormalSource::Vertex;
    const bool cornerNormals = normalSource == Scene::NormalSource::Stored;
    const std::size_t corners = triangleCorners.size() - triangleCorners.size() % 3;
    const std::size_t vertexCount = positions.size();
    const auto vertexOf = [&](const std::size_t corner) { return std::uint32_t(cornerVertices[triangleCorners[corner]]); };
    const auto normalOf = [&](const std::size_t corner) {
        if (vertexNormals)
            return normals[vertexOf(corner)];
        if (cornerNormals)
            return normals[triangleCorners[corner]];
        const std::size_t first = corner - corner % 3;
        return Core::normalize(
            Core::cross(positions[vertexOf(first + 1)] - positions[vertexOf(first)], positions[vertexOf(first + 2)] - positions[vertexOf(first)]));
    };
    //! The corners of each vertex in ascending order.
    Scratch<std::uint32_t> starts(vertexCount + 1);
    std::ranges::fill(starts.span(), 0u);
    for (std::size_t corner = 0; corner < corners; ++corner)
        ++starts[vertexOf(corner) + 1];
    std::partial_sum(starts.begin(), starts.end(), starts.begin());
    Scratch<std::uint32_t> members(corners);
    Scratch<std::uint32_t> next(vertexCount);
    std::copy(starts.begin(), starts.end() - 1, next.begin());
    for (std::size_t corner = 0; corner < corners; ++corner)
        members[next[vertexOf(corner)]++] = std::uint32_t(corner);
    Scratch<std::uint32_t> packedNormals(corners);
    const std::size_t triangles = corners / 3;
    Scratch<Core::float3> triangleTangents(triangles);
    Scratch<Core::float3> triangleBitangents(triangles);
    Scratch<std::uint8_t> valid(triangles);
    parallelFor(triangles, tangentGrain, [&](std::size_t, const std::size_t begin, const std::size_t end) {
        for (std::size_t index = begin; index < end; ++index) {
            const std::size_t triangle = index * 3;
            for (std::size_t corner = triangle; corner < triangle + 3; ++corner)
                packedNormals[corner] = Core::packOctahedral(normalOf(corner));
            const Core::float3 edge1 = positions[vertexOf(triangle + 1)] - positions[vertexOf(triangle)];
            const Core::float3 edge2 = positions[vertexOf(triangle + 2)] - positions[vertexOf(triangle)];
            const Core::float2 uv = uvs[triangleCorners[triangle]];
            const Core::float2 delta1 = uvs[triangleCorners[triangle + 1]] - uv;
            const Core::float2 delta2 = uvs[triangleCorners[triangle + 2]] - uv;
            const float determinant = delta1.x * delta2.y - delta2.x * delta1.y;
            valid[index] = std::abs(determinant) < 1e-12f ? 0 : 1;
            if (!valid[index])
                continue;
            const float inverse = 1.0f / determinant;
            triangleTangents[index] = (edge1 * delta2.y - edge2 * delta1.y) * inverse;
            triangleBitangents[index] = (edge2 * delta1.x - edge1 * delta2.x) * inverse;
        }
    });
    const auto sameKey = [&](const std::uint32_t a, const std::uint32_t b) {
        const Core::float2 first = uvs[triangleCorners[a]];
        const Core::float2 second = uvs[triangleCorners[b]];
        return packedNormals[a] == packedNormals[b] && std::bit_cast<std::uint32_t>(first.x) == std::bit_cast<std::uint32_t>(second.x)
               && std::bit_cast<std::uint32_t>(first.y) == std::bit_cast<std::uint32_t>(second.y);
    };
    Scratch<std::uint32_t> groups(corners);
    Scratch<Core::float3> tangents(corners);
    Scratch<Core::float3> bitangents(corners);
    std::ranges::fill(tangents.span(), Core::float3{});
    std::ranges::fill(bitangents.span(), Core::float3{});
    parallelFor(vertexCount, tangentGrain, [&](std::size_t, const std::size_t begin, const std::size_t end) {
        for (std::size_t vertex = begin; vertex < end; ++vertex) {
            const std::uint32_t first = starts[vertex];
            const std::uint32_t last = starts[vertex + 1];
            for (std::uint32_t member = first; member < last; ++member) {
                const std::uint32_t corner = members[member];
                std::uint32_t group = corner;
                for (std::uint32_t earlier = first; earlier < member; ++earlier)
                    if (const std::uint32_t leader = members[earlier]; groups[leader] == leader && sameKey(leader, corner)) {
                        group = leader;
                        break;
                    }
                groups[corner] = group;
                if (valid[corner / 3]) {
                    tangents[group] += triangleTangents[corner / 3];
                    bitangents[group] += triangleBitangents[corner / 3];
                }
            }
        }
    });
    std::vector<std::uint32_t> result(corners);
    parallelFor(corners, tangentGrain, [&](std::size_t, const std::size_t begin, const std::size_t end) {
        for (std::size_t corner = begin; corner < end; ++corner) {
            const std::uint32_t group = groups[corner];
            const Core::float3 normal = normalOf(corner);
            Core::float3 tangent = tangents[group] - normal * Core::dot(normal, tangents[group]);
            if (Core::dot(tangent, tangent) < 1e-20f) {
                const Core::float3 axis = std::abs(normal.x) < 0.9f ? Core::float3{1.0f, 0.0f, 0.0f} : Core::float3{0.0f, 1.0f, 0.0f};
                tangent = Core::cross(axis, normal);
            }
            tangent = Core::normalize(tangent);
            const float sign = Core::dot(Core::cross(normal, tangent), bitangents[group]) < 0.0f ? -1.0f : 1.0f;
            result[corner] = Core::packTangent({tangent.x, tangent.y, tangent.z}, sign);
        }
    });
    return result;
}

//! Geometry nodes on several threads can round the last bit of a UV otherwise in each evaluation, which is no change of the map.
bool hasSameUvs(const std::span<const Core::float2> values, const std::span<const Core::float2> kept) {
    if (values.size() != kept.size())
        return false;
    const auto near = [](const float a, const float b) { return std::abs(a - b) <= 1e-6f * std::max(1.0f, std::abs(b)); };
    for (std::size_t corner = 0; corner < values.size(); ++corner)
        if (!near(values[corner].x, kept[corner].x) || !near(values[corner].y, kept[corner].y))
            return false;
    return true;
}

//! Blender splits a quad along its 1-3 diagonal when the 0-2 diagonal folds it over.
bool isQuadFlipped(const Core::float3 v0, const Core::float3 v1, const Core::float3 v2, const Core::float3 v3) {
    const Core::float3 d02 = v2 - v0;
    return Core::dot(Core::cross(v1 - v0, d02), Core::cross(v3 - v0, d02)) > 0.0f;
}

Scene::NormalSource toNormalSource(const std::string_view domain) {
    if (domain == "POINT")
        return Scene::NormalSource::Vertex;
    if (domain == "FACE")
        return Scene::NormalSource::Face;
    return Scene::NormalSource::Stored;
}

}

//! Cycles' attr_create_random_per_island and attr_create_pointiness, as a value per vertex.
std::vector<float> MeshReader::derivedValues(const Object& mesh, const std::string& stream, const std::span<const Core::float3> positions) {
    const std::size_t count = positions.size();
    const Object edges = reader.get(mesh, "edges");
    std::vector<std::array<std::uint32_t, 2>> pairs(reader.size(edges));
    reader.foreachGet(edges, "vertices", std::span(pairs.empty() ? nullptr : pairs.front().data(), pairs.size() * 2));
    std::vector<float> values(count, 0.0f);
    if (reader.failed())
        return values;
    if (stream == Materials::islandStream) {
        std::vector<std::uint32_t> parents(count);
        std::vector<std::uint32_t> ranks(count, 0);
        std::iota(parents.begin(), parents.end(), 0u);
        const auto find = [&](std::uint32_t vertex) {
            while (parents[vertex] != vertex)
                vertex = parents[vertex] = parents[parents[vertex]];
            return vertex;
        };
        for (const auto& [from, to] : pairs) {
            std::uint32_t first = find(from);
            std::uint32_t second = find(to);
            if (first == second)
                continue;
            if (ranks[first] < ranks[second])
                std::swap(first, second);
            parents[second] = first;
            ranks[first] += ranks[first] == ranks[second] ? 1u : 0u;
        }
        for (std::uint32_t vertex = 0; vertex < count; ++vertex)
            values[vertex] = CyclesHash::toFloat(CyclesHash::hash(find(vertex)));
        return values;
    }
    std::vector<std::uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0u);
    const auto key = [&](const std::uint32_t vertex) { return std::tuple(positions[vertex].x, positions[vertex].y, positions[vertex].z, vertex); };
    std::ranges::sort(order, {}, key);
    std::vector<std::uint32_t> unique(count);
    for (std::size_t i = 0; i < count; ++i)
        unique[order[i]] = i > 0 && positions[order[i]] == positions[order[i - 1]] ? unique[order[i - 1]] : order[i];
    for (auto& [from, to] : pairs) {
        from = unique[from];
        to = unique[to];
        if (to < from)
            std::swap(from, to);
    }
    std::ranges::sort(pairs);
    pairs.erase(std::ranges::unique(pairs).begin(), pairs.end());
    std::erase_if(pairs, [](const std::array<std::uint32_t, 2>& pair) { return pair[0] == pair[1]; });
    std::vector<Core::float3> normals(count);
    reader.foreachGet(reader.get(mesh, "vertex_normals"), "vector", floats(normals));
    std::vector<Core::float3> sums(count);
    std::vector<Core::float3> directions(count);
    std::vector<std::uint32_t> neighbours(count, 0);
    for (std::uint32_t vertex = 0; vertex < count; ++vertex)
        sums[unique[vertex]] = sums[unique[vertex]] + normals[vertex];
    for (const auto& [from, to] : pairs) {
        const Core::float3 direction = Core::normalize(positions[to] - positions[from]);
        directions[from] = directions[from] + direction;
        directions[to] = directions[to] - direction;
        ++neighbours[from];
        ++neighbours[to];
    }
    std::vector<float> raw(count, 0.0f);
    for (std::uint32_t vertex = 0; vertex < count; ++vertex)
        if (neighbours[vertex] > 0)
            raw[vertex] =
                std::acos(std::clamp(Core::dot(Core::normalize(sums[vertex]), directions[vertex] / float(neighbours[vertex])), -1.0f, 1.0f)) / Core::pi;
    std::vector<float> blurred = raw;
    for (const auto& [from, to] : pairs) {
        blurred[from] += raw[to];
        blurred[to] += raw[from];
    }
    for (std::uint32_t vertex = 0; vertex < count; ++vertex)
        values[vertex] = blurred[unique[vertex]] / float(neighbours[unique[vertex]] + 1);
    return values;
}

std::vector<float>& MeshReader::groupWeights(const Object& mesh, const Object& owner, const std::string& name, const std::size_t vertexCount,
                                             GroupWeights& groups) {
    const auto [found, inserted] = groups.try_emplace(name);
    if (!inserted || !owner || reader.failed())
        return found->second;
    const Object group = reader.findItem(reader.get(owner, "vertex_groups"), name);
    if (!group)
        return found->second;
    const int index = reader.integer(group, "index");
    std::vector<float> weights(vertexCount, 0.0f);
    std::size_t vertex = 0;
    reader.forEach(reader.get(mesh, "vertices"), [&](const Object& item) {
        reader.forEach(reader.get(item, "groups"), [&](const Object& element) {
            if (reader.integer(element, "group") == index)
                weights[vertex] = reader.number(element, "weight");
        });
        ++vertex;
    });
    if (!reader.failed() && vertex == vertexCount)
        found->second = std::move(weights);
    return found->second;
}

std::vector<Core::float2> MeshReader::cornerStream(const Object& mesh, const Object& owner, GroupWeights& groups, const Object& attributes,
                                                   const Materials::UvStream& stream, const std::size_t faceCount,
                                                   const std::span<const std::uint32_t> faceStarts, const std::span<const std::int32_t> cornerVertices,
                                                   StreamSource& source, const StreamSource* const kept) {
    source = {};
    const Object attribute = reader.findItem(attributes, stream.name);
    if (!attribute) {
        const std::vector<float>& weights = groupWeights(mesh, owner, stream.name, reader.size(reader.get(mesh, "vertices")), groups);
        if (weights.empty() || stream.part == Materials::UvPart::High)
            return {};
        std::vector<Core::float2> result(cornerVertices.size());
        for (std::size_t corner = 0; corner < result.size(); ++corner) {
            const float weight = weights[std::size_t(cornerVertices[corner])];
            result[corner] = {weight, stream.part == Materials::UvPart::Mean ? 1.0f : weight};
        }
        return result;
    }
    const std::string type = reader.text(attribute, "data_type");
    const std::string domain = reader.text(attribute, "domain");
    const auto field = std::ranges::find(attributeFields, type, &AttributeField::type);
    if (field == std::end(attributeFields) || (domain != "POINT" && domain != "CORNER" && domain != "FACE"))
        return {};
    const std::size_t components = field->components;
    if (stream.part == Materials::UvPart::High && components < 3)
        return {};
    const Object data = reader.get(attribute, "data");
    const std::size_t elementCount = reader.size(data);
    Scratch<float> raw;
    std::span<const float> values;
    if (type == "BOOLEAN") {
        raw = Scratch<float>(elementCount * components);
        Scratch<bool> flags(raw.size());
        reader.foreachGet(data, field->field, flags.span());
        std::ranges::copy(flags.span(), raw.begin());
        values = raw.span();
    } else if (field->integer) {
        raw = Scratch<float>(elementCount * components);
        Scratch<std::int32_t> integers(raw.size());
        reader.foreachGet(data, field->field, integers.span());
        std::ranges::transform(integers.span(), raw.begin(), [](const std::int32_t value) { return float(value); });
        values = raw.span();
    } else {
        values = collectionValues(reader, data, field->field, elementCount, components, raw);
    }
    const std::size_t expected = domain == "FACE" ? faceCount : domain == "CORNER" ? cornerVertices.size() : elementCount;
    if (reader.failed() || values.size() != expected * components)
        return {};
    source = {domain, components, hashValues<float>(values)};
    if (kept && kept->domain == domain && kept->components == components && kept->hash == source.hash)
        return {};
    std::vector<Core::float2> result(cornerVertices.size());
    const auto pick = [&](const std::size_t element) -> Core::float2 {
        const float* value = &values[element * components];
        const float y = components > 1 ? value[1] : 0.0f;
        const float z = components > 2 ? value[2] : 0.0f;
        const float w = components > 3 ? value[3] : 1.0f;
        if (stream.part == Materials::UvPart::Mean)
            return {components == 1 ? value[0] : (value[0] + y + z) / 3.0f, w};
        if (stream.part == Materials::UvPart::High)
            return {z, w};
        return {value[0], components == 1 ? value[0] : y};
    };
    if (domain == "FACE")
        parallelFor(faceCount, [&](std::size_t, const std::size_t begin, const std::size_t end) {
            for (std::size_t face = begin; face < end; ++face) {
                const std::size_t last = face + 1 < faceCount ? faceStarts[face + 1] : cornerVertices.size();
                std::fill(result.begin() + std::ptrdiff_t(faceStarts[face]), result.begin() + std::ptrdiff_t(last), pick(face));
            }
        });
    else
        parallelFor(result.size(), [&](std::size_t, const std::size_t begin, const std::size_t end) {
            for (std::size_t corner = begin; corner < end; ++corner)
                result[corner] = pick(domain == "POINT" ? std::size_t(cornerVertices[corner]) : corner);
        });
    return result;
}

std::optional<std::uint64_t> MeshReader::sharpness(const Object& mesh, const Object& attributes, const std::size_t cornerCount, const std::size_t faceCount) {
    if (reader.findItem(attributes, "custom_normal") || reader.failed())
        return std::nullopt;
    const auto flags = [&](const char* name, const char* domain, const std::size_t count) {
        Scratch<bool> values;
        const Object attribute = reader.findItem(attributes, name);
        if (!attribute || reader.text(attribute, "domain") != domain || reader.text(attribute, "data_type") != "BOOLEAN")
            return values;
        const Object data = reader.get(attribute, "data");
        if (reader.size(data) != count)
            return values;
        values = Scratch<bool>(count);
        readCollection(reader, data, "value", 1, values.span());
        return values;
    };
    Scratch<std::uint8_t> result(cornerCount + faceCount);
    std::ranges::fill(result.span(), std::uint8_t(0));
    const std::size_t edgeCount = reader.size(reader.get(mesh, "edges"));
    if (const Scratch<bool> edges = flags("sharp_edge", "EDGE", edgeCount); edges.size() > 0) {
        Scratch<std::int32_t> cornerEdges(cornerCount);
        readCollection(reader, reader.get(reader.item(attributes, ".corner_edge"), "data"), "value", 1, cornerEdges.span());
        if (reader.failed())
            return std::nullopt;
        std::atomic<bool> valid = true;
        parallelFor(cornerCount, [&](std::size_t, const std::size_t begin, const std::size_t end) {
            for (std::size_t corner = begin; corner < end; ++corner) {
                const std::int32_t edge = cornerEdges[corner];
                if (edge < 0 || std::size_t(edge) >= edgeCount) {
                    valid.store(false, std::memory_order_relaxed);
                    return;
                }
                result[corner] = edges[std::size_t(edge)] ? 1 : 0;
            }
        });
        if (!valid)
            return std::nullopt;
    }
    if (const Scratch<bool> faces = flags("sharp_face", "FACE", faceCount); faces.size() > 0)
        for (std::size_t face = 0; face < faceCount; ++face)
            result[cornerCount + face] = faces[face] ? 1 : 0;
    if (reader.failed())
        return std::nullopt;
    return hashValues<std::uint8_t>(result.span());
}

Scene::Mesh MeshReader::read(const Object& mesh, const Object& owner, const std::string& name, const MeshRequest& request, MeshLayout& layout) {
    layout.reused = false;
    layout.unchanged = false;
    layout.changedUvs = 0;
    GroupWeights groups;
    layout.patches.clear();
    Scene::Mesh result;
    result.name = name;
    const Object attributes = reader.get(mesh, "attributes");
    const Object polygons = reader.get(mesh, "polygons");
    const std::size_t vertexCount = reader.size(reader.get(mesh, "vertices"));
    const std::size_t cornerCount = reader.size(reader.get(mesh, "loops"));
    const std::size_t faceCount = reader.size(polygons);
    if (reader.failed() || faceCount == 0)
        return result;

    std::vector<Core::float3> sourcePositions = std::move(layout.sparePositions);
    sourcePositions.resize(vertexCount);
    readCollection(reader, reader.get(reader.item(attributes, "position"), "data"), "vector", 3, floats(sourcePositions));
    Scratch<std::int32_t> cornerVertices(cornerCount);
    readCollection(reader, reader.get(reader.item(attributes, ".corner_vert"), "data"), "value", 1, cornerVertices.span());
    Scratch<std::uint32_t> faceStarts(faceCount);
    reader.foreachGet(polygons, "loop_start", faceStarts.span());
    Scratch<std::int32_t> faceSlots(faceCount);
    if (const Object slots = reader.findItem(attributes, "material_index"); slots && reader.text(slots, "domain") == "FACE")
        readCollection(reader, reader.get(slots, "data"), "value", 1, faceSlots.span());
    else
        std::ranges::fill(faceSlots.span(), 0);
    //! Cycles shades a flat face with its geometric normal, so face normals are not read.
    const Scene::NormalSource normalSource = toNormalSource(reader.text(mesh, "normals_domain"));
    const bool vertexNormals = normalSource == Scene::NormalSource::Vertex;
    const bool cornerNormals = normalSource == Scene::NormalSource::Stored;
    if (reader.failed())
        return result;
    const auto faceEnd = [&](const std::size_t face) { return face + 1 < faceCount ? std::size_t(faceStarts[face + 1]) : cornerCount; };
    std::vector<std::uint8_t> badChunks(chunkCount(cornerCount), 0);
    parallelFor(cornerCount, [&](const std::size_t chunk, const std::size_t begin, const std::size_t end) {
        for (std::size_t corner = begin; corner < end; ++corner)
            if (cornerVertices[corner] < 0 || std::size_t(cornerVertices[corner]) >= vertexCount) {
                badChunks[chunk] = 1;
                return;
            }
    });
    if (std::ranges::find(badChunks, 1) != badChunks.end()) {
        reader.fail(std::format("mesh '{}' has a corner with no vertex", name));
        return result;
    }
    const std::uint64_t topologyHash = Core::combineHash(hashValues<std::int32_t>(cornerVertices.span()), hashValues<std::uint32_t>(faceStarts.span()));
    const std::uint64_t positionHash = hashValues<Core::float3>(sourcePositions);
    const bool sameTopology = layout.cornerVertices.size() == cornerCount && topologyHash == layout.topology;
    const bool samePositions = sameTopology && positionHash == layout.positionHash;
    const std::size_t normalCount = vertexNormals ? vertexCount : cornerNormals ? cornerCount : 0;
    const std::optional<std::uint64_t> sharpnessHash =
        cornerNormals && samePositions ? sharpness(mesh, attributes, cornerCount, faceCount) : std::optional<std::uint64_t>();
    std::vector<Core::float3> normals = std::move(layout.sourceNormals);
    //! Blender's normals follow only the positions, the corners and the sharpness, so a read that finds all of them keeps the normals that it has.
    const bool sameNormals = samePositions && normalCount > 0 && layout.normalSource == normalSource && normals.size() == normalCount
                             && (!cornerNormals || (sharpnessHash && sharpnessHash == layout.sharpness));
    normals.resize(normalCount);
    if (normalCount > 0 && !sameNormals)
        reader.foreachGet(reader.get(mesh, vertexNormals ? "vertex_normals" : "corner_normals"), "vector", floats(normals));
    if (reader.failed())
        return result;

    Scratch<std::uint32_t> triangleCorners;
    Scratch<std::uint32_t> triangleFaces;
    //! True when the triangles are those of layout.blenderTriangles, which triangleCorners then does not hold.
    bool keptTriangles = false;
    const std::size_t faceChunks = chunkCount(faceCount);
    std::vector<std::size_t> chunkTriangles(faceChunks, 0);
    std::vector<std::size_t> chunkLargest(faceChunks, 0);
    parallelFor(faceCount, [&](const std::size_t chunk, const std::size_t begin, const std::size_t end) {
        std::size_t triangles = 0;
        std::size_t largest = 0;
        for (std::size_t face = begin; face < end; ++face) {
            const std::size_t size = faceEnd(face) - faceStarts[face];
            triangles += size == 3 ? 1 : size == 4 ? 2 : 0;
            largest = std::max(largest, size);
        }
        chunkTriangles[chunk] = triangles;
        chunkLargest[chunk] = largest;
    });
    const bool ownTriangles = std::ranges::max(chunkLargest) <= 4;
    std::vector<std::uint8_t> quadFlips(ownTriangles ? faceCount : 0, 0);
    if (ownTriangles) {
        std::size_t total = 0;
        for (std::size_t& count : chunkTriangles)
            total += std::exchange(count, total);
        triangleCorners = Scratch<std::uint32_t>(total * 3);
        triangleFaces = Scratch<std::uint32_t>(total);
        parallelFor(faceCount, [&](const std::size_t chunk, const std::size_t begin, const std::size_t end) {
            std::size_t triangle = chunkTriangles[chunk];
            const auto emit = [&](const std::uint32_t face, const std::uint32_t a, const std::uint32_t b, const std::uint32_t c) {
                std::uint32_t* corners = &triangleCorners[triangle * 3];
                corners[0] = a;
                corners[1] = b;
                corners[2] = c;
                triangleFaces[triangle++] = face;
            };
            const auto position = [&](const std::uint32_t corner) { return sourcePositions[std::size_t(cornerVertices[corner])]; };
            for (std::size_t face = begin; face < end; ++face) {
                const std::uint32_t first = faceStarts[face];
                const std::size_t size = faceEnd(face) - first;
                if (size == 3) {
                    emit(std::uint32_t(face), first, first + 1, first + 2);
                    continue;
                }
                if (size != 4)
                    continue;
                if (isQuadFlipped(position(first), position(first + 1), position(first + 2), position(first + 3))) {
                    quadFlips[face] = 1;
                    emit(std::uint32_t(face), first, first + 1, first + 3);
                    emit(std::uint32_t(face), first + 1, first + 2, first + 3);
                } else {
                    emit(std::uint32_t(face), first, first + 1, first + 2);
                    emit(std::uint32_t(face), first, first + 2, first + 3);
                }
            }
        });
    } else {
        const Object triangles = reader.get(mesh, "loop_triangles");
        const std::size_t triangleCount = reader.size(triangles);
        triangleCorners = Scratch<std::uint32_t>(triangleCount * 3);
        triangleFaces = Scratch<std::uint32_t>(triangleCount);
        reader.foreachGet(reader.get(mesh, "loop_triangle_polygons"), "value",
                          std::span(reinterpret_cast<std::int32_t*>(triangleFaces.begin()), triangleFaces.size()));
        //! Blender's triangulation follows only the corners and the positions, and its corners read item by item, so a read that has both keeps them.
        keptTriangles = samePositions && layout.blenderTriangles.size() == triangleCorners.size();
        if (!keptTriangles)
            reader.foreachGet(triangles, "loops", triangleCorners.span());
    }
    const std::size_t triangleCount = triangleFaces.size();
    if (reader.failed() || triangleCount == 0)
        return result;

    std::string renderUv;
    std::string tangentUv;
    for (const Object& layer : reader.items(reader.get(mesh, "uv_layers"))) {
        const std::string layerName = reader.text(layer, "name");
        if (renderUv.empty() || reader.flag(layer, "active_render"))
            renderUv = layerName;
        if (layerName == request.tangentMap)
            tangentUv = layerName;
    }
    if (tangentUv.empty())
        tangentUv = renderUv;
    //! Cycles ignores a tangent-space normal map on a mesh without a UV map, and so does the shader.
    const bool tangents = request.tangents && !renderUv.empty();
    const auto cornerUv = [&](const std::string& uv) {
        Scratch<Core::float2> values(cornerCount);
        readCollection(reader, reader.get(reader.item(attributes, uv.c_str()), "data"), "vector", 2,
                       std::span(reinterpret_cast<float*>(values.begin()), cornerCount * 2));
        return values;
    };
    std::array<std::vector<Core::float2>, Scene::maxUvSets> cornerUvs;
    std::array<StreamSource, Scene::maxUvSets> streamSources;
    //! The UV sets whose attribute values stay, which keep the corners in layout.
    std::uint32_t keptUvs = 0;
    std::uint32_t uvAliases = 0;
    std::array<std::uint64_t, Scene::maxUvSets> uvHashes{};
    if (!renderUv.empty()) {
        Scratch<float> copy;
        const std::span<const float> values =
            collectionValues(reader, reader.get(reader.item(attributes, renderUv.c_str()), "data"), "vector", cornerCount, 2, copy);
        if (reader.failed() || values.size() != cornerCount * 2)
            return result;
        const std::span<const Core::float2> uvs(reinterpret_cast<const Core::float2*>(values.data()), cornerCount);
        uvHashes[0] = hashValues<Core::float2>(uvs);
        //! A render UV map whose values stay keeps its corners in layout, like a stream.
        if (sameTopology && !layout.uvs[0].empty() && uvHashes[0] == layout.uvHashes[0])
            keptUvs |= 1u;
        else
            cornerUvs[0].assign(uvs.begin(), uvs.end());
    }
    for (std::size_t set = 1; set < cornerUvs.size(); ++set) {
        const std::optional<Materials::UvStream>& stream = request.streams[set];
        if (stream && stream->part == Materials::UvPart::Low && stream->name == renderUv)
            uvAliases |= 1u << set;
        else if (stream && (stream->name == Materials::pointinessStream || stream->name == Materials::islandStream)) {
            const std::vector<float> values = derivedValues(mesh, stream->name, sourcePositions);
            cornerUvs[set].resize(cornerCount);
            for (std::size_t corner = 0; corner < cornerCount && !reader.failed(); ++corner)
                cornerUvs[set][corner] = {values[std::size_t(cornerVertices[corner])], 1.0f};
        } else if (stream) {
            const bool keep = sameTopology && !layout.uvs[set].empty();
            cornerUvs[set] = cornerStream(mesh, owner, groups, attributes, *stream, faceCount, faceStarts.span(), cornerVertices.span(), streamSources[set],
                                          keep ? &layout.streamSources[set] : nullptr);
            if (keep && cornerUvs[set].empty() && !streamSources[set].domain.empty())
                keptUvs |= 1u << set;
        }
    }
    std::vector<std::uint32_t> packedColors;
    bool pointColors = false;
    const Object colorAttributes = request.colors ? reader.get(mesh, "color_attributes") : Object();
    const int renderIndex = colorAttributes ? reader.integer(colorAttributes, "render_color_index") : -1;
    const Object color =
        renderIndex >= 0 && std::size_t(renderIndex) < reader.size(colorAttributes) ? reader.at(colorAttributes, std::size_t(renderIndex)) : Object();
    //! Cycles reads 0 for a colour attribute that the mesh does not have.
    if (request.colors && !color)
        packedColors.assign(cornerCount, 0u);
    if (color) {
        const std::string domain = reader.text(color, "domain");
        if (domain != "POINT" && domain != "CORNER") {
            reader.fail(std::format("the colour attribute of mesh '{}' is on the domain {}", name, domain));
            return result;
        }
        pointColors = domain == "POINT";
        const Object data = reader.get(color, "data");
        std::vector<float> colors(reader.size(data) * 4);
        reader.foreachGet(data, "color", std::span(colors));
        const std::size_t sourceCount = pointColors ? vertexCount : cornerCount;
        if (colors.size() < sourceCount * 4) {
            reader.fail(std::format("the colour attribute of mesh '{}' is shorter than its domain", name));
            return result;
        }
        packedColors.resize(sourceCount);
        parallelFor(sourceCount, [&](std::size_t, const std::size_t begin, const std::size_t end) {
            for (std::size_t source = begin; source < end; ++source) {
                const float* value = &colors[source * 4];
                packedColors[source] = Core::packUnorm4x8({value[0], value[1], value[2], value[3]});
            }
        });
    }
    if (reader.failed())
        return result;

    //! Attributes do not follow new positions here, so a mesh with them reads in full.
    const bool reusable = !request.attributes;
    for (std::size_t set = 1; set < cornerUvs.size(); ++set)
        uvHashes[set] = (keptUvs >> set & 1u) != 0 ? layout.uvHashes[set] : cornerUvs[set].empty() ? 0 : hashValues<Core::float2>(cornerUvs[set]);
    const std::uint64_t faceSlotHash = hashValues<std::int32_t>(faceSlots.span());
    const std::uint64_t colorHash = hashValues<std::uint32_t>(packedColors);
    //! The same UV sets with other values change only what fill writes.
    bool sameUvSets = layout.uvAliases == uvAliases;
    std::uint32_t changedUvs = 0;
    for (std::size_t set = 0; set < cornerUvs.size() && sameUvSets; ++set)
        if ((keptUvs >> set & 1u) == 0) {
            sameUvSets = cornerUvs[set].empty() == layout.uvs[set].empty();
            if (uvHashes[set] != layout.uvHashes[set] && !hasSameUvs(cornerUvs[set], layout.uvs[set]))
                changedUvs |= 1u << set;
        }
    if (reusable && !layout.triangleCorners.empty() && layout.normalSource == normalSource && layout.vertexCount == vertexCount && sameUvSets
        && layout.pointColors == pointColors && sameTopology && faceSlotHash == layout.faceSlots && colorHash == layout.colorHash
        && packedColors.size() == layout.colors.size() && layout.blenderTriangles.size() == (ownTriangles ? 0 : triangleCount * 3)
        && layout.tangents.empty() == !tangents && layout.tangentUv == (tangents ? tangentUv : std::string())) {
        for (std::size_t face = 0; face < quadFlips.size(); ++face) {
            if (quadFlips[face] == layout.quadFlips[face])
                continue;
            const std::uint32_t c = faceStarts[face];
            const std::array<std::uint32_t, 6> corners =
                quadFlips[face] ? std::array{c, c + 1, c + 3, c + 1, c + 2, c + 3} : std::array{c, c + 1, c + 2, c, c + 2, c + 3};
            std::ranges::copy(corners, layout.triangleCorners.begin() + layout.faceTriangles[face]);
            layout.patches.push_back({layout.faceTriangles[face], 6});
        }
        layout.quadFlips = std::move(quadFlips);
        //! Blender's triangles of a face follow its positions, so a face whose triangles turned writes them as a patch.
        if (!ownTriangles && !keptTriangles) {
            for (std::size_t triangle = 0; triangle < triangleCount;) {
                const std::uint32_t face = triangleFaces[triangle];
                std::size_t end = triangle + 1;
                while (end < triangleCount && triangleFaces[end] == face)
                    ++end;
                const auto turned = triangleCorners.begin() + triangle * 3;
                if (!std::equal(turned, triangleCorners.begin() + end * 3, layout.blenderTriangles.begin() + std::ptrdiff_t(triangle * 3))) {
                    if (face >= layout.faceTriangles.size() || layout.faceTriangles[face] + (end - triangle) * 3 > layout.triangleCorners.size()) {
                        layout = {};
                        return read(mesh, owner, name, request, layout);
                    }
                    std::copy(turned, triangleCorners.begin() + end * 3, layout.triangleCorners.begin() + layout.faceTriangles[face]);
                    layout.patches.push_back({layout.faceTriangles[face], std::uint32_t((end - triangle) * 3)});
                }
                triangle = end;
            }
            layout.blenderTriangles.assign(triangleCorners.begin(), triangleCorners.end());
        }
        for (std::size_t set = 0; set < streamSources.size(); ++set)
            if ((keptUvs >> set & 1u) == 0)
                layout.streamSources[set] = std::move(streamSources[set]);
        for (std::size_t set = 0; set < cornerUvs.size(); ++set)
            if ((changedUvs >> set & 1u) != 0) {
                layout.uvs[set] = std::move(cornerUvs[set]);
                layout.uvHashes[set] = uvHashes[set];
            }
        layout.changedUvs = changedUvs;
        layout.unchanged = samePositions && (normalCount == 0 || sameNormals) && layout.patches.empty() && changedUvs == 0;
        //! Tangents follow the positions, the triangles, the normals and the tangent UVs, so they stay when the mesh does and its UVs are the render UVs.
        if (tangents && !(layout.unchanged && tangentUv == renderUv)) {
            const Scratch<Core::float2> tangentUvs = tangentUv == renderUv ? Scratch<Core::float2>() : cornerUv(tangentUv);
            std::vector<std::uint32_t> values =
                cornerTangents(sourcePositions, layout.triangleCorners, cornerVertices.span(), normals, normalSource,
                               tangentUv == renderUv ? std::span<const Core::float2>(layout.uvs[0]) : std::span<const Core::float2>(tangentUvs.span()));
            layout.unchanged = layout.unchanged && values == layout.tangents;
            layout.tangents = std::move(values);
        }
        layout.sharpness = sharpnessHash;
        layout.positionHash = positionHash;
        layout.sparePositions = std::move(layout.sourcePositions);
        layout.sourcePositions = std::move(sourcePositions);
        layout.sourceNormals = std::move(normals);
        layout.reused = true;
        return result;
    }
    for (std::size_t set = 0; set < cornerUvs.size(); ++set)
        if ((keptUvs >> set & 1u) != 0)
            cornerUvs[set] = std::move(layout.uvs[set]);
    if (keptTriangles) {
        triangleCorners = Scratch<std::uint32_t>(layout.blenderTriangles.size());
        std::ranges::copy(layout.blenderTriangles, triangleCorners.begin());
    }
    layout = {};

    //! The triangles in the order of their material slots, and the Blender corner of each triangle corner.
    std::vector<std::uint32_t> faceTriangles(reusable ? faceCount : 0, 0);
    std::vector<std::uint32_t> sourceCorners(triangleCount * 3);
    const std::size_t slotCount = std::max<std::size_t>(request.slotMaterials.size(), 1);
    const auto slotOf = [&](const std::uint32_t face) { return std::size_t(std::clamp<std::int32_t>(faceSlots[face], 0, std::int32_t(slotCount - 1))); };
    std::vector<std::size_t> chunkSlots(chunkCount(triangleCount) * slotCount, 0);
    parallelFor(triangleCount, [&](const std::size_t chunk, const std::size_t begin, const std::size_t end) {
        std::vector<std::size_t> counts(slotCount, 0);
        for (std::size_t triangle = begin; triangle < end; ++triangle)
            ++counts[slotOf(triangleFaces[triangle])];
        std::ranges::copy(counts, chunkSlots.begin() + std::ptrdiff_t(chunk * slotCount));
    });
    const std::size_t triangleChunks = chunkSlots.size() / slotCount;
    std::size_t placed = 0;
    for (std::size_t slot = 0; slot < slotCount; ++slot) {
        const std::size_t first = placed;
        for (std::size_t chunk = 0; chunk < triangleChunks; ++chunk)
            placed += std::exchange(chunkSlots[chunk * slotCount + slot], placed);
        if (placed > first)
            result.subsets.push_back({.firstIndex = std::uint32_t(first * 3),
                                      .indexCount = std::uint32_t((placed - first) * 3),
                                      .material = slot < request.slotMaterials.size() ? request.slotMaterials[slot] : Scene::MaterialHandle()});
    }
    parallelFor(triangleCount, [&](const std::size_t chunk, const std::size_t begin, const std::size_t end) {
        std::vector<std::size_t> next(chunkSlots.begin() + std::ptrdiff_t(chunk * slotCount), chunkSlots.begin() + std::ptrdiff_t((chunk + 1) * slotCount));
        for (std::size_t triangle = begin; triangle < end; ++triangle) {
            const std::size_t target = next[slotOf(triangleFaces[triangle])]++;
            if (reusable && (triangle == 0 || triangleFaces[triangle - 1] != triangleFaces[triangle]))
                faceTriangles[triangleFaces[triangle]] = std::uint32_t(target * 3);
            for (std::size_t corner = 0; corner < 3; ++corner)
                sourceCorners[target * 3 + corner] = triangleCorners[triangle * 3 + corner];
        }
    });

    const std::size_t corners = sourceCorners.size();
    result.positions = sourcePositions;
    result.indices.resize(corners);
    result.normalDomain = vertexNormals ? Scene::MeshDomain::Vertex : Scene::MeshDomain::Corner;
    result.normals.resize(vertexNormals ? vertexCount : cornerNormals ? corners : 0);
    result.uvDomain = Scene::MeshDomain::Corner;
    result.uvAliases = uvAliases;
    for (std::size_t set = 0; set < cornerUvs.size(); ++set)
        result.uvs[set].resize(cornerUvs[set].empty() ? 0 : corners);
    result.colorDomain = pointColors ? Scene::MeshDomain::Vertex : Scene::MeshDomain::Corner;
    if (request.colors && pointColors)
        result.colors = packedColors;
    else if (request.colors)
        result.colors.resize(corners);
    parallelFor(corners, [&](std::size_t, const std::size_t begin, const std::size_t end) {
        for (std::size_t corner = begin; corner < end; ++corner) {
            const std::uint32_t source = sourceCorners[corner];
            result.indices[corner] = std::uint32_t(cornerVertices[source]);
            if (cornerNormals)
                result.normals[corner] = Core::packOctahedral(normals[source]);
            for (std::size_t set = 0; set < cornerUvs.size(); ++set)
                if (!cornerUvs[set].empty())
                    result.uvs[set][corner] = cornerUvs[set][source];
            if (request.colors && !pointColors)
                result.colors[corner] = packedColors[source];
        }
    });
    if (vertexNormals)
        parallelFor(vertexCount, [&](std::size_t, const std::size_t begin, const std::size_t end) {
            for (std::size_t vertex = begin; vertex < end; ++vertex)
                result.normals[vertex] = Core::packOctahedral(normals[vertex]);
        });
    result.computeBounds();
    if (tangents) {
        result.tangentDomain = Scene::MeshDomain::Corner;
        const Scratch<Core::float2> tangentUvs = tangentUv == renderUv ? Scratch<Core::float2>() : cornerUv(tangentUv);
        result.tangents =
            cornerTangents(sourcePositions, sourceCorners, cornerVertices.span(), normals, normalSource,
                           tangentUv == renderUv ? std::span<const Core::float2>(cornerUvs[0]) : std::span<const Core::float2>(tangentUvs.span()));
    }
    layout.triangleCorners = std::move(sourceCorners);
    if (reusable) {
        if (tangents) {
            layout.tangents = result.tangents;
            layout.tangentUv = tangentUv;
        }
        if (!ownTriangles)
            layout.blenderTriangles.assign(triangleCorners.begin(), triangleCorners.end());
        layout.normalSource = normalSource;
        layout.vertexCount = vertexCount;
        layout.cornerVertices.assign(cornerVertices.begin(), cornerVertices.end());
        layout.topology = topologyHash;
        layout.faceSlots = faceSlotHash;
        layout.quadFlips = std::move(quadFlips);
        layout.faceTriangles = std::move(faceTriangles);
        layout.uvs = std::move(cornerUvs);
        layout.uvHashes = uvHashes;
        layout.streamSources = std::move(streamSources);
        layout.sharpness = sharpnessHash;
        layout.uvAliases = uvAliases;
        layout.colors = std::move(packedColors);
        layout.colorHash = colorHash;
        layout.pointColors = pointColors;
        layout.sourcePositions = std::move(sourcePositions);
        layout.positionHash = positionHash;
        layout.sourceNormals = std::move(normals);
    }
    if (!request.attributes)
        return result;

    std::vector<std::uint32_t> faceOffsets(faceStarts.begin(), faceStarts.end());
    faceOffsets.push_back(std::uint32_t(cornerCount));
    auto topology = std::make_shared<Scene::MeshTopology>();
    if (std::expected<void, Core::Error> opened =
            topology->open(normalSource, std::vector<std::uint32_t>(cornerVertices.begin(), cornerVertices.end()), std::move(faceOffsets), result);
        !opened) {
        reader.fail(std::format("mesh '{}': {}", name, opened.error().message));
        return result;
    }
    result.topology = std::move(topology);
    for (const std::string& attributeName : *request.attributes) {
        const Object attribute = reader.findItem(attributes, attributeName);
        if (!attribute)
            if (std::vector<float>& weights = groupWeights(mesh, owner, attributeName, vertexCount, groups); !weights.empty()) {
                result.attributes.push_back({.name = attributeName, .components = 1, .values = std::move(weights)});
                continue;
            }
        if (!attribute) {
            reader.fail(std::format("mesh '{}' has no attribute '{}', which its displacement reads", name, attributeName));
            return result;
        }
        const std::string domain = reader.text(attribute, "domain");
        const std::string type = reader.text(attribute, "data_type");
        const auto field = std::ranges::find(attributeFields, type, &AttributeField::type);
        if (domain != "POINT" || field == std::end(attributeFields)) {
            reader.fail(std::format("the attribute '{}' of mesh '{}' is a {} on the domain {}; a displacement reads float values on points", attributeName,
                                    name, type, domain));
            return result;
        }
        const Object data = reader.get(attribute, "data");
        Scene::MeshAttribute& values = result.attributes.emplace_back();
        values.name = attributeName;
        values.components = field->components;
        values.values.resize(reader.size(data) * field->components);
        if (field->integer) {
            std::vector<std::int32_t> integers(values.values.size());
            reader.foreachGet(data, field->field, std::span(integers));
            std::ranges::transform(integers, values.values.begin(), [](const std::int32_t value) { return float(value); });
        } else {
            reader.foreachGet(data, field->field, std::span(values.values));
        }
    }
    return result;
}

bool MeshReader::matches(const MeshLayout& layout, const Scene::Mesh& mesh) {
    if (layout.changedUvs != 0)
        return false;
    const std::size_t corners = layout.triangleCorners.size();
    const bool vertexNormals = layout.normalSource == Scene::NormalSource::Vertex;
    const bool cornerNormals = layout.normalSource == Scene::NormalSource::Stored;
    if (mesh.positions.size() != layout.vertexCount || mesh.indices.size() != corners
        || mesh.normals.size()
               != (vertexNormals   ? layout.vertexCount
                   : cornerNormals ? corners
                                   : 0)
        || layout.sourcePositions != mesh.positions || layout.tangents != mesh.tangents)
        return false;
    for (const auto [first, count] : layout.patches) {
        if (std::size_t(first) + count > corners)
            return false;
        for (std::uint32_t corner = first; corner < first + count; ++corner) {
            const std::uint32_t source = layout.triangleCorners[corner];
            if (mesh.indices[corner] != std::uint32_t(layout.cornerVertices[source]))
                return false;
            for (std::size_t set = 0; set < layout.uvs.size(); ++set)
                if (!layout.uvs[set].empty() && mesh.uvs[set][corner] != layout.uvs[set][source])
                    return false;
            if (!mesh.colors.empty() && !layout.pointColors && mesh.colors[corner] != layout.colors[source])
                return false;
        }
    }
    std::atomic<bool> same = true;
    if (vertexNormals || cornerNormals)
        parallelFor(mesh.normals.size(), [&](std::size_t, const std::size_t begin, const std::size_t end) {
            for (std::size_t index = begin; index < end && same.load(std::memory_order_relaxed); ++index)
                if (mesh.normals[index] != Core::packOctahedral(layout.sourceNormals[vertexNormals ? index : layout.triangleCorners[index]]))
                    same.store(false, std::memory_order_relaxed);
        });
    return same;
}

bool MeshReader::fill(const MeshLayout& layout, Scene::Mesh& mesh) {
    const std::size_t corners = layout.triangleCorners.size();
    const bool vertexNormals = layout.normalSource == Scene::NormalSource::Vertex;
    const bool cornerNormals = layout.normalSource == Scene::NormalSource::Stored;
    if (mesh.positions.size() != layout.vertexCount || mesh.indices.size() != corners
        || mesh.normals.size()
               != (vertexNormals   ? layout.vertexCount
                   : cornerNormals ? corners
                                   : 0)
        || mesh.tangents.size() != layout.tangents.size())
        return false;
    for (const auto [first, count] : layout.patches) {
        if (std::size_t(first) + count > corners)
            return false;
        for (std::uint32_t corner = first; corner < first + count; ++corner) {
            const std::uint32_t source = layout.triangleCorners[corner];
            mesh.indices[corner] = std::uint32_t(layout.cornerVertices[source]);
            for (std::size_t set = 0; set < layout.uvs.size(); ++set)
                if (!layout.uvs[set].empty())
                    mesh.uvs[set][corner] = layout.uvs[set][source];
            if (!mesh.colors.empty() && !layout.pointColors)
                mesh.colors[corner] = layout.colors[source];
        }
    }
    for (std::size_t set = 0; set < layout.uvs.size(); ++set) {
        if ((layout.changedUvs >> set & 1u) == 0)
            continue;
        if (mesh.uvs[set].size() != corners)
            return false;
        parallelFor(corners, [&](std::size_t, const std::size_t begin, const std::size_t end) {
            for (std::size_t corner = begin; corner < end; ++corner)
                mesh.uvs[set][corner] = layout.uvs[set][layout.triangleCorners[corner]];
        });
    }
    std::ranges::copy(layout.sourcePositions, mesh.positions.begin());
    std::ranges::copy(layout.tangents, mesh.tangents.begin());
    if (vertexNormals || cornerNormals)
        parallelFor(mesh.normals.size(), [&](std::size_t, const std::size_t begin, const std::size_t end) {
            for (std::size_t index = begin; index < end; ++index)
                mesh.normals[index] = Core::packOctahedral(layout.sourceNormals[vertexNormals ? index : layout.triangleCorners[index]]);
        });
    return true;
}

}
