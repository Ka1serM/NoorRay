#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "NoorRay/Core/Handle.h"
#include "NoorRay/Core/Math.h"

namespace NoorRay::Scene {

struct Material;
class MeshTopology;

inline constexpr std::size_t maxUvSets = 32;
//! The UV sets that a hit interpolates for its shading; a graph reads the sets after them on demand.
inline constexpr std::size_t shadedUvSets = 8;

struct MeshSubset {
    std::uint32_t firstIndex = 0;
    std::uint32_t indexCount = 0;
    Core::Handle<Material> material;

    bool operator==(const MeshSubset&) const = default;
};

//! A named value of each vertex, which a material program reads.
struct MeshAttribute {
    std::string name;
    std::uint8_t components = 1;
    std::vector<float> values;

    bool operator==(const MeshAttribute&) const = default;
};

//! Vertex has one value per position; Corner has one value per triangle corner in the order of indices, like a Cycles corner attribute.
enum class MeshDomain : std::uint8_t { Vertex, Corner };

//! The positions and normals of a deforming mesh at evenly spaced times over the shutter for motion blur, key after key; the version names the keys.
struct MeshMotion {
    std::uint32_t keys = 0;
    std::vector<Core::float3> positions;
    std::vector<std::uint32_t> normals;
    std::uint64_t version = 0;
};

//! Streams are separate arrays in their GPU encoding: octahedral normals, packTangent tangents, float2 UVs, unorm4x8 colors. A mesh without normals is flat.
struct Mesh {
    std::string name;
    std::vector<Core::float3> positions;
    std::vector<std::uint32_t> normals;
    std::vector<std::uint32_t> tangents;
    std::array<std::vector<Core::float2>, maxUvSets> uvs;
    //! Bit n is set when UV set n is empty and reads UV set 0.
    std::uint32_t uvAliases = 0;
    std::vector<std::uint32_t> colors;
    MeshDomain normalDomain = MeshDomain::Vertex;
    MeshDomain tangentDomain = MeshDomain::Vertex;
    MeshDomain uvDomain = MeshDomain::Vertex;
    MeshDomain colorDomain = MeshDomain::Vertex;
    std::vector<std::uint32_t> indices;
    std::vector<MeshSubset> subsets;
    Core::Bounds bounds;
    std::shared_ptr<const MeshTopology> topology;
    std::vector<MeshAttribute> attributes;
    MeshMotion motion;

    std::uint32_t getVertexCount() const { return static_cast<std::uint32_t>(positions.size()); }
    std::uint32_t getTriangleCount() const { return static_cast<std::uint32_t>(indices.size() / 3); }
    std::size_t getStreamSize(const MeshDomain domain) const { return domain == MeshDomain::Vertex ? positions.size() : indices.size(); }
    std::uint32_t getUvSetCount() const {
        std::uint32_t count = 0;
        while (count < maxUvSets && !uvs[count].empty())
            ++count;
        return count;
    }
    //! True when each stream is empty or has one value per element of its domain.
    bool hasValidStreams() const {
        const auto valid = [&](const auto& stream, const MeshDomain domain) { return stream.empty() || stream.size() == getStreamSize(domain); };
        for (const std::vector<Core::float2>& uv : uvs)
            if (!valid(uv, uvDomain))
                return false;
        return valid(normals, normalDomain) && valid(tangents, tangentDomain) && valid(colors, colorDomain);
    }
    bool hasSameTopology(const Mesh& other) const {
        const auto sameSize = [](const auto& a, const auto& b) { return a.size() == b.size(); };
        for (std::size_t set = 0; set < maxUvSets; ++set)
            if (!sameSize(uvs[set], other.uvs[set]))
                return false;
        return positions.size() == other.positions.size() && sameSize(normals, other.normals) && sameSize(tangents, other.tangents)
               && sameSize(colors, other.colors) && normalDomain == other.normalDomain && tangentDomain == other.tangentDomain && uvDomain == other.uvDomain
               && colorDomain == other.colorDomain && uvAliases == other.uvAliases && subsets == other.subsets && indices == other.indices;
    }
    //! True when the other mesh has the same topology and the same values in every stream.
    bool hasSameContent(const Mesh& other) const {
        return hasSameTopology(other) && positions == other.positions && normals == other.normals && tangents == other.tangents && uvs == other.uvs
               && colors == other.colors && attributes == other.attributes;
    }
    void computeBounds() {
        bounds = {};
        for (const Core::float3 position : positions)
            bounds.grow(position);
    }
};

}
