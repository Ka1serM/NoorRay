#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "NoorRay.Python/Blender/Reader.h"
#include "NoorRay/Materials/Nodes/NodeAttributes.h"
#include "NoorRay/Scene/MeshTopology.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Python {

//! What the materials of a mesh need from it; displaced meshes keep their source topology and the point attributes that the programs read.
struct MeshRequest {
    std::vector<Scene::MaterialHandle> slotMaterials;
    bool tangents = false;
    bool colors = false;
    Materials::UvStreams streams;
    std::string tangentMap;
    std::optional<std::vector<std::string>> attributes;

    bool operator==(const MeshRequest&) const = default;
};

//! The hash of the values of an attribute that a UV set expands to its corners, in the domain of the attribute; no domain for a vertex group.
struct StreamSource {
    std::string domain;
    std::size_t components = 0;
    std::uint64_t hash = 0;
};

//! What a full read of a mesh keeps, so that a later read of the same corners, faces and colours writes only what changed.
struct MeshLayout {
    Scene::NormalSource normalSource{};
    std::size_t vertexCount = 0;
    std::vector<std::int32_t> cornerVertices;
    //! The hashes of the corners with the face starts, and of the face slots, which a later read compares in place of the arrays.
    std::uint64_t topology = 0;
    std::uint64_t faceSlots = 0;
    //! One per face: 1 when the quad splits along its 1-3 diagonal.
    std::vector<std::uint8_t> quadFlips;
    //! The first triangle corner of each face, and the Blender corner of each triangle corner.
    std::vector<std::uint32_t> faceTriangles;
    std::vector<std::uint32_t> triangleCorners;
    //! Blender's triangle corners of a mesh with a face of more than four corners, whose triangulation follows the positions; empty for the others.
    std::vector<std::uint32_t> blenderTriangles;
    std::array<std::vector<Core::float2>, Scene::maxUvSets> uvs;
    std::array<std::uint64_t, Scene::maxUvSets> uvHashes{};
    //! The attribute values that each UV set of uvs expands, so that a set whose values stay keeps its corners.
    std::array<StreamSource, Scene::maxUvSets> streamSources;
    std::uint32_t uvAliases = 0;
    std::vector<std::uint32_t> colors;
    std::uint64_t colorHash = 0;
    bool pointColors = false;
    //! The source positions and normals of the last read; the buffers stay between reads, and the positions of the read before stay in spare.
    std::vector<Core::float3> sourcePositions;
    std::uint64_t positionHash = 0;
    std::vector<Core::float3> sparePositions;
    std::vector<Core::float3> sourceNormals;
    //! The hash of what corner normals follow beyond the positions and the corners, as sharpness gives it; none when the last read did not note it.
    std::optional<std::uint64_t> sharpness;
    //! The packed corner tangents of the last read and the UV map that they follow; empty for a mesh without tangents.
    std::vector<std::uint32_t> tangents;
    std::string tangentUv;
    //! The last read changed only what fill writes: positions, normals, and the triangle corners of each patch, as its first corner and its count.
    bool reused = false;
    std::vector<std::array<std::uint32_t, 2>> patches;
    //! The UV sets that the last read changed, which fill writes in full.
    std::uint32_t changedUvs = 0;
    //! The last read was reused and found every value of the read before it, so the mesh of that read still holds.
    bool unchanged = false;
};

using GroupWeights = std::unordered_map<std::string, std::vector<float>>;

//! Reads an evaluated Blender mesh like Cycles: Blender's vertices, its triangulation, corner UVs, and one subset per material slot.
class MeshReader {
public:
    explicit MeshReader(Reader& reader) : reader(reader) {}

    //! A mesh without triangles has no indices; a matching layout gives an empty result and sets layout.reused; a missing attribute reads owner's vertex group.
    Scene::Mesh read(const Object& mesh, const Object& owner, const std::string& name, const MeshRequest& request, MeshLayout& layout);
    //! Writes a reused layout into the mesh of its last full read; false when the mesh does not have its sizes.
    static bool fill(const MeshLayout& layout, Scene::Mesh& mesh);
    //! True when fill would write only the values that the mesh already has.
    static bool matches(const MeshLayout& layout, const Scene::Mesh& mesh);

private:
    //! The values of a named attribute for a UV set, per corner; empty where the mesh does not have it.
    std::vector<float> derivedValues(const Object& mesh, const std::string& stream, std::span<const Core::float3> positions);
    //! The hash of a byte per corner on a sharp edge and per sharp face, which Blender's corner normals follow; none for custom normals.
    std::optional<std::uint64_t> sharpness(const Object& mesh, const Object& attributes, std::size_t cornerCount, std::size_t faceCount);
    //! The weights of a vertex group of owner, one per vertex, read once into groups; empty when owner has no such group.
    std::vector<float>& groupWeights(const Object& mesh, const Object& owner, const std::string& name, std::size_t vertexCount, GroupWeights& groups);
    //! Notes the attribute values in source; empty when they are the values of kept, whose corners then still hold.
    std::vector<Core::float2> cornerStream(const Object& mesh, const Object& owner, GroupWeights& groups, const Object& attributes,
                                           const Materials::UvStream& stream, std::size_t faceCount, std::span<const std::uint32_t> faceStarts,
                                           std::span<const std::int32_t> cornerVertices, StreamSource& source, const StreamSource* kept);

    Reader& reader;
};

}
