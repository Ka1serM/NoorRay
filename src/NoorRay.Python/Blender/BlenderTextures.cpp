#include "NoorRay.Python/Blender/BlenderTextures.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "NoorRay.Python/Blender/SkyTexture.h"
#include "NoorRay/Core/MappedFile.h"
#include "NoorRay/Materials/Nodes/NodeImage.h"

namespace NoorRay::Python {

namespace {

using Materials::NodeTextureUse;

}

std::unexpected<std::string> BlenderTextures::failed() {
    diagnostics.forNodes();
    return std::unexpected(reader.getError() ? reader.getError()->message : std::string());
}

std::expected<Materials::NodeTexture, std::string> BlenderTextures::load(const Materials::NodeTree& tree, const std::uint32_t node, const NodeTextureUse use) {
    const Object source = trees.find(tree, node);
    if (!source)
        return std::unexpected("has no texture");
    const std::string& name = tree.nodes[node].name;
    Materials::NodeTexture result;
    switch (use) {
    case NodeTextureUse::Premultiplied:
    case NodeTextureUse::Straight:
    case NodeTextureUse::Color:
    case NodeTextureUse::Data:
    case NodeTextureUse::Background: {
        const bool graph = use == NodeTextureUse::Premultiplied || use == NodeTextureUse::Straight;
        const AlphaUse alpha = use == NodeTextureUse::Premultiplied ? AlphaUse::Premultiplied : AlphaUse::Straight;
        const ImageTexture image =
            textures.get(reader, diagnostics, scene, reader.find(source, "image"), reader.find(source, "image_user"),
                         graph || use == NodeTextureUse::Color || use == NodeTextureUse::Background, alpha, use == NodeTextureUse::Background);
        result = {image.texture, image.columns, image.rows, image.associated};
        break;
    }
    case NodeTextureUse::Ies: {
        const std::expected<Materials::NodeTexture, std::string> table = loadIes(source);
        if (!table)
            return table;
        result = *table;
        break;
    }
    case NodeTextureUse::Sky: {
        const SkySettings settings = readSkySettings(reader, source);
        if (reader.failed())
            return failed();
        result.texture = textures.sky(scene, name, settings);
        break;
    }
    case NodeTextureUse::WorldSky:
        result.texture = worldSky ? worldSky(source) : Scene::TextureHandle();
        break;
    }
    if (reader.failed())
        return failed();
    records.push_back({&tree, node, Materials::textureRecord(use, result)});
    return result;
}

std::expected<Materials::NodeTexture, std::string> BlenderTextures::loadIes(const Object& node) {
    std::string profile;
    if (reader.text(node, "mode") == "INTERNAL") {
        const Object text = reader.find(node, "ies");
        if (!text)
            return std::unexpected("has no IES text");
        profile = reader.text(reader.call(text, "as_string"));
    } else {
        const Object absolute = reader.get(reader.module("bpy.path"), "abspath");
        const std::string path =
            reader.text(reader.call(absolute, reader.get(node, "filepath"), "library", reader.get(reader.get(node, "id_data"), "library")));
        Core::MappedFile file;
        if (reader.failed())
            return failed();
        if (!file.open(path))
            return std::unexpected(std::format("has no IES file at '{}'", path));
        const std::span<const std::byte> bytes = file.getBytes();
        profile.assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    if (reader.failed())
        return failed();
    const std::expected<Scene::TextureHandle, Core::Error> table = textures.ies(scene, reader.text(node, "name"), profile);
    if (!table)
        return std::unexpected(table.error().message);
    return Materials::NodeTexture{*table, 1, 1};
}

std::span<const Core::float4> BlenderTextures::samples(const Materials::NodeTree& tree, const std::uint32_t node) {
    const Object source = trees.find(tree, node);
    const Object image = reader.find(source, "image");
    if (!image)
        return {};
    const std::uintptr_t pointer = reader.pointer(image);
    auto found = images.find(pointer);
    if (found == images.end()) {
        //! The decoded texture of the node, not the pixels of Blender: those make Blender decode the image again on this thread.
        const ImageTexture texture = textures.get(reader, diagnostics, scene, image, reader.find(source, "image_user"), true);
        const Scene::Texture* texels = reader.failed() ? nullptr : textures.texels(reader, diagnostics, scene, texture.texture);
        std::vector<Core::float4> values = texels ? Materials::sampleImage(*texels) : std::vector<Core::float4>();
        if (values.size() != Materials::foldSide * Materials::foldSide)
            return {};
        found = images.emplace(pointer, std::move(values)).first;
    }
    records.push_back({&tree, node, Materials::samplesRecord(found->second)});
    return found->second;
}

void BlenderTextures::storeRecords() {
    for (Record& record : records)
        trees.addRecord(*record.tree, record.node, std::move(record.property));
    records.clear();
}

}
