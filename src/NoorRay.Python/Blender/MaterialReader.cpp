#include "NoorRay.Python/Blender/MaterialReader.h"

#include <utility>

#include "NoorRay/Materials/Nodes/NodeAccess.h"

namespace NoorRay::Python {

MaterialReader::Result MaterialReader::read(const Object& material) {
    std::shared_ptr<Materials::NodeTree> tree = readTree(material);
    return compile(std::move(tree), reader.text(material, "name"), false);
}

std::shared_ptr<Materials::NodeTree> MaterialReader::readTree(const Object& material) {
    const Object source = nodeTree(reader, material);
    std::shared_ptr<Materials::NodeTree> tree = trees.read(source);
    std::vector<Materials::NodeProperty>& settings = tree->properties;
    settings.push_back(booleanProperty("use_nodes", static_cast<bool>(source)));
    settings.push_back(integerProperty("pass_index", reader.integer(material, "pass_index")));
    const Object cycles = reader.find(material, "cycles");
    const Object method = reader.find(material, "displacement_method");
    settings.push_back(textProperty("displacement_method", method ? reader.text(method) : cycles ? reader.text(cycles, "displacement_method") : std::string()));
    settings.push_back(textProperty("emission_sampling", cycles ? reader.text(cycles, "emission_sampling") : std::string()));
    const Values color = reader.values(material, "diffuse_color");
    settings.push_back(numbersProperty("diffuse_color", std::span(color.values).first(color.count)));
    settings.push_back(numberProperty("metallic", reader.number(material, "metallic")));
    settings.push_back(numberProperty("roughness", reader.number(material, "roughness")));
    return tree;
}

MaterialReader::Result MaterialReader::compile(std::shared_ptr<Materials::NodeTree> tree, const std::string& name, const bool recorded) {
    Result result;
    if (const Materials::NodeRef output = Materials::findOutput(*tree, "ShaderNodeOutputMaterial")) {
        Materials::NodeLinks links;
        result.volume = static_cast<bool>(links.linkedNode(Materials::inputNamed(output, "Volume")).node);
    }
    BlenderTextures loader(reader, diagnostics, textures, scene, trees, images);
    Materials::RecordedTextures records;
    Materials::MaterialCompiler compiler(diagnostics.forNodes(), recorded ? static_cast<Materials::NodeTextureSource&>(records) : loader, &attributeTables,
                                         folder);
    Materials::CompiledMaterial compiled = compiler.compile(*tree, name);
    diagnostics.settle();
    loader.storeRecords();
    result.settings = tree->properties.size();
    for (Materials::NodeProperty& record : Materials::attributeRecords(compiled.needs.streams, attributeTables.instances))
        tree->properties.push_back(std::move(record));
    result.material = std::move(compiled.material);
    result.material.nodeTree = std::move(tree);
    result.needs = std::move(compiled.needs);
    result.parameterSockets = std::move(compiled.parameterSockets);
    result.displacementSockets = std::move(compiled.displacementSockets);
    result.constantSockets = std::move(compiled.constantSockets);
    return result;
}

std::optional<Scene::Volume> MaterialReader::readVolume(const Materials::NodeTree& tree, const std::string& name, const char* outputType, GridSet* grids) {
    const Materials::NodeRef output = Materials::findOutput(tree, outputType);
    Materials::NodeLinks links;
    const Materials::NodeLinkEnd link = output ? links.linkedNode(Materials::inputNamed(output, "Volume")) : Materials::NodeLinkEnd{};
    if (!link.node)
        return std::nullopt;
    BlenderTextures loader(reader, diagnostics, textures, scene, trees, images);
    return volumes.read(link.node, name, grids, loader);
}

}
