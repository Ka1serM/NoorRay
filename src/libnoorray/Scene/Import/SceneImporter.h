#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "Materials/Material.h"
#include "Materials/BasicMaterial.h"
#include "Scene/Scene.h"

// A file format another module imports, such as Gaussian splats.
struct ImportFormat {
    // Names the format's objects in scene files, by ObjectFile::type and
    // SceneObject::getSourceType().
    std::vector<std::string> sourceTypes;
    // Lowercase endings of the file names that select the format, such as
    // ".compressed.ply".
    std::vector<std::string> extensions;
    std::function<void(Scene&, const std::string& path)> importFile;
};

class SceneImporter {
public:
    static void ImportGltfScene(Scene& scene, const std::string& filepath);
    static void ImportObjScene(Scene& scene, const std::string& filepath, const BasicMaterial* materialOverride = nullptr);
    static void ImportPbrtScene(Scene& scene, const std::string& filepath);
    static void ImportJsonScene(Scene& scene, const std::string& filepath);
    static void ImportFile(Scene& scene, const std::string& filepath);
    // Replaces the scene's contents: a NoorRay scene file is read, any other
    // supported file imported into the cleared scene.
    static void Load(Scene& scene, const std::string& filepath);
    // Adds a format; throws when one of its source types or extensions is taken.
    static void RegisterFormat(ImportFormat format);
    // The registered format whose extension the file name ends with, or null.
    static const ImportFormat* FindFormatByFile(const std::string& filepath);
    // The registered format that scene files name with the source type, or null.
    static const ImportFormat* FindFormatBySourceType(const std::string& sourceType);
    static bool IsSceneFile(const std::string& filepath);

    static std::string nameFromPath(const std::string& path);
    static std::vector<char> readFile(const std::string& filename);
};
