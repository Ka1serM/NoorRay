#include "NoorRay.Reconstruction/Placement.h"

#include <format>
#include <utility>
#include <variant>

namespace NoorRay::Reconstruction {

namespace {

Placed placeObject(Scene::Scene& scene, TrainerMesh taken, const Core::Transform& transform, std::string name) {
    Placed placed;
    const bool transmits = taken.shading == DiffRenderer::Methods::MeshShading::TransmissionRoughnessMetallic;
    Scene::Material material{.name = name};
    material.baseColor = {1.0f, 1.0f, 1.0f};
    material.transmission = taken.transmission;
    material.roughness = taken.roughness;
    material.metallic = taken.metallic;
    if (taken.textures.empty()) {
        material.useVertexColor = true;
    } else {
        for (Scene::Texture& texture : taken.textures) {
            texture.name = std::format("{} {}", name, texture.name);
            placed.textures.push_back(scene.addTexture(std::move(texture)));
        }
        material.roughness = 1.0f;
        material.metallic = 1.0f;
        material.texture(Scene::TextureSlot::BaseColor) = Scene::MaterialTexture{.texture = placed.textures[0]};
        material.texture(Scene::TextureSlot::Roughness) = Scene::MaterialTexture{.texture = placed.textures[1], .channel = 1};
        material.texture(Scene::TextureSlot::Metallic) = Scene::MaterialTexture{.texture = placed.textures[1], .channel = 2};
        material.texture(Scene::TextureSlot::Normal) = Scene::MaterialTexture{.texture = placed.textures[2]};
        if (transmits) {
            material.transmission = 1.0f;
            material.texture(Scene::TextureSlot::Transmission) = Scene::MaterialTexture{.texture = placed.textures[1], .channel = 0};
        }
        if (taken.translucent) {
            material.alphaMode = Scene::AlphaMode::Blend;
            material.texture(Scene::TextureSlot::Alpha) = Scene::MaterialTexture{.texture = placed.textures[0], .channel = 3};
        }
    }
    placed.material = scene.addMaterial(std::move(material));
    taken.mesh.name = name;
    placed.mesh = scene.addMesh(std::move(taken.mesh));
    const Scene::InstanceHandle instance =
        scene.addInstance({.transform = transform, .mesh = placed.mesh, .flags = Scene::InstanceFlags::DoubleSided, .material = placed.material});
    placed.node = scene.addNode({std::move(name), transform, {}, instance});
    return placed;
}

Placed placeObject(Scene::Scene& scene, Scene::Volume taken, const Core::Transform& transform, std::string name) {
    taken.name = name;
    taken.transform = transform;
    const Scene::VolumeHandle volume = scene.addVolume(std::move(taken));
    return {.node = scene.addNode({std::move(name), transform, {}, volume})};
}

Placed placeObject(Scene::Scene& scene, Scene::GaussianCloud taken, const Core::Transform& transform, std::string name) {
    taken.name = name;
    taken.transform = transform;
    Placed placed{.cloud = scene.addGaussianCloud(std::move(taken))};
    placed.node = scene.addNode({std::move(name), transform, {}, placed.cloud});
    return placed;
}

}

Placed place(Scene::Scene& scene, TrainerResult result, const Core::Transform& transform, std::string name) {
    return std::visit([&](auto& object) { return placeObject(scene, std::move(object), transform, std::move(name)); }, result.object);
}

void removePlaced(Scene::Scene& scene, const Placed& placed) {
    scene.remove(placed.node);
    scene.remove(placed.mesh);
    scene.remove(placed.material);
    for (const Scene::TextureHandle texture : placed.textures)
        scene.remove(texture);
}

}
