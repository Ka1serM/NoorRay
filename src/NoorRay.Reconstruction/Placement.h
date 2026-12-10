#pragma once

#include <string>
#include <vector>

#include "NoorRay.Reconstruction/Trainer.h"
#include "NoorRay/Core/Math.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Reconstruction {

//! The node of a placed result and the objects that a refresh replaces with it.
struct Placed {
    Scene::NodeHandle node;
    Scene::GaussianCloudHandle cloud;
    Scene::MeshHandle mesh;
    Scene::MaterialHandle material;
    std::vector<Scene::TextureHandle> textures;
};

//! Adds the result under one node with this transform from the dataset space to the scene.
Placed place(Scene::Scene& scene, TrainerResult result, const Core::Transform& transform, std::string name);
void removePlaced(Scene::Scene& scene, const Placed& placed);

}
