#pragma once

#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Import {

//! Blender's startup scene: a 2 m cube, the camera and the 1000 W point light at Blender's places, in a grey world that the camera sees.
class StartupScene {
public:
    static void add(Scene::Scene& scene);
};

}
