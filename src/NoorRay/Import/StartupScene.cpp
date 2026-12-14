#include "NoorRay/Import/StartupScene.h"

#include <cmath>

#include "NoorRay/Import/Primitives.h"

namespace NoorRay::Import {

namespace {

//! Blender is Z-up and NoorRay is Y-up: (x, y, z) in Blender is (x, z, -y).
Core::float3 fromBlender(const Core::float3 position) {
    return {position.x, position.z, -position.y};
}

}

void StartupScene::add(Scene::Scene& scene) {
    Primitives::add(scene, Primitive::Cube, Core::Transform::fromTrs({}, {}, {2.0f, 2.0f, 2.0f}));

    Scene::Light light;
    light.name = "Light";
    light.type = Scene::LightType::Point;
    light.power = 1000.0f;
    light.radius = 0.1f;
    light.transform = Core::Transform::fromTrs(fromBlender({4.0762f, 1.0055f, 5.9039f}), {}, {1.0f, 1.0f, 1.0f});
    const Core::Transform lightTransform = light.transform;
    const Scene::LightHandle lightHandle = scene.addLight(std::move(light));
    scene.addNode({"Light", lightTransform, {}, lightHandle});

    //! Blender's camera has a 50 mm lens on a 36 mm sensor and looks at the cube from (7.36, -6.93, 4.96).
    Scene::Camera camera;
    camera.name = "Camera";
    camera.transform = Core::Transform::lookAt(fromBlender({7.3589f, -6.9258f, 4.9583f}), {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
    camera.previousTransform = camera.transform;
    camera.verticalFov = 2.0f * std::atan(0.5f * camera.sensor.height / 0.05f);
    const Core::Transform cameraTransform = camera.transform;
    const Scene::CameraHandle cameraHandle = scene.addCamera(camera);
    scene.addNode({"Camera", cameraTransform, {}, cameraHandle});
    scene.setActiveCamera(cameraHandle);

    Scene::Environment world = scene.getEnvironment();
    world.color = {0.050876f, 0.050876f, 0.050876f};
    world.strength = 1.0f;
    world.visibleToCamera = true;
    scene.setEnvironment(world);
}

}
