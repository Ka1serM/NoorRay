#pragma once

#include <cstdint>
#include <optional>

#include "DiffRenderer/Scenes/Dataset.h"
#include "NoorRay/Core/Math.h"

namespace NoorRay::Reconstruction {

//! The world of a synthetic dataset is the Z-up Blender world that the NoorRay exporter turns Y up; a COLMAP world gets the fit of the cameras.
enum class DatasetFrame : std::uint8_t { Blender, FittedToCameras };

//! Places the dataset world in the scene. A fit to the cameras makes the mean up of the photographs +y, the centre of the cameras the origin, and their radius four units.
class Alignment {
public:
    Alignment() = default;
    Alignment(const DiffRenderer::Scenes::Dataset& dataset, DatasetFrame frame);

    //! The method's camera for a scene camera, at this image size.
    DiffRenderer::Scenes::Camera toMethod(const Core::Transform& cameraToWorld, float verticalFov, std::uint32_t width, std::uint32_t height) const;
    //! The scene transform of a camera of the dataset, which looks along -z with y up.
    Core::Transform toScene(const DiffRenderer::Scenes::Camera& camera) const;
    //! The scene transform of the whole dataset space.
    Core::Transform getDatasetToScene() const;
    //! The scene units of one dataset unit.
    float getScale() const { return scale; }
    static float getVerticalFov(const DiffRenderer::Scenes::Camera& camera);
    Core::Bounds getCameraBounds(const DiffRenderer::Scenes::Dataset& dataset) const;

private:
    Core::float3 toSceneVector(Core::float3 vector) const;
    Core::float3 toMethodVector(Core::float3 vector) const;

    //! The rows of the rotation from the COLMAP world to the scene.
    Core::float3 rows[3]{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    Core::float3 center{};
    float scale = 1.0f;
};

}
