#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "DiffRenderer/Methods/Mesh/LargeStepOptimizer.h"
#include "DiffRenderer/Methods/Mesh/MeshRasterizer.h"
#include "DiffRenderer/Methods/Mesh/SurfaceMesh.h"
#include "DiffRenderer/Methods/Mesh/TextureAtlas.h"
#include "DiffRenderer/Methods/Mesh/TrainableLight.h"
#include "DiffRenderer/Methods/Method.h"
#include "DiffRenderer/Training/GpuAdam.h"

namespace DiffRenderer::Methods {

//! nvdiffrec on a triangle mesh: remeshing with large steps and vertex materials, then PBR textures and a learned environment light.
class MeshRasterization final : public Method {
public:
    //! The settings of the nerf configurations of nvdiffrec that differ between the scenes.
    struct SceneConfig {
        //! The learning rates of the first and the second pass; the second pass also moves the vertices with it.
        float firstRate = 0.03f;
        float secondRate = 0.01f;
        float minimumRoughness = 0.08f;
        std::uint32_t layers = 1;
        float laplaceScale = 10000.0f;
        bool relativeLaplace = true;
        bool lockLight = false;
    };

    //! The configuration of nvdiffrec for the dataset, or its defaults.
    static SceneConfig findSceneConfig(std::string_view datasetId);

    const Description& getDescription() const override;
    std::expected<void, NoorRHI::Error> open(NoorRHI::Device& device, const Scenes::Dataset& dataset, const Settings& settings) override;
    std::expected<double, NoorRHI::Error> step(const Target& target, Training::Loss& loss) override;
    std::expected<void, NoorRHI::Error> render(const Scenes::Camera& camera, Core::Image& image) override;
    Statistics getStatistics() const override;
    std::expected<std::optional<TrainedMesh>, NoorRHI::Error> readMesh() override;
    void close() override;
    //! Writes the trained mesh as a textured OBJ; works after the close too.
    [[nodiscard]] std::expected<void, std::string> writeMesh(const std::filesystem::path& path) const;

private:
    [[nodiscard]] std::expected<void, NoorRHI::Error> setMesh();
    [[nodiscard]] std::expected<void, NoorRHI::Error> remesh();
    [[nodiscard]] std::expected<void, NoorRHI::Error> startTexture();
    [[nodiscard]] std::expected<void, NoorRHI::Error> restartMaterialMoments(std::size_t count);
    [[nodiscard]] std::expected<void, NoorRHI::Error> restartPositionMoments();
    int getPassIteration() const;
    int getPassLength() const;
    //! lr_schedule of nvdiffrec in the current pass: a linear warmup, then 10^(-iteration / pass length), a tenth at the end of the pass.
    float getSchedule() const;
    MeshRasterizing::Weights getWeights(const Target& target) const;
    //! The trained mesh and the finest texture level with the ten values of each texel.
    [[nodiscard]] std::expected<void, NoorRHI::Error> download(SurfaceMesh& trained, std::vector<float>& texels) const;
    [[nodiscard]] std::expected<void, std::string> writeTrainedMesh(const SurfaceMesh& trained, std::span<const float> texels,
                                                                    const std::filesystem::path& path) const;
    float getTargetLength() const;

    NoorRHI::Device* device = nullptr;
    Settings settings;
    SceneConfig config;
    NoorRHI::float3 background{};
    std::mt19937 random;
    SurfaceMesh mesh;
    TextureAtlas atlas;
    std::vector<float> texture;
    MeshRasterizer rasterizer;
    LargeStepOptimizer optimizer;
    TrainableLight light;
    Training::GpuAdam materialAdam;
    NoorRHI::Buffer<float> materialFirst;
    NoorRHI::Buffer<float> materialSecond;
    NoorRHI::Buffer<float> positionFirst;
    NoorRHI::Buffer<float> positionSecond;
    std::uint32_t materialStep = 0;
    std::uint32_t positionStep = 0;
    bool lightBuilt = false;
    int iteration = 0;
    //! The first iteration of the textured pass, or -1 in the first pass.
    int textureStart = -1;
    float startLength = 0.0f;
    float area = 0.0f;
};

}
