#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "DiffRenderer/Methods/Mesh/LargeStepOptimizer.h"
#include "DiffRenderer/Methods/Mesh/SurfaceMesh.h"
#include "DiffRenderer/Methods/Mesh/TextureAtlas.h"
#include "DiffRenderer/Methods/Method.h"
#include "DiffRenderer/Methods/PathTraced/MeshTracer.h"
#include "DiffRenderer/Training/GpuAdam.h"

namespace DiffRenderer::Methods {

//! A triangle mesh with a principled BSDF in a learned environment, path traced with PRB and projective sampling (Mitsuba 3 prb_projective).
class PathTracedMesh final : public Method {
public:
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
    [[nodiscard]] std::expected<void, NoorRHI::Error> restartMoments(NoorRHI::Buffer<float>& first, NoorRHI::Buffer<float>& second, std::size_t count);
    float getSchedule() const;
    float getTargetLength() const;
    std::uint32_t getSeed() const;
    [[nodiscard]] std::expected<void, NoorRHI::Error> download(SurfaceMesh& trained, std::vector<float>& texels) const;

    NoorRHI::Device* device = nullptr;
    Settings settings;
    SurfaceMesh mesh;
    TextureAtlas atlas;
    //! Nine values per texel as TrainedMesh keeps them, saved at the close.
    std::vector<float> texture;
    MeshTracer tracer;
    LargeStepOptimizer optimizer;
    Training::GpuAdam adam;
    NoorRHI::Buffer<float> materialFirst;
    NoorRHI::Buffer<float> materialSecond;
    NoorRHI::Buffer<float> environmentFirst;
    NoorRHI::Buffer<float> environmentSecond;
    std::uint32_t materialStep = 0;
    std::uint32_t environmentStep = 0;
    int iteration = 0;
    int textureStart = -1;
    float startLength = 0.0f;
    float area = 0.0f;
};

}
