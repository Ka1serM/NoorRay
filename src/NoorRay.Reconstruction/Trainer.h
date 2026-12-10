#pragma once

#include <condition_variable>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "DiffRenderer/Core/Image.h"
#include "DiffRenderer/Methods/Catalog.h"
#include "DiffRenderer/Scenes/Dataset.h"
#include "DiffRenderer/Training/Loss.h"
#include "DiffRenderer/Training/Targets.h"
#include "NoorRHI/NoorRHI.h"
#include "NoorRay.Reconstruction/Alignment.h"
#include "NoorRay/Scene/GaussianCloud.h"
#include "NoorRay/Scene/Mesh.h"
#include "NoorRay/Scene/Texture.h"
#include "NoorRay/Scene/Volume.h"

namespace NoorRay::Reconstruction {

enum class Stage : std::uint8_t { Empty, Colmap, Loading, Ready, Failed };

struct TrainerStatus {
    Stage stage = Stage::Empty;
    std::string message;
    float progress = 0.0f;
    std::string method;
    bool training = false;
    int iteration = 0;
    int iterations = 0;
    double loss = 0.0;
    //! Of the last evaluation on the validation views, or on every test view after the last iteration; zero before the first.
    double psnr = 0.0;
    bool finalPsnr = false;
    double stepMilliseconds = 0.0;
    std::size_t primitives = 0;
    //! What the method adds to the scene once it trains.
    DiffRenderer::Methods::Result result = DiffRenderer::Methods::Result::None;
    //! A requested result is not ready to take yet.
    bool readingResult = false;
};

//! A render of the trainer in the RGBA8 of the display, so the UI thread only uploads it.
struct TrainerFrame {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint32_t> pixels;
};

//! A trained mesh in the space of the dataset, with the textures of its material: the base colour with alpha, then the ks values in rgb, then the normal map.
struct TrainerMesh {
    Scene::Mesh mesh;
    std::vector<Scene::Texture> textures;
    DiffRenderer::Methods::MeshShading shading = DiffRenderer::Methods::MeshShading::OcclusionRoughnessMetallic;
    //! Without textures the vertex colours are the base colour, and these are the means of the vertices.
    float transmission = 0.0f;
    float roughness = 0.5f;
    float metallic = 0.0f;
    bool translucent = false;
};

//! The Gaussians, the mesh or the volume in the space of the dataset, without a name or a transform; the volume coefficients are per scene unit.
struct TrainerResult {
    std::variant<Scene::GaussianCloud, TrainerMesh, Scene::Volume> object;
    int iteration = 0;
};

//! Turns a folder of photographs into a trained representation on its own thread, between the renders that the viewport asks for.
class Trainer {
public:
    Trainer() = default;
    ~Trainer() { close(); }
    Trainer(const Trainer&) = delete;
    Trainer& operator=(const Trainer&) = delete;

    void open(NoorRHI::Device& device, const std::filesystem::path& photos, std::string method, int iterations);
    void close();

    //! Opens the method anew, so its training starts again from the first iteration.
    void setMethod(std::string method, int iterations);
    void setTraining(bool training);
    //! The newest request replaces an older one that the thread has not rendered yet; while training, the thread renders the last camera again now and then.
    void requestFrame(const DiffRenderer::Scenes::Camera& camera);
    std::optional<TrainerFrame> takeFrame();
    //! The thread drops the request when the method has no result or has not trained yet.
    void requestResult();
    std::optional<TrainerResult> takeResult();
    TrainerStatus getStatus();
    //! Not null once the stage is Ready; the dataset does not change after that.
    const DiffRenderer::Scenes::Dataset* getDataset() const;
    //! Valid once the stage is Ready.
    const Alignment& getAlignment() const { return alignment; }

private:
    void run(std::stop_token token, std::filesystem::path photos);
    //! A NeRF synthetic folder loads directly; any other folder goes through runColmap first.
    std::expected<DiffRenderer::Scenes::Dataset, std::string> loadFolder(const std::stop_token& token, const std::filesystem::path& folder);
    bool load(std::stop_token token, const std::filesystem::path& photos);
    bool openMethod(const std::string& id, int iterations);
    bool step(int iterations);
    void evaluate(bool final);
    [[nodiscard]] std::expected<std::optional<TrainerResult>, NoorRHI::Error> convertResult();
    void readResult();
    bool render(const DiffRenderer::Scenes::Camera& camera);
    void fail(std::string message);
    void setStage(Stage stage, std::string message, float progress);

    NoorRHI::Device* device = nullptr;
    mutable std::mutex mutex;
    std::condition_variable_any wake;
    TrainerStatus status;
    std::string wantedMethod;
    int wantedIterations = 0;
    std::uint64_t methodRequest = 0;
    bool wantTraining = false;
    std::optional<DiffRenderer::Scenes::Camera> frameRequest;
    std::optional<TrainerFrame> frame;
    std::optional<TrainerResult> result;
    std::unique_ptr<DiffRenderer::Scenes::Dataset> dataset;
    Alignment alignment;

    //! The thread creates it and the close frees it, so the methods free their GPU memory while the device is open.
    std::unique_ptr<DiffRenderer::Methods::Catalog> catalog;
    DiffRenderer::Methods::Method* method = nullptr;
    std::optional<DiffRenderer::Training::Targets> targets;
    std::optional<DiffRenderer::Training::Loss> loss;
    std::vector<std::uint32_t> order;
    int iteration = 0;
    DiffRenderer::Core::Image rendered;

    std::jthread worker;
};

}
