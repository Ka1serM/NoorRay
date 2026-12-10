#include <algorithm>
#include <array>
#include <charconv>
#include <concepts>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <numeric>
#include <optional>
#include <print>
#include <random>
#include <string_view>
#include <vector>

#include "DiffRenderer/Algorithms/Catalog.h"
#include "DiffRenderer/Core/ImageFile.h"
#include "DiffRenderer/Methods/Catalog.h"
#include "DiffRenderer/Methods/GaussianPly.h"
#include "DiffRenderer/Methods/GaussianSpz.h"
#include "DiffRenderer/Scenes/Dataset.h"
#include "DiffRenderer/Scenes/Orbit.h"
#include "DiffRenderer/Training/Comparison.h"
#include "DiffRenderer/Training/ComparisonReport.h"
#include "DiffRenderer/Training/Loss.h"
#include "DiffRenderer/Training/Report.h"
#include "DiffRenderer/Training/Targets.h"

namespace {

using namespace DiffRenderer;

struct Options {
    std::vector<std::string_view> algorithms;
    int iterations = 300;
    Algorithms::Settings settings;
    std::optional<std::filesystem::path> report;
    std::optional<std::string_view> dataset;
    Scenes::LoadOptions loadOptions;
    std::optional<std::string_view> scenario;
    std::vector<std::string_view> methods;
    Training::Budget budget;
    std::filesystem::path output;
    std::optional<std::filesystem::path> colmap;
    std::optional<std::filesystem::path> ply;
    std::optional<std::filesystem::path> spz;
    std::optional<std::filesystem::path> renders;
    std::uint32_t renderCount = 72;
    bool renderViews = false;
    std::uint32_t maxGaussians = 0;
    std::uint32_t shDegree = 3;
    bool list = false;
};

constexpr int progressInterval = 100;
constexpr std::uint32_t maxRenderSize = 1024;

constexpr std::string_view usage =
    "usage: diffrenderer [--list] [--algorithm <id>|all]... [--iterations <n>] [--seed <n>] [--learning-rate-scale <x>]\n"
    "                    [--no-boundary-term] [--report <file.json>]\n"
    "       diffrenderer --dataset <id> [--downscale <n>]\n"
    "       diffrenderer --scenario <dataset id or folder> [--method <id>|all]... [--iterations <n>] [--seconds <s>] [--evaluate-every <n>]\n"
    "                    [--test-stride <n>] [--downscale <n>] [--seed <n>] [--max-gaussians <n>] [--sh-degree <n>] [--out <folder>]\n"
    "       diffrenderer --colmap <folder with sparse/0, images and normals> --ply <file.ply> [--method <id>] [--iterations <n>]\n"
    "                    [--max-gaussians <n>] [--sh-degree <n>] [--downscale <n>] [--seed <n>] [--spz <file.spz>]\n"
    "                    [--renders <folder> [--render-count <n>] [--render-views]]";

template <class T>
std::optional<T> parse(const std::string_view text) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size())
        return std::nullopt;
    return value;
}

std::expected<Options, std::string> parseOptions(const int count, char** arguments) {
    Options options;
    for (int index = 1; index < count; ++index) {
        const std::string_view name = arguments[index];
        if (name == "--list") {
            options.list = true;
            continue;
        }
        if (name == "--no-boundary-term") {
            options.settings.boundaryTerm = false;
            continue;
        }
        if (name == "--render-views") {
            options.renderViews = true;
            continue;
        }
        if (index + 1 >= count)
            return std::unexpected(std::format("{} needs a value", name));
        const std::string_view value = arguments[++index];
        if (name == "--algorithm") {
            options.algorithms.push_back(value);
            continue;
        }
        if (name == "--report") {
            options.report = value;
            continue;
        }
        if (name == "--dataset") {
            options.dataset = value;
            continue;
        }
        if (name == "--scenario") {
            options.scenario = value;
            continue;
        }
        if (name == "--method") {
            options.methods.push_back(value);
            continue;
        }
        if (name == "--out") {
            options.output = value;
            continue;
        }
        if (name == "--colmap") {
            options.colmap = value;
            continue;
        }
        if (name == "--ply") {
            options.ply = value;
            continue;
        }
        if (name == "--spz") {
            options.spz = value;
            continue;
        }
        if (name == "--renders") {
            options.renders = value;
            continue;
        }
        bool parsed = false;
        if (name == "--iterations") {
            const std::optional<int> iterations = parse<int>(value);
            parsed = iterations && *iterations > 0;
            options.iterations = iterations.value_or(0);
        } else if (name == "--seed") {
            const std::optional<std::uint64_t> seed = parse<std::uint64_t>(value);
            parsed = seed.has_value();
            options.settings.seed = seed.value_or(0);
        } else if (name == "--learning-rate-scale") {
            const std::optional<float> scale = parse<float>(value);
            parsed = scale && *scale > 0.0f;
            options.settings.learningRateScale = scale.value_or(0.0f);
        } else if (name == "--downscale") {
            const std::optional<std::uint32_t> downscale = parse<std::uint32_t>(value);
            parsed = downscale && *downscale > 0;
            options.loadOptions.downscale = downscale.value_or(0);
        } else if (name == "--seconds") {
            const std::optional<double> seconds = parse<double>(value);
            parsed = seconds && *seconds >= 0.0;
            options.budget.seconds = seconds.value_or(0.0);
        } else if (name == "--evaluate-every") {
            const std::optional<int> interval = parse<int>(value);
            parsed = interval && *interval >= 0;
            options.budget.evaluateEvery = interval.value_or(0);
        } else if (name == "--test-stride") {
            const std::optional<std::uint32_t> stride = parse<std::uint32_t>(value);
            parsed = stride && *stride > 0;
            options.budget.testStride = stride.value_or(1);
        } else if (name == "--max-gaussians") {
            const std::optional<std::uint32_t> cap = parse<std::uint32_t>(value);
            parsed = cap && *cap > 0;
            options.maxGaussians = cap.value_or(0);
        } else if (name == "--sh-degree") {
            const std::optional<std::uint32_t> degree = parse<std::uint32_t>(value);
            parsed = degree && *degree <= 3;
            options.shDegree = degree.value_or(0);
        } else if (name == "--render-count") {
            const std::optional<std::uint32_t> renderCount = parse<std::uint32_t>(value);
            parsed = renderCount && *renderCount > 0;
            options.renderCount = renderCount.value_or(0);
        } else {
            return std::unexpected(std::format("unknown option {}", name));
        }
        if (!parsed)
            return std::unexpected(std::format("{} has the invalid value {}", name, value));
    }
    return options;
}

std::expected<std::vector<Algorithms::Algorithm*>, std::string> select(const Algorithms::Catalog& catalog, const std::vector<std::string_view>& ids) {
    if (ids.empty() || std::ranges::find(ids, "all") != ids.end())
        return std::vector<Algorithms::Algorithm*>(catalog.getAll().begin(), catalog.getAll().end());
    std::vector<Algorithms::Algorithm*> selected;
    for (const std::string_view id : ids) {
        Algorithms::Algorithm* algorithm = catalog.find(id);
        if (!algorithm)
            return std::unexpected(std::format("unknown algorithm {}; --list shows the ids", id));
        selected.push_back(algorithm);
    }
    return selected;
}

std::expected<std::vector<Methods::Method*>, std::string> selectMethods(const Methods::Catalog& catalog, const std::vector<std::string_view>& ids,
                                                                        const Scenes::Kind kind) {
    std::vector<Methods::Method*> selected;
    if (ids.empty() || std::ranges::find(ids, "all") != ids.end()) {
        for (Methods::Method* method : catalog.getAll())
            if (method->supports(kind))
                selected.push_back(method);
    } else {
        for (const std::string_view id : ids) {
            Methods::Method* method = catalog.find(id);
            if (!method)
                return std::unexpected(std::format("unknown method {}; --list shows the ids", id));
            selected.push_back(method);
        }
    }
    if (selected.empty())
        return std::unexpected("no method of the catalog supports this scenario");
    return selected;
}

template <typename MeshMethod>
    requires std::derived_from<MeshMethod, Methods::Method>
std::expected<void, std::string> writeMesh(const MeshMethod& method, const std::filesystem::path& output, const std::string_view name) {
    const std::filesystem::path path = output / Training::Comparison::getRenderFolder(method) / name;
    if (std::expected<void, std::string> written = method.writeMesh(path); !written)
        return written;
    std::println("wrote the {} mesh to {}", method.getDescription().id, path.string());
    return {};
}

int runScenario(const Options& options) {
    const std::filesystem::path folder(*options.scenario);
    const std::expected<Scenes::Dataset, std::string> dataset = std::filesystem::is_directory(folder)
                                                                    ? Scenes::loadSyntheticFolder(folder, options.loadOptions)
                                                                    : Scenes::loadDataset(*options.scenario, DIFFRENDERER_DATA_ROOT, options.loadOptions);
    if (!dataset) {
        std::println(stderr, "{}", dataset.error());
        return 1;
    }
    const Methods::Catalog catalog;
    const std::expected<std::vector<Methods::Method*>, std::string> methods = selectMethods(catalog, options.methods, dataset->kind);
    if (!methods) {
        std::println(stderr, "{}", methods.error());
        return 2;
    }
    NoorRHI::Device device;
    if (std::expected<void, NoorRHI::Error> opened = device.open({.needs = {.adapterLimits = true, .indirectDraws = true, .optionalFeatures = true}});
        !opened) {
        std::println(stderr, "the GPU device does not open: {}", opened.error().message);
        return 1;
    }
    Training::Budget budget = options.budget;
    budget.iterations = options.iterations;
    const Methods::Settings settings{.seed = options.settings.seed,
                                     .learningRateScale = options.settings.learningRateScale,
                                     .iterations = budget.iterations,
                                     .boundaryTerm = options.settings.boundaryTerm,
                                     .maxGaussians = options.maxGaussians,
                                     .shDegree = options.shDegree};
    Training::Comparison comparison;
    if (std::expected<void, NoorRHI::Error> opened = comparison.open(device, *dataset, *methods, budget, settings, options.output); !opened) {
        std::println(stderr, "{}", opened.error().message);
        return 1;
    }
    std::println("{}: {} train, {} validation, {} test views, {} start points; {} methods", dataset->name, dataset->train.size(), dataset->validation.size(),
                 dataset->test.size(), dataset->points.positions.size(), methods->size());
    while (!comparison.isFinished()) {
        const std::size_t current = comparison.getCurrentIndex();
        if (std::expected<void, NoorRHI::Error> stepped = comparison.step(); !stepped) {
            std::println(stderr, "{}", stepped.error().message);
            return 1;
        }
        if (comparison.getCurrentIndex() == current)
            continue;
        const Training::MethodResult& result = comparison.getResults()[current];
        std::println("{}: {} iterations in {:.1f} s, test PSNR {:.2f} dB", result.method->getDescription().id, result.getIterations(), result.trainSeconds,
                     result.evaluations.back().psnr);
    }
    std::print("\n{}", Training::getComparisonTable(comparison));
    if (options.output.empty())
        return 0;
    if (std::expected<void, NoorRHI::Error> written = Training::writeComparisonReport(comparison); !written) {
        std::println(stderr, "{}", written.error().message);
        return 1;
    }
    std::println("wrote the report and the renders to {}", options.output.string());
    const auto isTrained = [&](const Methods::Method& method) { return std::ranges::contains(*methods, catalog.find(method.getDescription().id)); };
    if (isTrained(catalog.getSdfGrid()))
        if (std::expected<void, std::string> written = writeMesh(catalog.getSdfGrid(), options.output, "mesh.ply"); !written) {
            std::println(stderr, "{}", written.error());
            return 1;
        }
    if (isTrained(catalog.getMeshRasterization()))
        if (std::expected<void, std::string> written = writeMesh(catalog.getMeshRasterization(), options.output, "mesh.obj"); !written) {
            std::println(stderr, "{}", written.error());
            return 1;
        }
    if (isTrained(catalog.getPathTracedMesh()))
        if (std::expected<void, std::string> written = writeMesh(catalog.getPathTracedMesh(), options.output, "mesh.obj"); !written) {
            std::println(stderr, "{}", written.error());
            return 1;
        }
    return 0;
}

std::expected<void, std::string> writeRender(Methods::Method& method, const Scenes::Camera& camera, const Core::Image::Encoding encoding, Core::Image& image,
                                             const std::filesystem::path& path) {
    if (image.getWidth() != camera.width || image.getHeight() != camera.height)
        image = Core::Image(camera.width, camera.height);
    image.setEncoding(encoding);
    if (std::expected<void, NoorRHI::Error> rendered = method.render(camera, image); !rendered)
        return std::unexpected(std::format("{} does not render: {}", path.string(), rendered.error().message));
    return Core::savePng(image, path);
}

std::expected<void, std::string> writeRenders(Methods::Method& method, const Scenes::Dataset& dataset, const Options& options) {
    const std::filesystem::path& folder = *options.renders;
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    if (error)
        return std::unexpected(std::format("{} cannot be created: {}", folder.string(), error.message()));
    const std::expected<std::vector<Scenes::Camera>, std::string> orbit = Scenes::makeOrbit(dataset, options.renderCount, maxRenderSize);
    if (!orbit)
        return std::unexpected(orbit.error());
    Core::Image image;
    const Core::Image::Encoding encoding = dataset.train.front().image.getEncoding();
    for (std::size_t index = 0; index < orbit->size(); ++index)
        if (std::expected<void, std::string> written = writeRender(method, (*orbit)[index], encoding, image, folder / std::format("orbit_{:03}.png", index));
            !written)
            return written;
    if (!options.renderViews)
        return {};
    for (const Scenes::View& view : dataset.train) {
        std::string name = std::filesystem::path(view.name).replace_extension().generic_string();
        std::ranges::replace(name, '/', '_');
        if (std::expected<void, std::string> written =
                writeRender(method, view.camera, view.image.getEncoding(), image, folder / std::format("view_{}.png", name));
            !written)
            return written;
    }
    return {};
}

//! Trains one method on all views of a COLMAP folder without a test split and writes the Gaussians, as a pipeline calls it.
int trainColmap(const Options& options) {
    const std::filesystem::path& folder = *options.colmap;
    const std::filesystem::path model = std::filesystem::exists(folder / "sparse" / "0") ? folder / "sparse" / "0" : folder / "sparse";
    const std::filesystem::path normals = std::filesystem::exists(folder / "normals") ? folder / "normals" : std::filesystem::path();
    Scenes::LoadOptions loadOptions = options.loadOptions;
    loadOptions.testInterval = 0;
    const std::expected<Scenes::Dataset, std::string> dataset = Scenes::loadColmap(model, folder / "images", normals, loadOptions);
    if (!dataset) {
        std::println(stderr, "{}", dataset.error());
        return 1;
    }
    if (options.methods.size() > 1 || !options.ply || (options.renderViews && !options.renders)) {
        std::println(stderr, "--colmap trains one method and needs --ply, and --render-views needs --renders\n{}", usage);
        return 2;
    }
    const Methods::Catalog catalog;
    Methods::Method* method = catalog.find(options.methods.empty() ? "3dgs-mcmc" : options.methods.front());
    if (!method) {
        std::println(stderr, "unknown method; --list shows the ids");
        return 2;
    }
    NoorRHI::Device device;
    if (std::expected<void, NoorRHI::Error> opened = device.open({.needs = {.adapterLimits = true, .indirectDraws = true, .optionalFeatures = true}});
        !opened) {
        std::println(stderr, "the GPU device does not open: {}", opened.error().message);
        return 1;
    }
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    for (const Scenes::View& view : dataset->train) {
        width = std::max(width, view.camera.width);
        height = std::max(height, view.camera.height);
    }
    Training::Targets targets;
    Training::Loss loss;
    const Methods::Settings settings{.seed = options.settings.seed,
                                     .learningRateScale = options.settings.learningRateScale,
                                     .iterations = options.iterations,
                                     .boundaryTerm = options.settings.boundaryTerm,
                                     .maxGaussians = options.maxGaussians,
                                     .shDegree = options.shDegree};
    for (std::expected<void, NoorRHI::Error> step : {targets.open(device, *dataset), loss.open(device, width, height, Training::LossKind::L1SsimEdges)})
        if (!step) {
            std::println(stderr, "{}", step.error().message);
            return 1;
        }
    if (std::expected<void, NoorRHI::Error> opened = method->open(device, *dataset, settings); !opened) {
        std::println(stderr, "{} does not open: {}", method->getDescription().id, opened.error().message);
        return 1;
    }
    std::println("{}: {} views, {} points, {} iterations of {}", folder.string(), dataset->train.size(), dataset->points.positions.size(), options.iterations,
                 method->getDescription().id);
    std::vector<std::size_t> order(targets.getCount());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 random(options.settings.seed);
    double lossSum = 0.0;
    int lossCount = 0;
    for (int iteration = 0; iteration < options.iterations; ++iteration) {
        if (iteration % static_cast<int>(order.size()) == 0)
            std::ranges::shuffle(order, random);
        const std::expected<double, NoorRHI::Error> value = method->step(targets.get(order[static_cast<std::size_t>(iteration) % order.size()]), loss);
        if (!value) {
            std::println(stderr, "iteration {} failed: {}", iteration + 1, value.error().message);
            return 1;
        }
        lossSum += *value;
        ++lossCount;
        if ((iteration + 1) % progressInterval != 0 && iteration + 1 != options.iterations)
            continue;
        std::println("iter {}/{} loss {:.5f} gaussians {}", iteration + 1, options.iterations, lossSum / lossCount, method->getStatistics().primitives);
        std::fflush(stdout);
        lossSum = 0.0;
        lossCount = 0;
    }
    const std::expected<std::optional<Methods::TrainedGaussians>, NoorRHI::Error> gaussians = method->readGaussians();
    if (!gaussians || !*gaussians) {
        std::println(stderr, "{} has no Gaussians to write", method->getDescription().id);
        return 1;
    }
    if (std::expected<void, std::string> written = Methods::writeGaussianPly(**gaussians, *options.ply); !written) {
        std::println(stderr, "{}", written.error());
        return 1;
    }
    std::println("wrote {} Gaussians to {}", (*gaussians)->opacities.size(), options.ply->string());
    if (options.spz) {
        if (std::expected<void, std::string> written = Methods::writeGaussianSpz(**gaussians, *options.spz); !written) {
            std::println(stderr, "{}", written.error());
            return 1;
        }
        std::println("wrote {} Gaussians to {}", (*gaussians)->opacities.size(), options.spz->string());
    }
    if (!options.renders)
        return 0;
    if (std::expected<void, std::string> written = writeRenders(*method, *dataset, options); !written) {
        std::println(stderr, "{}", written.error());
        return 1;
    }
    std::println("wrote the renders to {}", options.renders->string());
    return 0;
}

void drawPoints(const Scenes::PointCloud& points, const Scenes::Camera& camera, Core::Image& image) {
    const std::span<float> pixels = image.getPixels();
    const auto& [first, second, third] = camera.worldToCamera;
    for (std::size_t index = 0; index < points.positions.size(); ++index) {
        const NoorRHI::float3 p = points.positions[index];
        const float depth = third.x * p.x + third.y * p.y + third.z * p.z + third.w;
        if (depth <= 0.0f)
            continue;
        const float u = camera.intrinsics.x * (first.x * p.x + first.y * p.y + first.z * p.z + first.w) / depth + camera.intrinsics.z;
        const float v = camera.intrinsics.y * (second.x * p.x + second.y * p.y + second.z * p.z + second.w) / depth + camera.intrinsics.w;
        if (u < 0.0f || v < 0.0f || u >= static_cast<float>(camera.width) || v >= static_cast<float>(camera.height))
            continue;
        const std::size_t pixel = static_cast<std::size_t>(v) * camera.width + static_cast<std::size_t>(u);
        const NoorRHI::float3 color = points.colors[index];
        pixels[pixel * 3] = color.x;
        pixels[pixel * 3 + 1] = color.y;
        pixels[pixel * 3 + 2] = color.z;
    }
}

int checkDataset(const std::string_view id, const Scenes::LoadOptions& loadOptions) {
    const std::filesystem::path dataRoot = DIFFRENDERER_DATA_ROOT;
    const std::expected<Scenes::Dataset, std::string> dataset = Scenes::loadDataset(id, dataRoot, loadOptions);
    if (!dataset) {
        std::println(stderr, "{}", dataset.error());
        return 1;
    }
    const Scenes::View& view = dataset->train.front();
    const NoorRHI::float3 center = dataset->center;
    std::println("{}: {} train, {} test views of {}x{}, {} points, centre ({:.3f}, {:.3f}, {:.3f}), extent {:.3f}", dataset->name, dataset->train.size(),
                 dataset->test.size(), view.image.getWidth(), view.image.getHeight(), dataset->points.positions.size(), center.x, center.y, center.z,
                 dataset->extent);
    const std::filesystem::path imagePath = std::filesystem::path("/var/tmp") / std::format("{}-train.png", id);
    Core::Image overlay = view.image;
    drawPoints(dataset->points, view.camera, overlay);
    const std::filesystem::path overlayPath = std::filesystem::path("/var/tmp") / std::format("{}-points.png", id);
    const std::array<std::pair<const Core::Image*, std::filesystem::path>, 2> outputs{{{&view.image, imagePath}, {&overlay, overlayPath}}};
    for (const auto& [image, path] : outputs)
        if (std::expected<void, std::string> saved = Core::savePng(*image, path); !saved) {
            std::println(stderr, "{}", saved.error());
            return 1;
        }
    std::println("wrote {} and {}", imagePath.string(), overlayPath.string());
    return 0;
}

}

int main(const int count, char** arguments) {
    const std::expected<Options, std::string> options = parseOptions(count, arguments);
    if (!options) {
        std::println(stderr, "{}\n{}", options.error(), usage);
        return 2;
    }
    if (options->dataset)
        return checkDataset(*options->dataset, options->loadOptions);
    if (options->scenario)
        return runScenario(*options);
    if (options->colmap)
        return trainColmap(*options);
    Algorithms::Catalog catalog;
    if (options->list) {
        for (const Algorithms::Algorithm* algorithm : catalog.getAll()) {
            const Algorithms::Description& description = algorithm->getDescription();
            std::println("{:<22} {} ({}), reference: {}", description.id, description.name, description.representation, description.reference);
        }
        for (const Methods::Method* method : Methods::Catalog().getAll()) {
            const Methods::Description& description = method->getDescription();
            std::println("method {:<15} {} ({} + {}), reference: {}", description.id, description.name, description.representation, description.renderer,
                         description.reference);
        }
        return 0;
    }
    const std::expected<std::vector<Algorithms::Algorithm*>, std::string> selected = select(catalog, options->algorithms);
    if (!selected) {
        std::println(stderr, "{}", selected.error());
        return 2;
    }
    NoorRHI::Device device;
    if (std::expected<void, NoorRHI::Error> opened = device.open({.needs = {.adapterLimits = true, .indirectDraws = true, .optionalFeatures = true}});
        !opened) {
        std::println(stderr, "the GPU device does not open: {}", opened.error().message);
        return 1;
    }
    std::vector<Training::Run> runs(selected->size());
    std::vector<const Training::Run*> finished;
    for (std::size_t index = 0; index < runs.size(); ++index) {
        Algorithms::Algorithm& algorithm = *(*selected)[index];
        Training::Run& run = runs[index];
        std::println("{}: {} iterations", algorithm.getDescription().name, options->iterations);
        if (std::expected<void, NoorRHI::Error> opened = run.open(algorithm, device, options->settings); !opened) {
            std::println(stderr, "{} does not open: {}", algorithm.getDescription().id, opened.error().message);
            return 1;
        }
        for (int iteration = 0; iteration < options->iterations; ++iteration)
            if (std::expected<void, NoorRHI::Error> stepped = run.step(); !stepped) {
                std::println(stderr, "{} failed at iteration {}: {}", algorithm.getDescription().id, iteration, stepped.error().message);
                return 1;
            }
        finished.push_back(&run);
    }
    std::print("\n{}", Training::getReportTable(finished));
    if (!options->report)
        return 0;
    if (std::expected<void, NoorRHI::Error> written = Training::writeReport(*options->report, finished); !written) {
        std::println(stderr, "{}", written.error().message);
        return 1;
    }
    std::println("wrote {}", options->report->string());
    return 0;
}
