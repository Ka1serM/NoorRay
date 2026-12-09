#include "DiffRenderer/Methods/GaussianSplatting/GaussianSplatting.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <span>
#include <utility>

#include "RefinedSplatting.slang.h"
#include "TileSplatting.slang.h"

namespace DiffRenderer::Methods {
namespace Profiling {
inline std::array<NoorRHI::TimestampQuery, 9> queries;
inline std::array<double, 9> totals{};
inline const char* names[9] = {
    "project+depthsort+scan", "duplicate+tilesort+ranges", "blend", "loss", "blendBackward", "preprocessBackward", "adam+update", "expose/normals", "total"};
inline int steps = 0;
inline bool on = false;
inline void open(NoorRHI::Device& d) {
    if (on)
        return;
    for (auto& q : queries)
        static_cast<void>(q.open(d));
    on = true;
}
inline void collect() {
    for (int i = 0; i < 9; ++i)
        totals[i] += queries[i].getMilliseconds();
    if (++steps % 500 == 0) {
        std::fprintf(stderr, "PROF %d steps:", steps);
        for (int i = 0; i < 9; ++i)
            std::fprintf(stderr, " %s=%.3f", names[i], totals[i] / steps);
        std::fprintf(stderr, "\n");
    }
}
}

using namespace NoorRHI;

namespace {

const Description description{
    .id = "3dgs",
    .name = "3D Gaussian Splatting",
    .representation = "3D Gaussians, SH degree 3",
    .renderer = "tile-based splatting",
    .discontinuities = "none: every Gaussian is smooth; occlusion acts through the alpha blending",
    .reference = "Kerbl et al. 2023, diff-gaussian-rasterization",
    .scene = true,
    .object = true,
    .volume = true,
};

const Description refinedDescription{
    .id = "3dgs-mcmc",
    .name = "3D Gaussian Splatting MCMC",
    .representation = "3D Gaussians up to a cap, SH degree 3",
    .renderer = "tile-based splatting with the Mip-Splatting filter",
    .discontinuities = "none: every Gaussian is smooth; occlusion acts through the alpha blending",
    .reference = "Kheradmand et al. 2024, Yu et al. 2024, the LichtFeld Studio preset of the WinterSchool pipeline",
    .scene = true,
    .object = true,
    .volume = true,
};

constexpr std::uint32_t tileSize = 8;
constexpr std::uint32_t bucketSize = 32;
constexpr std::uint32_t poseStride = 6;
constexpr std::uint32_t exposureStride = 3;
constexpr std::uint32_t sumCount = 15;
constexpr float rotationLearningRate = 1.745e-4f;
constexpr float translationLearningRate = 5e-4f;
constexpr float poseDecayOctaves = 7.0f;
constexpr float exposureLearningRate = 2e-3f;
constexpr float normalWeight = 0.005f;
constexpr float minNormalAlpha = 1e-3f;
constexpr float minPriorLength = 0.5f;
constexpr std::uint32_t maxInstances = 65535u * 4096u;
constexpr double instanceGrowth = 1.5;
constexpr double instanceFill = 0.8;

std::uint32_t getTileCount(const std::uint32_t size) {
    return (size + tileSize - 1) / tileSize;
}

std::uint32_t grown(const std::uint64_t needed, const double factor, const std::uint64_t limit) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(static_cast<std::uint64_t>(static_cast<double>(needed) * factor) + 1, limit));
}

std::uint32_t toByte(const float value) {
    return static_cast<std::uint32_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
}

TileSplatting::View getView(const Scenes::Camera& camera, const float4 background) {
    return {{camera.worldToCamera[0], camera.worldToCamera[1], camera.worldToCamera[2]},
            camera.intrinsics,
            background,
            camera.width,
            camera.height,
            getTileCount(camera.width),
            getTileCount(camera.height)};
}

}

const Description& GaussianSplatting::getDescription() const {
    return variant == SplattingVariant::Refined ? refinedDescription : description;
}

std::expected<void, Error> GaussianSplatting::open(Device& target, const Scenes::Dataset& dataset, const Settings& chosen) {
    close();
    device = &target;
    if (std::expected<void, Error> opened = model.open(target, dataset, chosen, variant); !opened)
        return opened;
    iterations = chosen.iterations;
    random.seed(static_cast<std::uint32_t>(chosen.seed));
    background = {dataset.background.x, dataset.background.y, dataset.background.z, 0.0f};
    for (const auto* views : {&dataset.train, &dataset.test})
        for (const Scenes::View& view : *views) {
            maxPixels = std::max(maxPixels, view.camera.width * view.camera.height);
            maxTiles = std::max(maxTiles, getTileCount(view.camera.width) * getTileCount(view.camera.height));
        }
    if (std::expected<void, Error> opened = openPipelines(); !opened)
        return opened;
    if (std::expected<void, Error> opened = openWorkBuffers(model.getCapacity()); !opened)
        return opened;
    for (std::expected<void, Error> step :
         {instanceCounts.open(target, 2), instanceTotalReadbacks[0].open(target, 1), instanceTotalReadbacks[1].open(target, 1),
          ranges.open(target, std::size_t{maxTiles} * 2), image.open(target, std::size_t{maxPixels} * 3), finalTransmittance.open(target, maxPixels),
          lastContributors.open(target, maxPixels), imageGradient.open(target, std::size_t{maxPixels} * 3),
          imageReadback.open(target, std::size_t{maxPixels} * 3)})
        if (!step)
            return step;
    if (variant == SplattingVariant::Refined)
        if (std::expected<void, Error> opened = openRefinement(dataset); !opened)
            return opened;
    return openInstanceBuffers(grown(model.getCount(), 64.0, maxInstances));
}

std::expected<void, Error> GaussianSplatting::openRefinement(const Scenes::Dataset& dataset) {
    const auto views = static_cast<std::uint32_t>(std::max<std::size_t>(dataset.train.size(), 1));
    for (std::expected<void, Error> step :
         {adam.open(*device), normalImage.open(*device, std::size_t{maxPixels} * 3), normalGradient.open(*device, std::size_t{maxPixels} * 3),
          frame.open(*device, 1), sums.open(*device, sumCount), poses.open(*device, poseStride, views), exposures.open(*device, exposureStride, views)})
        if (!step)
            return step;
    normalTargets.resize(dataset.train.size());
    normalScales.assign(dataset.train.size(), 0.0f);
    std::vector<uint> packed;
    for (std::size_t index = 0; index < dataset.train.size(); ++index) {
        const Scenes::View& view = dataset.train[index];
        if (view.normals.empty())
            continue;
        const std::size_t pixels = view.normals.size() / 3;
        packed.assign(pixels, 0);
        double alphaSum = 0.0;
        for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
            const std::span<const float> normal = std::span(view.normals).subspan(pixel * 3, 3);
            if (std::hypot(normal[0], normal[1], normal[2]) < minPriorLength)
                continue;
            packed[pixel] = toByte(normal[0] * 0.5f + 0.5f) | toByte(normal[1] * 0.5f + 0.5f) << 8 | toByte(normal[2] * 0.5f + 0.5f) << 16 | 255u << 24;
            const float alpha = view.alpha.empty() ? 1.0f : view.alpha[pixel];
            if (alpha >= minNormalAlpha)
                alphaSum += alpha;
        }
        normalScales[index] = static_cast<float>(normalWeight / std::max(alphaSum, 1.0));
        if (std::expected<void, Error> opened = normalTargets[index].open(*device, pixels); !opened)
            return opened;
        if (std::expected<void, Error> uploaded = normalTargets[index].upload(std::span<const uint>(packed)); !uploaded)
            return uploaded;
    }
    return {};
}

std::expected<void, Error> GaussianSplatting::openPipelines() {
    using Shaders = std::array<std::pair<ComputePipeline*, const Shader*>, 9>;
    const bool refinedVariant = variant == SplattingVariant::Refined;
    const Shaders shaders = refinedVariant ? Shaders{{{&preprocess, &RefinedSplatting::preprocess},
                                                      {&gatherTiles, &RefinedSplatting::gatherTiles},
                                                      {&countInstances, &RefinedSplatting::countInstances},
                                                      {&duplicateKeys, &RefinedSplatting::duplicateKeys},
                                                      {&clearRanges, &RefinedSplatting::clearRanges},
                                                      {&identifyRanges, &RefinedSplatting::identifyRanges},
                                                      {&blend, &RefinedSplatting::blend},
                                                      {&blendBackward, &RefinedSplatting::blendBackward},
                                                      {&preprocessBackward, &RefinedSplatting::preprocessBackward}}}
                                           : Shaders{{{&preprocess, &TileSplatting::preprocess},
                                                      {&gatherTiles, &TileSplatting::gatherTiles},
                                                      {&countInstances, &TileSplatting::countInstances},
                                                      {&duplicateKeys, &TileSplatting::duplicateKeys},
                                                      {&clearRanges, &TileSplatting::clearRanges},
                                                      {&identifyRanges, &TileSplatting::identifyRanges},
                                                      {&blend, &TileSplatting::blend},
                                                      {&blendBackward, &TileSplatting::blendBackward},
                                                      {&preprocessBackward, &TileSplatting::preprocessBackward}}};
    for (auto [pipeline, shader] : shaders)
        if (std::expected<void, Error> opened = pipeline->open(*device, *shader); !opened)
            return opened;
    if (!refinedVariant)
        return {};
    for (auto [pipeline, shader] : std::array<std::pair<ComputePipeline*, const Shader*>, 5>{{{&begin, &RefinedSplatting::begin},
                                                                                              {&expose, &RefinedSplatting::expose},
                                                                                              {&normalLoss, &RefinedSplatting::normalLoss},
                                                                                              {&exposeBackward, &RefinedSplatting::exposeBackward},
                                                                                              {&finish, &RefinedSplatting::finish}}})
        if (std::expected<void, Error> opened = pipeline->open(*device, *shader); !opened)
            return opened;
    return {};
}

std::expected<void, Error> GaussianSplatting::openWorkBuffers(const std::uint32_t chosen) {
    workCapacity = chosen;
    const std::size_t size = workCapacity;
    const bool refinedVariant = variant == SplattingVariant::Refined;
    for (std::expected<void, Error> step :
         {projected.open(*device, size), conics.open(*device, size), colors.open(*device, size * 3), tilesTouched.open(*device, size),
          offsets.open(*device, size), splatGradients.open(*device, size * (refinedVariant ? 12 : 9)), scan.open(*device, size), depthKeys.open(*device, size),
          depthOrder.open(*device, size), depthSort.open(*device, size)})
        if (!step)
            return step;
    if (!refinedVariant)
        return {};
    return normals.open(*device, size * 3);
}

std::expected<void, Error> GaussianSplatting::openInstanceBuffers(const std::uint32_t chosen) {
    instanceCapacity = chosen;
    if (std::expected<void, Error> opened = keys.open(*device, instanceCapacity); !opened)
        return opened;
    if (std::expected<void, Error> opened = values.open(*device, instanceCapacity); !opened)
        return opened;
    const std::size_t buckets = instanceCapacity / bucketSize + maxTiles + 1;
    if (std::expected<void, Error> opened = checkpoints.open(*device, buckets * tileSize * tileSize * (variant == SplattingVariant::Refined ? 2 : 1)); !opened)
        return opened;
    return sort.open(*device, instanceCapacity);
}

std::expected<void, Error> GaussianSplatting::submit(CommandList&& list) const {
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device->wait(*token);
}

TileSplatting::Parameters GaussianSplatting::getPointers(Buffer<float> GaussianModel::GroupBuffers::* member) const {
    const auto get = [&](const GaussianModel::Group group) { return (model.getGroup(group).*member).getPtr(); };
    return {get(GaussianModel::Means),     get(GaussianModel::FeaturesDc), get(GaussianModel::FeaturesRest),
            get(GaussianModel::Opacities), get(GaussianModel::Scales),     get(GaussianModel::Rotations)};
}

TileSplatting::Refinement GaussianSplatting::getRefinement(const Target* trained) const {
    if (variant != SplattingVariant::Refined)
        return {};
    const std::uint32_t view = trained ? trained->index : 0;
    const bool prior = trained && view < normalTargets.size() && normalTargets[view];
    return {poses.getValues(view),
            poses.getGradient(),
            exposures.getValues(view),
            exposures.getGradient(),
            sums.getPtr(),
            prior     ? normalTargets[view].getPtr()
            : trained ? trained->image
                      : Ptr<uint>{},
            trained ? trained->image : Ptr<uint>{},
            prior ? normalScales[view] : 0.0f,
            trained ? 1u : 0u};
}

std::expected<void, Error> GaussianSplatting::recordForward(CommandList& list, const Scenes::Camera& camera, const bool accumulate, const float4 viewBackground,
                                                            const Target* trained) {
    if (camera.width * camera.height > maxPixels || getTileCount(camera.width) * getTileCount(camera.height) > maxTiles)
        return fail(ErrorCode::InvalidArgument, "the camera is larger than the views that 3DGS opened with");
    const std::uint32_t count = model.getCount();
    arguments = {getView(camera, viewBackground),
                 getPointers(&GaussianModel::GroupBuffers::parameters),
                 getPointers(&GaussianModel::GroupBuffers::gradients),
                 projected.getPtr(),
                 conics.getPtr(),
                 colors.getPtr(),
                 tilesTouched.getPtr(),
                 offsets.getPtr(),
                 keys.getPtr(),
                 values.getPtr(),
                 depthKeys.getPtr(),
                 depthOrder.getPtr(),
                 checkpoints.getPtr(),
                 instanceCounts.getPtr(),
                 instanceCounts.getPtr() + 1,
                 ranges.getPtr(),
                 image.getPtr(),
                 finalTransmittance.getPtr(),
                 lastContributors.getPtr(),
                 imageGradient.getPtr(),
                 splatGradients.getPtr(),
                 model.getGradientSums(),
                 model.getGradientCounts(),
                 normals.getPtr(),
                 normalImage.getPtr(),
                 normalGradient.getPtr(),
                 frame.getPtr(),
                 getRefinement(trained),
                 count,
                 GaussianModel::getThreads(count),
                 instanceCapacity,
                 model.getShDegree(),
                 accumulate ? 1u : 0u};
    const std::uint32_t tiles = arguments.view.tilesX * arguments.view.tilesY;
    const bool refinedVariant = variant == SplattingVariant::Refined;
    const bool profiling = Profiling::on;
    if (profiling) {
        list.beginTimestamp(Profiling::queries[8]);
        list.beginTimestamp(Profiling::queries[0]);
    }
    if (refinedVariant)
        list.dispatch(begin, {1}, arguments);
    list.dispatch(preprocess, {arguments.threads}, arguments);
    if (std::expected<void, Error> sorted = depthSort.record(list, depthKeys.getPtr(), depthOrder.getPtr(), count, 32); !sorted)
        return sorted;
    list.dispatch(gatherTiles, {arguments.threads}, arguments);
    if (std::expected<void, Error> scanned = scan.record(list, offsets.getPtr(), offsets.getPtr(), count); !scanned)
        return scanned;
    if (profiling) {
        list.endTimestamp(Profiling::queries[0]);
        list.beginTimestamp(Profiling::queries[1]);
    }
    list.dispatch(countInstances, {1}, arguments);
    list.dispatch(duplicateKeys, {arguments.threads}, arguments);
    if (std::expected<void, Error> sorted = sort.record(list, keys.getPtr(), values.getPtr(), instanceCapacity, std::bit_width(tiles), instanceCounts.getPtr());
        !sorted)
        return sorted;
    list.dispatch(clearRanges, {tiles}, arguments);
    TileSplatting::Arguments perInstance = arguments;
    perInstance.threads = GaussianModel::getThreads(instanceCapacity);
    list.dispatch(identifyRanges, {perInstance.threads}, perInstance);
    if (profiling) {
        list.endTimestamp(Profiling::queries[1]);
        list.beginTimestamp(Profiling::queries[2]);
    }
    list.dispatch(blend, {arguments.view.tilesX * tileSize, arguments.view.tilesY * tileSize}, arguments);
    if (profiling)
        list.endTimestamp(Profiling::queries[2]);
    if (refinedVariant)
        list.dispatch(expose, {arguments.view.tilesX * tileSize, arguments.view.tilesY * tileSize}, arguments);
    list.download(instanceCounts, instanceTotalReadbacks[readbackSlot], 1);
    return {};
}

void GaussianSplatting::recordBackward(CommandList& list) const {
    const bool refinedVariant = variant == SplattingVariant::Refined;
    const std::array<std::uint32_t, 2> pixels{arguments.view.tilesX * tileSize, arguments.view.tilesY * tileSize};
    if (Profiling::on)
        list.beginTimestamp(Profiling::queries[7]);
    if (refinedVariant) {
        list.dispatch(normalLoss, {pixels[0], pixels[1]}, arguments);
        list.dispatch(exposeBackward, {pixels[0], pixels[1]}, arguments);
    }
    if (Profiling::on) {
        list.endTimestamp(Profiling::queries[7]);
        list.beginTimestamp(Profiling::queries[4]);
    }
    list.dispatch(blendBackward, {pixels[0], pixels[1]}, arguments);
    if (Profiling::on) {
        list.endTimestamp(Profiling::queries[4]);
        list.beginTimestamp(Profiling::queries[5]);
    }
    list.dispatch(preprocessBackward, {arguments.threads}, arguments);
    if (refinedVariant)
        list.dispatch(finish, {1}, arguments);
    if (Profiling::on) {
        list.endTimestamp(Profiling::queries[5]);
        list.beginTimestamp(Profiling::queries[6]);
    }
    model.recordUpdate(list);
    if (Profiling::on) {
        list.endTimestamp(Profiling::queries[6]);
        list.endTimestamp(Profiling::queries[8]);
    }
}

void GaussianSplatting::recordViewUpdate(CommandList& list, const std::uint32_t view) {
    const float progress = std::clamp(static_cast<float>(iteration) / static_cast<float>(std::max(iterations, 1)), 0.0f, 1.0f);
    const float decay = std::exp2(-poseDecayOctaves * progress);
    const std::array<ViewParameters::Slice, 2> poseSlices{{{0, 3, rotationLearningRate * decay}, {3, 3, translationLearningRate * decay}}};
    const std::array<ViewParameters::Slice, 1> exposureSlices{{{0, 3, exposureLearningRate}}};
    poses.recordUpdate(list, adam, view, poseSlices);
    exposures.recordUpdate(list, adam, view, exposureSlices);
}

std::expected<void, Error> GaussianSplatting::readInstanceTotal(const std::uint32_t slot) {
    std::expected<std::span<const uint>, Error> total = instanceTotalReadbacks[slot].read();
    if (!total)
        return std::unexpected(std::move(total.error()));
    instanceTotal = total->front();
    if (instanceTotal > maxInstances)
        return fail(ErrorCode::InvalidState, "3DGS needs more tile instances than the radix sort supports");
    if (static_cast<double>(instanceTotal) <= instanceFill * instanceCapacity)
        return {};
    return openInstanceBuffers(grown(instanceTotal, instanceGrowth, maxInstances));
}

std::expected<void, Error> GaussianSplatting::settle() {
    if (!pending)
        return {};
    std::expected<void, Error> waited = device->wait(pending);
    pending = {};
    return waited;
}

std::expected<double, Error> GaussianSplatting::step(const Target& target, Training::Loss& loss) {
    const GaussianModel::Phase phase = model.beginStep();
    ++iteration;
    const Scenes::Camera& camera = target.view->camera;
    const bool refinedVariant = variant == SplattingVariant::Refined;
    float4 viewBackground = background;
    //! A random background behind a view with alpha keeps the Gaussians from learning the background colour of the dataset.
    if (refinedVariant && !target.view->alpha.empty()) {
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        viewBackground = {uniform(random), uniform(random), uniform(random), 0.0f};
    }
    CommandList list(*device);
    if (std::expected<void, Error> recorded = recordForward(list, camera, phase.densifying, viewBackground, refinedVariant ? &target : nullptr); !recorded)
        return std::unexpected(std::move(recorded.error()));
    const float3 shift{viewBackground.x - background.x, viewBackground.y - background.y, viewBackground.z - background.z};
    if (Profiling::on)
        list.beginTimestamp(Profiling::queries[3]);
    loss.record(list, image.getPtr(), target.image, imageGradient.getPtr(), camera.width, camera.height, shift);
    if (Profiling::on)
        list.endTimestamp(Profiling::queries[3]);
    recordBackward(list);
    if (refinedVariant)
        recordViewUpdate(list, target.index);
    loss.recordReadback(list);
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    const std::uint32_t slot = std::exchange(readbackSlot, readbackSlot ^ 1u);
    //! The step before finishes while this one is queued, so the GPU does not idle while the CPU reads its results and records the next.
    if (pending) {
        if (std::expected<void, Error> waited = device->wait(pending); !waited)
            return std::unexpected(std::move(waited.error()));
        std::expected<double, Error> earlier = loss.readEarlier();
        if (!earlier)
            return earlier;
        lastLoss = *earlier;
        if (std::expected<void, Error> read = readInstanceTotal(slot ^ 1u); !read)
            return std::unexpected(std::move(read.error()));
    }
    pending = *token;
    Profiling::open(*device);
    if (Profiling::on && iteration > 1) {
        static_cast<void>(settle());
        Profiling::collect();
    }
    if (!phase.densify && !phase.reset && iteration > 1)
        return lastLoss;
    //! Densification and the opacity reset change the Gaussians on the CPU side, so they wait for the step.
    if (std::expected<void, Error> settled = settle(); !settled)
        return std::unexpected(std::move(settled.error()));
    std::expected<double, Error> value = loss.read();
    if (!value)
        return value;
    lastLoss = *value;
    if (std::expected<void, Error> read = readInstanceTotal(slot); !read)
        return std::unexpected(std::move(read.error()));
    if (std::expected<void, Error> finished = model.finishStep(phase); !finished)
        return std::unexpected(std::move(finished.error()));
    if (model.getCapacity() > workCapacity)
        if (std::expected<void, Error> opened = openWorkBuffers(model.getCapacity()); !opened)
            return std::unexpected(std::move(opened.error()));
    return lastLoss;
}

std::expected<void, Error> GaussianSplatting::render(const Scenes::Camera& camera, Core::Image& result) {
    if (std::expected<void, Error> settled = settle(); !settled)
        return settled;
    for (;;) {
        const std::uint32_t usedCapacity = instanceCapacity;
        CommandList list(*device);
        if (std::expected<void, Error> recorded = recordForward(list, camera, false, background, nullptr); !recorded)
            return recorded;
        list.download(image, imageReadback);
        if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
            return submitted;
        if (std::expected<void, Error> read = readInstanceTotal(readbackSlot); !read)
            return read;
        if (instanceTotal <= usedCapacity)
            break;
    }
    std::expected<std::span<const float>, Error> pixels = imageReadback.read();
    if (!pixels)
        return std::unexpected(std::move(pixels.error()));
    const std::span<float> destination = result.getPixels();
    for (std::size_t index = 0; index < destination.size(); ++index)
        destination[index] = std::clamp((*pixels)[index], 0.0f, 1.0f);
    return {};
}

std::expected<std::optional<TrainedGaussians>, Error> GaussianSplatting::readGaussians() {
    if (std::expected<void, Error> settled = settle(); !settled)
        return std::unexpected(std::move(settled.error()));
    std::expected<TrainedGaussians, Error> gaussians = model.readGaussians();
    if (!gaussians)
        return std::unexpected(std::move(gaussians.error()));
    gaussians->antialiased = variant == SplattingVariant::Refined;
    return std::move(*gaussians);
}

}
