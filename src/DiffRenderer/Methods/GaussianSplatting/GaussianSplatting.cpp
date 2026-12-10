#include "DiffRenderer/Methods/GaussianSplatting/GaussianSplatting.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <span>
#include <utility>

#include "FasterSplatting.slang.h"
#include "RefinedSplatting.slang.h"
#include "TileSplatting.slang.h"

namespace DiffRenderer::Methods {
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
    .result = Result::Gaussians,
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
    .result = Result::Gaussians,
};

const Description fasterDescription{
    .id = "faster-gs",
    .name = "Faster-GS",
    .representation = "3D Gaussians up to a cap, SH degree 3",
    .renderer = "tile-based splatting with the Mip-Splatting filters and exact tile culling",
    .discontinuities = "none: every Gaussian is smooth; occlusion acts through the alpha blending",
    .reference = "Hahlbohm et al. 2026 with 3DGS MCMC (Kheradmand et al. 2024) and Mip-Splatting (Yu et al. 2024)",
    .scene = true,
    .object = true,
    .volume = true,
    .result = Result::Gaussians,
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
    if (variant == SplattingVariant::Faster)
        return fasterDescription;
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
    for (const auto* views : {&dataset.train, &dataset.validation, &dataset.test})
        for (const Scenes::View& view : *views) {
            maxPixels = std::max(maxPixels, view.camera.width * view.camera.height);
            maxTiles = std::max(maxTiles, getTileCount(view.camera.width) * getTileCount(view.camera.height));
        }
    if (std::expected<void, Error> opened = openPipelines(); !opened)
        return opened;
    if (std::expected<void, Error> opened = openWorkBuffers(model.getCapacity()); !opened)
        return opened;
    for (std::expected<void, Error> step :
         {instanceCounts.open(target, 2), instanceTotalReadback.open(target, 1), ranges.open(target, std::size_t{maxTiles} * 2),
          image.open(target, std::size_t{maxPixels} * 3), finalTransmittance.open(target, maxPixels), lastContributors.open(target, maxPixels),
          imageGradient.open(target, std::size_t{maxPixels} * 3), imageReadback.open(target, std::size_t{maxPixels} * 3)})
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
    const Shaders original = Shaders{{{&preprocess, &TileSplatting::preprocess},
                                      {&gatherTiles, &TileSplatting::gatherTiles},
                                      {&countInstances, &TileSplatting::countInstances},
                                      {&duplicateKeys, &TileSplatting::duplicateKeys},
                                      {&clearRanges, &TileSplatting::clearRanges},
                                      {&identifyRanges, &TileSplatting::identifyRanges},
                                      {&blend, &TileSplatting::blend},
                                      {&blendBackward, &TileSplatting::blendBackward},
                                      {&preprocessBackward, &TileSplatting::preprocessBackward}}};
    const Shaders refined = Shaders{{{&preprocess, &RefinedSplatting::preprocess},
                                     {&gatherTiles, &RefinedSplatting::gatherTiles},
                                     {&countInstances, &RefinedSplatting::countInstances},
                                     {&duplicateKeys, &RefinedSplatting::duplicateKeys},
                                     {&clearRanges, &RefinedSplatting::clearRanges},
                                     {&identifyRanges, &RefinedSplatting::identifyRanges},
                                     {&blend, &RefinedSplatting::blend},
                                     {&blendBackward, &RefinedSplatting::blendBackward},
                                     {&preprocessBackward, &RefinedSplatting::preprocessBackward}}};
    const Shaders faster = Shaders{{{&preprocess, &FasterSplatting::preprocess},
                                    {&gatherTiles, &FasterSplatting::gatherTiles},
                                    {&countInstances, &FasterSplatting::countInstances},
                                    {&duplicateKeys, &FasterSplatting::duplicateKeys},
                                    {&clearRanges, &FasterSplatting::clearRanges},
                                    {&identifyRanges, &FasterSplatting::identifyRanges},
                                    {&blend, &FasterSplatting::blend},
                                    {&blendBackward, &FasterSplatting::blendBackward},
                                    {&preprocessBackward, &FasterSplatting::preprocessBackward}}};
    const Shaders& shaders = variant == SplattingVariant::Faster ? faster : refinedVariant ? refined : original;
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

std::expected<void, Error> GaussianSplatting::recordProjection(CommandList& list, const Scenes::Camera& camera, const bool accumulate,
                                                               const float4 viewBackground, const Target* trained) {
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
    if (variant == SplattingVariant::Refined)
        list.dispatch(begin, {1}, arguments);
    list.dispatch(preprocess, {arguments.threads}, arguments);
    if (std::expected<void, Error> sorted = depthSort.record(list, depthKeys.getPtr(), depthOrder.getPtr(), count, 32); !sorted)
        return sorted;
    list.dispatch(gatherTiles, {arguments.threads}, arguments);
    if (std::expected<void, Error> scanned = scan.record(list, offsets.getPtr(), offsets.getPtr(), count); !scanned)
        return scanned;
    list.dispatch(countInstances, {1}, arguments);
    list.download(instanceCounts, instanceTotalReadback, 1);
    return {};
}

std::expected<void, Error> GaussianSplatting::fitInstances() {
    std::expected<std::span<const uint>, Error> read = instanceTotalReadback.read();
    if (!read)
        return std::unexpected(std::move(read.error()));
    const std::uint32_t total = read->front();
    if (total > maxInstances)
        return fail(ErrorCode::InvalidState, "3DGS needs more tile instances than the radix sort supports");
    if (total <= instanceCapacity)
        return {};
    return openInstanceBuffers(grown(total, instanceGrowth, maxInstances));
}

std::expected<void, Error> GaussianSplatting::recordRasterization(CommandList& list) {
    arguments.keys = keys.getPtr();
    arguments.values = values.getPtr();
    arguments.checkpoints = checkpoints.getPtr();
    arguments.instanceCapacity = instanceCapacity;
    const std::uint32_t tiles = arguments.view.tilesX * arguments.view.tilesY;
    list.dispatch(countInstances, {1}, arguments);
    list.dispatch(duplicateKeys, {arguments.threads}, arguments);
    if (std::expected<void, Error> sorted = sort.record(list, keys.getPtr(), values.getPtr(), instanceCapacity, std::bit_width(tiles), instanceCounts.getPtr());
        !sorted)
        return sorted;
    list.dispatch(clearRanges, {tiles}, arguments);
    TileSplatting::Arguments perInstance = arguments;
    perInstance.threads = GaussianModel::getThreads(instanceCapacity);
    list.dispatch(identifyRanges, {perInstance.threads}, perInstance);
    list.dispatch(blend, {arguments.view.tilesX * tileSize, arguments.view.tilesY * tileSize}, arguments);
    if (variant == SplattingVariant::Refined)
        list.dispatch(expose, {arguments.view.tilesX * tileSize, arguments.view.tilesY * tileSize}, arguments);
    return {};
}

void GaussianSplatting::recordBackward(CommandList& list) const {
    const bool refinedVariant = variant == SplattingVariant::Refined;
    const std::array<std::uint32_t, 2> pixels{arguments.view.tilesX * tileSize, arguments.view.tilesY * tileSize};
    if (refinedVariant) {
        list.dispatch(normalLoss, {pixels[0], pixels[1]}, arguments);
        list.dispatch(exposeBackward, {pixels[0], pixels[1]}, arguments);
    }
    list.dispatch(blendBackward, {pixels[0], pixels[1]}, arguments);
    list.dispatch(preprocessBackward, {arguments.threads}, arguments);
    if (refinedVariant)
        list.dispatch(finish, {1}, arguments);
    model.recordUpdate(list);
}

void GaussianSplatting::recordViewUpdate(CommandList& list, const std::uint32_t view) {
    const float progress = std::clamp(static_cast<float>(iteration) / static_cast<float>(std::max(iterations, 1)), 0.0f, 1.0f);
    const float decay = std::exp2(-poseDecayOctaves * progress);
    const std::array<ViewParameters::Slice, 2> poseSlices{{{0, 3, rotationLearningRate * decay}, {3, 3, translationLearningRate * decay}}};
    const std::array<ViewParameters::Slice, 1> exposureSlices{{{0, 3, exposureLearningRate}}};
    poses.recordUpdate(list, adam, view, poseSlices);
    exposures.recordUpdate(list, adam, view, exposureSlices);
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
    CommandList projection(*device);
    if (std::expected<void, Error> recorded = recordProjection(projection, camera, phase.densifying, viewBackground, refinedVariant ? &target : nullptr);
        !recorded)
        return std::unexpected(std::move(recorded.error()));
    std::expected<Token, Error> projectionToken = device->submit(std::move(projection));
    if (!projectionToken)
        return std::unexpected(std::move(projectionToken.error()));
    //! The step before finishes while the projection runs, so the CPU reads its loss before it records the rest of this step.
    if (pending) {
        if (std::expected<void, Error> settled = settle(); !settled)
            return std::unexpected(std::move(settled.error()));
        std::expected<double, Error> earlier = loss.read();
        if (!earlier)
            return earlier;
        lastLoss = *earlier;
    }
    if (std::expected<void, Error> waited = device->wait(*projectionToken); !waited)
        return std::unexpected(std::move(waited.error()));
    if (std::expected<void, Error> fitted = fitInstances(); !fitted)
        return std::unexpected(std::move(fitted.error()));
    CommandList list(*device);
    if (std::expected<void, Error> recorded = recordRasterization(list); !recorded)
        return std::unexpected(std::move(recorded.error()));
    const float3 shift{viewBackground.x - background.x, viewBackground.y - background.y, viewBackground.z - background.z};
    loss.record(list, image.getPtr(), target.image, imageGradient.getPtr(), camera.width, camera.height, shift);
    recordBackward(list);
    if (refinedVariant)
        recordViewUpdate(list, target.index);
    loss.recordReadback(list);
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    pending = *token;
    if (!phase.changesModel() && iteration > 1)
        return lastLoss;
    //! The model changes the Gaussians on the CPU side, so it waits for the step.
    if (std::expected<void, Error> settled = settle(); !settled)
        return std::unexpected(std::move(settled.error()));
    std::expected<double, Error> value = loss.read();
    if (!value)
        return value;
    lastLoss = *value;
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
    CommandList projection(*device);
    if (std::expected<void, Error> recorded = recordProjection(projection, camera, false, background, nullptr); !recorded)
        return recorded;
    if (std::expected<void, Error> submitted = submit(std::move(projection)); !submitted)
        return submitted;
    if (std::expected<void, Error> fitted = fitInstances(); !fitted)
        return fitted;
    CommandList list(*device);
    if (std::expected<void, Error> recorded = recordRasterization(list); !recorded)
        return recorded;
    list.download(image, imageReadback);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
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
    gaussians->antialiased = variant != SplattingVariant::Original;
    return std::move(*gaussians);
}

}
