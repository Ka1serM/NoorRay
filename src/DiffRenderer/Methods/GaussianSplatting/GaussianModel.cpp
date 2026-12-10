#include "DiffRenderer/Methods/GaussianSplatting/GaussianModel.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "DiffRenderer/Methods/GaussianSplatting/NearestNeighbours.h"
#include "SplatDensification.slang.h"

namespace DiffRenderer::Methods {

using namespace NoorRHI;

namespace {

constexpr int referenceIterations = 30000;
constexpr float shC0 = 0.28209479177387814f;
constexpr std::uint32_t shCount = 16;
constexpr float startOpacity = 0.1f;
constexpr float refinedStartOpacity = 0.5f;
//! The MCMC preset of gsplat and LichtFeld Studio starts at a tenth of the neighbour distance; full size outliers near the cameras hide the subject.
constexpr float refinedStartScale = 0.1f;
constexpr float minSquaredDistance = 1e-7f;
constexpr float positionLearningRate = 1.6e-4f;
constexpr float positionFinalLearningRate = 1.6e-6f;
constexpr float featureLearningRate = 2.5e-3f;
constexpr float restLearningRateDivisor = 20.0f;
//! The paper and the first release of the reference use 0.05; the release of October 2024 changed it to 0.025.
constexpr float opacityLearningRate = 0.05f;
constexpr float scaleLearningRate = 5e-3f;
constexpr float rotationLearningRate = 1e-3f;
constexpr float gradientThreshold = 2e-4f;
constexpr float percentDense = 0.01f;
constexpr float pruneOpacity = 0.005f;
constexpr float pruneScaleFactor = 0.1f;
constexpr float resetOpacityValue = 0.01f;
constexpr int maxShDegree = 3;
constexpr double capacityGrowth = 1.1;
constexpr int refinedDensifyUntil = 25000;
constexpr float deadOpacity = 0.005f;
constexpr float maxOpacity = 1.0f - 1e-6f;
constexpr double growthRate = 0.05;
constexpr std::uint32_t maxCopies = 51;
constexpr float noiseLearningRate = 5e5f;
constexpr float opacityRegularization = 0.01f;
constexpr float scaleRegularization = 0.01f;
constexpr float effectiveRankRegularization = 0.01f;
constexpr float shRestRegularization = 0.01f;
constexpr int reorderInterval = 5000;
//! Faster-GS keeps 1 - FLT_EPSILON as the largest opacity and shares a Gaussian among at most 50 copies.
constexpr float fasterMaxOpacity = 1.0f - FLT_EPSILON;
constexpr std::uint32_t fasterMaxCopies = 50;
constexpr float minQuaternionNorm = 1e-8f;
constexpr float finalPruneOpacity = 1.0f / 255.0f;
//! The variance of the 3D filter of Mip-Splatting in pixels at the largest focal length.
constexpr float filterVariance = 0.2f;
constexpr float filterGuardBand = 0.15f;
constexpr std::uint32_t mortonBits = 21;

float getSigmoid(const float logit) {
    return 1.0f / (1.0f + std::exp(-logit));
}

float getLogit(const float probability) {
    return std::log(probability / (1.0f - probability));
}

std::uint32_t grown(const std::uint64_t needed, const double factor, const std::uint64_t limit) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(static_cast<std::uint64_t>(static_cast<double>(needed) * factor) + 1, limit));
}

//! One Gaussian and its copies in n Gaussians that render as the one did, with the binomial formula of Kheradmand et al. 2024.
struct Copy {
    float opacity = 0.0f;
    float scaleFactor = 1.0f;
};

Copy getCopy(const float opacity, const std::uint32_t copies) {
    const std::uint32_t n = std::min(copies, maxCopies);
    const float shared = std::clamp(1.0f - std::pow(1.0f - opacity, 1.0f / static_cast<float>(n)), deadOpacity, maxOpacity);
    double sum = 0.0;
    for (std::uint32_t i = 1; i <= n; ++i) {
        double binomial = 1.0;
        for (std::uint32_t k = 0; k < i; ++k) {
            sum += binomial * (k % 2 == 0 ? 1.0 : -1.0) / std::sqrt(static_cast<double>(k + 1)) * std::pow(double{shared}, k + 1);
            binomial = binomial * static_cast<double>(i - 1 - k) / static_cast<double>(k + 1);
        }
    }
    return {shared, static_cast<float>(opacity / sum)};
}

//! The binomial formula as Faster-GS computes it: the opacity is capped below one first, and the shared opacity is clamped after the scale.
Copy getFasterCopy(const float opacity, const std::uint32_t copies) {
    const std::uint32_t n = std::clamp(copies, 1u, fasterMaxCopies);
    const float old = std::min(opacity, fasterMaxOpacity);
    const float shared = 1.0f - std::pow(1.0f - old, 1.0f / static_cast<float>(n));
    double sum = 0.0;
    for (std::uint32_t i = 1; i <= n; ++i) {
        double binomial = 1.0;
        for (std::uint32_t k = 0; k < i; ++k) {
            sum += binomial * (k % 2 == 0 ? 1.0 : -1.0) / std::sqrt(static_cast<double>(k + 1)) * std::pow(double{shared}, k + 1);
            binomial = binomial * static_cast<double>(i - 1 - k) / static_cast<double>(k + 1);
        }
    }
    return {std::clamp(shared, deadOpacity, fasterMaxOpacity), static_cast<float>(old / sum)};
}

std::uint64_t spreadBits(const std::uint64_t value) {
    std::uint64_t bits = value & 0x1fffffull;
    bits = (bits | bits << 32) & 0x1f00000000ffffull;
    bits = (bits | bits << 16) & 0x1f0000ff0000ffull;
    bits = (bits | bits << 8) & 0x100f00f00f00f00full;
    bits = (bits | bits << 4) & 0x10c30c30c30c30c3ull;
    bits = (bits | bits << 2) & 0x1249249249249249ull;
    return bits;
}

float getSquaredNorm(const std::span<const float> quaternion) {
    return quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1] + quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3];
}

}

std::uint32_t GaussianModel::getThreads(const std::uint64_t total) {
    return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(total, 1, maxThreads));
}

std::expected<void, Error> GaussianModel::open(Device& target, const Scenes::Dataset& dataset, const Settings& chosen, const SplattingVariant chosenVariant) {
    *this = GaussianModel();
    if (dataset.points.positions.empty())
        return fail(ErrorCode::InvalidArgument, "the Gaussians start from the point cloud of the dataset, and it is empty");
    if (chosen.shDegree > maxShDegree)
        return fail(ErrorCode::InvalidArgument, "3DGS has SH up to degree 3");
    if (chosenVariant != SplattingVariant::Original && chosen.maxGaussians == 0)
        return fail(ErrorCode::InvalidArgument, "3DGS MCMC adds Gaussians up to a cap, so it needs maxGaussians");
    device = &target;
    settings = chosen;
    variant = chosenVariant;
    const auto scale = [&](const int reference) {
        if (chosen.iterations == referenceIterations)
            return reference;
        return std::max(1, static_cast<int>(std::lround(static_cast<double>(reference) * chosen.iterations / referenceIterations)));
    };
    const bool mcmc = variant != SplattingVariant::Original;
    schedule = {chosen.iterations, scale(1000), scale(500), scale(mcmc ? refinedDensifyUntil : 15000), scale(100), scale(3000), scale(reorderInterval)};
    whiteBackground = dataset.background.x == 1.0f && dataset.background.y == 1.0f && dataset.background.z == 1.0f;
    extent = dataset.extent;
    count = static_cast<std::uint32_t>(dataset.points.positions.size());
    for (auto [pipeline, shader] : std::array<std::pair<ComputePipeline*, const Shader*>, 12>{{{&countOutputs, &SplatDensification::countOutputs},
                                                                                               {&totalOutputs, &SplatDensification::totalOutputs},
                                                                                               {&writeSources, &SplatDensification::writeSources},
                                                                                               {&splitChildren, &SplatDensification::splitChildren},
                                                                                               {&clearFloats, &SplatDensification::clearFloats},
                                                                                               {&resetOpacities, &SplatDensification::resetOpacity},
                                                                                               {&injectNoise, &SplatDensification::injectNoise},
                                                                                               {&addRegularization, &SplatDensification::addRegularization},
                                                                                               {&clampScales, &SplatDensification::clampScales},
                                                                                               {&beginFilters, &SplatDensification::beginFilters},
                                                                                               {&measureFilters, &SplatDensification::measureFilters},
                                                                                               {&finishFilters, &SplatDensification::finishFilters}}})
        if (std::expected<void, Error> opened = pipeline->open(target, *shader); !opened)
            return opened;
    if (std::expected<void, Error> opened = adam.open(target); !opened)
        return opened;
    for (std::size_t group = 0; group < GroupCount; ++group) {
        if (std::expected<void, Error> opened = groups[group].parameters.open(target, std::size_t{count} * strides[group]); !opened)
            return opened;
        if (std::expected<void, Error> opened = groups[group].moments.open(target, std::size_t{count} * strides[group]); !opened)
            return opened;
        if (variant != SplattingVariant::Faster)
            continue;
        if (std::expected<void, Error> opened = groups[group].secondMoments.open(target, std::size_t{count} * strides[group]); !opened)
            return opened;
    }
    if (std::expected<void, Error> opened = openWorkBuffers(count); !opened)
        return opened;
    for (std::expected<void, Error> step : {parameterSources.open(target, std::size_t{capacity} * 2), momentSources.open(target, std::size_t{capacity} * 2),
                                            children.open(target, std::size_t{capacity} * 2), newCount.open(target, 1), newCountReadback.open(target, 1)})
        if (!step)
            return step;
    if (std::expected<void, Error> uploaded = upload(dataset); !uploaded || variant != SplattingVariant::Faster)
        return uploaded;
    if (std::expected<void, Error> sorted = reorder(false); !sorted)
        return sorted;
    if (std::expected<void, Error> opened = openFilter(dataset); !opened)
        return opened;
    return computeFilters();
}

std::expected<void, Error> GaussianModel::openWorkBuffers(const std::uint32_t chosen) {
    capacity = chosen;
    const std::size_t size = capacity;
    for (std::expected<void, Error> step : {gradientSums.open(*device, size), gradientCounts.open(*device, size), outputs.open(*device, size),
                                            offsets.open(*device, size), scan.open(*device, size), filters.open(*device, size)})
        if (!step)
            return step;
    for (std::size_t group = 0; group < GroupCount; ++group)
        if (std::expected<void, Error> opened = groups[group].gradients.open(*device, size * strides[group]); !opened)
            return opened;
    return {};
}

std::expected<void, Error> GaussianModel::upload(const Scenes::Dataset& dataset) {
    const std::span<const float3> positions = dataset.points.positions;
    const std::vector<float> squaredDistances = getMeanSquaredNeighbourDistances(positions);
    const bool mcmc = variant != SplattingVariant::Original;
    std::array<std::vector<float>, GroupCount> values;
    for (std::size_t group = 0; group < GroupCount; ++group)
        values[group].assign(std::size_t{count} * strides[group], 0.0f);
    for (std::size_t index = 0; index < count; ++index) {
        const float3 position = positions[index];
        const float3 color = dataset.points.colors[index];
        const float logScale = std::log(std::sqrt(std::max(squaredDistances[index], minSquaredDistance)) * (mcmc ? refinedStartScale : 1.0f));
        for (std::size_t axis = 0; axis < 3; ++axis) {
            values[Means][index * 3 + axis] = (&position.x)[axis];
            values[FeaturesDc][index * 3 + axis] = ((&color.x)[axis] - 0.5f) / shC0;
            values[Scales][index * 3 + axis] = logScale;
        }
        values[Opacities][index] = getLogit(mcmc ? refinedStartOpacity : startOpacity);
        values[Rotations][index * 4] = 1.0f;
    }
    CommandList list(*device);
    for (std::size_t group = 0; group < GroupCount; ++group) {
        if (std::expected<void, Error> uploaded = groups[group].parameters.upload(values[group]); !uploaded)
            return uploaded;
        recordClear(list, groups[group].moments.getPtr().as<float>(), count * strides[group]);
        if (variant == SplattingVariant::Faster)
            recordClear(list, groups[group].secondMoments.getPtr(), count * strides[group]);
    }
    recordClear(list, gradientSums.getPtr(), count);
    recordClear(list, gradientCounts.getPtr(), count);
    return submit(std::move(list));
}

std::expected<void, Error> GaussianModel::submit(CommandList&& list) const {
    std::expected<Token, Error> token = device->submit(std::move(list));
    if (!token)
        return std::unexpected(std::move(token.error()));
    return device->wait(*token);
}

std::uint32_t GaussianModel::getShDegree() const {
    return static_cast<std::uint32_t>(std::min({maxShDegree, static_cast<int>(settings.shDegree), iteration / schedule.shInterval}));
}

GaussianModel::Phase GaussianModel::beginStep() {
    ++iteration;
    Phase phase;
    if (variant == SplattingVariant::Faster) {
        phase.densify = iteration > schedule.densifyFrom && iteration < schedule.densifyUntil && iteration % schedule.densifyInterval == 0;
        phase.filter =
            phase.densify
            || (iteration >= schedule.densifyUntil && iteration < schedule.iterations - schedule.densifyInterval && iteration % schedule.densifyInterval == 0);
        phase.reorder = iteration % schedule.reorderInterval == 0 && iteration <= schedule.densifyUntil;
        phase.finish = iteration == schedule.iterations;
        setOptimizer(true);
        return phase;
    }
    if (variant == SplattingVariant::Refined) {
        phase.densify = iteration >= schedule.densifyFrom && iteration < schedule.densifyUntil && iteration % schedule.densifyInterval == 0;
        stepSizes = {};
        if (iteration < schedule.iterations)
            setOptimizer(true);
        return phase;
    }
    phase.densifying = iteration < schedule.densifyUntil;
    phase.densify = phase.densifying && iteration > schedule.densifyFrom && iteration % schedule.densifyInterval == 0;
    phase.reset = phase.densifying && (iteration % schedule.opacityResetInterval == 0 || (whiteBackground && iteration == schedule.densifyFrom));
    stepSizes = {};
    if (iteration < schedule.iterations && !phase.densify)
        setOptimizer(!phase.reset);
    return phase;
}

void GaussianModel::recordUpdate(CommandList& list) const {
    if (variant == SplattingVariant::Faster) {
        TileSplatting::DensifyArguments refinement = getDensifyArguments();
        refinement.seed = static_cast<uint>(settings.seed * 0x85ebca6bu + static_cast<std::uint64_t>(iteration));
        refinement.effectiveRankWeight = 0.0f;
        refinement.shRestWeight = 0.0f;
        list.dispatch(addRegularization, {refinement.threads}, refinement);
        for (std::size_t group = 0; group < GroupCount; ++group) {
            const GroupBuffers& buffers = groups[group];
            adam.recordCorrected(list,
                                 {buffers.parameters.getPtr(), buffers.gradients.getPtr(), buffers.moments.getPtr().as<float>(), buffers.secondMoments.getPtr(),
                                  count * strides[group], 0.0f},
                                 stepSizes[group], secondCorrections[group]);
        }
        TileSplatting::DensifyArguments clamping = refinement;
        clamping.threads = getThreads(std::uint64_t{count} * 3);
        list.dispatch(clampScales, {clamping.threads}, clamping);
        list.dispatch(injectNoise, {refinement.threads}, refinement);
        return;
    }
    const bool regularized = variant == SplattingVariant::Refined && stepSizes[Means] != 0.0f;
    TileSplatting::DensifyArguments refinement = getDensifyArguments();
    refinement.seed = static_cast<uint>(settings.seed * 0x85ebca6bu + static_cast<std::uint64_t>(iteration));
    if (regularized)
        list.dispatch(addRegularization, {refinement.threads}, refinement);
    for (std::size_t group = 0; group < GroupCount; ++group) {
        const float stepSize = stepSizes[group];
        //! A step size of zero holds the group, as the opacities on a step that does not train them.
        if (stepSize == 0.0f)
            continue;
        const GroupBuffers& buffers = groups[group];
        adam.recordPacked(
            list,
            {buffers.parameters.getPtr(), buffers.gradients.getPtr(), buffers.moments.getPtr(), count, strides[group], getActive(static_cast<Group>(group))},
            stepSize, secondCorrections[group], static_cast<std::uint32_t>(iteration));
    }
    if (regularized)
        list.dispatch(injectNoise, {refinement.threads}, refinement);
}

float GaussianModel::getPositionLearningRate() const {
    const double t = std::clamp(static_cast<double>(iteration) / schedule.iterations, 0.0, 1.0);
    const double logRate = std::log(double{positionLearningRate}) * (1.0 - t) + std::log(double{positionFinalLearningRate}) * t;
    return static_cast<float>(std::exp(logRate) * extent);
}

void GaussianModel::setOptimizer(const bool opacity) {
    const std::array<float, GroupCount> learningRates{getPositionLearningRate(), featureLearningRate, featureLearningRate / restLearningRateDivisor,
                                                      opacityLearningRate,       scaleLearningRate,   rotationLearningRate};
    const Training::AdamSettings& adamSettings = adam.getSettings();
    ++adamSteps;
    if (opacity)
        ++opacityAdamSteps;
    stepSizes = {};
    secondCorrections = {};
    for (std::size_t group = 0; group < GroupCount; ++group) {
        if (group == Opacities && !opacity)
            continue;
        const std::uint32_t steps = group == Opacities ? opacityAdamSteps : adamSteps;
        const double firstCorrection = 1.0 - std::pow(double{adamSettings.beta1}, steps);
        const double secondCorrection = 1.0 - std::pow(double{adamSettings.beta2}, steps);
        stepSizes[group] = static_cast<float>(learningRates[group] * settings.learningRateScale / firstCorrection);
        secondCorrections[group] = static_cast<float>(1.0 / std::sqrt(secondCorrection));
    }
}

std::expected<void, Error> GaussianModel::finishStep(const Phase& phase) {
    if (variant == SplattingVariant::Faster) {
        if (phase.densify)
            if (std::expected<void, Error> relocated = relocate(); !relocated)
                return relocated;
        if (phase.reorder || phase.finish)
            if (std::expected<void, Error> sorted = reorder(phase.finish); !sorted)
                return sorted;
        if (phase.filter || phase.reorder)
            return computeFilters();
        return {};
    }
    if (phase.densify)
        if (std::expected<void, Error> densified = variant == SplattingVariant::Refined ? relocate() : densify(); !densified)
            return densified;
    if (phase.reset)
        return resetOpacity();
    return {};
}

TileSplatting::DensifyArguments GaussianModel::getDensifyArguments() const {
    TileSplatting::DensifyArguments densify{};
    densify.parameters = {groups[Means].parameters.getPtr(),     groups[FeaturesDc].parameters.getPtr(), groups[FeaturesRest].parameters.getPtr(),
                          groups[Opacities].parameters.getPtr(), groups[Scales].parameters.getPtr(),     groups[Rotations].parameters.getPtr()};
    densify.gradients = {groups[Means].gradients.getPtr(),     groups[FeaturesDc].gradients.getPtr(), groups[FeaturesRest].gradients.getPtr(),
                         groups[Opacities].gradients.getPtr(), groups[Scales].gradients.getPtr(),     groups[Rotations].gradients.getPtr()};
    densify.gradientSums = gradientSums.getPtr();
    densify.gradientCounts = gradientCounts.getPtr();
    densify.outputs = outputs.getPtr();
    densify.offsets = offsets.getPtr();
    densify.newCount = newCount.getPtr();
    densify.parameterSources = parameterSources.getPtr();
    densify.momentSources = momentSources.getPtr();
    densify.children = children.getPtr();
    densify.count = count;
    densify.threads = getThreads(count);
    densify.gradientThreshold = gradientThreshold;
    densify.splitScale = percentDense * extent;
    densify.pruneOpacity = pruneOpacity;
    densify.pruneScale = iteration > schedule.opacityResetInterval ? pruneScaleFactor * extent : std::numeric_limits<float>::infinity();
    densify.resetOpacity = getLogit(resetOpacityValue);
    densify.seed = static_cast<uint>(settings.seed * 0x9e3779b9u + densifications);
    densify.shDegree = getShDegree();
    const float gaussians = static_cast<float>(std::max(count, 1u));
    const std::uint32_t activeRest = (densify.shDegree + 1) * (densify.shDegree + 1) - 1;
    densify.noiseScale = getPositionLearningRate() * settings.learningRateScale * noiseLearningRate;
    densify.opacityWeight = opacityRegularization / gaussians;
    densify.scaleWeight = scaleRegularization / (3.0f * gaussians);
    densify.effectiveRankWeight = effectiveRankRegularization / gaussians;
    densify.shRestWeight = shRestRegularization / (gaussians * static_cast<float>(std::max(activeRest * 3, 1u)));
    densify.filters = filters.getPtr();
    densify.filterCameras = filterCameras.getPtr();
    densify.filterMaximum = filterMaximum.getPtr();
    densify.filterCameraCount = static_cast<uint>(filterCameras.getSize());
    densify.filterScale = filterScale;
    return densify;
}

std::uint32_t GaussianModel::getActive(const Group group) const {
    if (group != FeaturesRest)
        return strides[group];
    const std::uint32_t degree = getShDegree();
    return std::max(((degree + 1) * (degree + 1) - 1) * 3, 1u);
}

void GaussianModel::recordClear(CommandList& list, const Ptr<float> destination, const std::uint32_t total) const {
    TileSplatting::DensifyArguments clear{};
    clear.destination = destination;
    clear.count = total;
    clear.threads = getThreads(total);
    list.dispatch(clearFloats, {clear.threads}, clear);
}

std::expected<std::uint32_t, Error> GaussianModel::classify(const TileSplatting::DensifyArguments& densifyArguments) {
    CommandList classifying(*device);
    classifying.dispatch(countOutputs, {densifyArguments.threads}, densifyArguments);
    if (std::expected<void, Error> scanned = scan.record(classifying, outputs.getPtr(), offsets.getPtr(), count); !scanned)
        return std::unexpected(std::move(scanned.error()));
    classifying.dispatch(totalOutputs, {1}, densifyArguments);
    classifying.dispatch(writeSources, {densifyArguments.threads}, densifyArguments);
    classifying.download(newCount, newCountReadback);
    if (std::expected<void, Error> submitted = submit(std::move(classifying)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::expected<std::span<const uint>, Error> read = newCountReadback.read();
    if (!read)
        return std::unexpected(std::move(read.error()));
    return read->front();
}

std::expected<void, Error> GaussianModel::gatherGroups(const std::uint32_t total) {
    const std::uint32_t previousCapacity = capacity;
    capacity = total > capacity ? grown(total, capacityGrowth, maxThreads) : capacity;
    for (std::size_t group = 0; group < GroupCount; ++group) {
        if (std::expected<void, Error> gathered = gather(groups[group].parameters, parameterSources, total, strides[group]); !gathered)
            return gathered;
        if (std::expected<void, Error> gathered = gather(groups[group].moments, momentSources, total, strides[group]); !gathered)
            return gathered;
        if (variant != SplattingVariant::Faster)
            continue;
        if (std::expected<void, Error> gathered = gather(groups[group].secondMoments, momentSources, total, strides[group]); !gathered)
            return gathered;
    }
    count = total;
    if (capacity > previousCapacity)
        return openWorkBuffers(capacity);
    return {};
}

std::expected<void, Error> GaussianModel::openSources() {
    if (parameterSources.getSize() >= std::size_t{capacity} * 2)
        return {};
    for (Buffer<uint>* buffer : {&parameterSources, &momentSources, &children})
        if (std::expected<void, Error> opened = buffer->open(*device, std::size_t{capacity} * 2); !opened)
            return opened;
    return {};
}

std::expected<void, Error> GaussianModel::densify() {
    TileSplatting::DensifyArguments densifyArguments = getDensifyArguments();
    std::expected<std::uint32_t, Error> total = classify(densifyArguments);
    if (!total)
        return std::unexpected(std::move(total.error()));
    //! At the cap no Gaussian grows, and the prune still runs.
    if (settings.maxGaussians != 0 && *total > settings.maxGaussians) {
        densifyArguments.gradientThreshold = std::numeric_limits<float>::infinity();
        total = classify(densifyArguments);
        if (!total)
            return std::unexpected(std::move(total.error()));
    }
    if (*total == 0)
        return fail(ErrorCode::InvalidState, "the densification pruned every Gaussian");
    if (std::expected<void, Error> gathered = gatherGroups(*total); !gathered)
        return gathered;
    CommandList gathering(*device);
    densifyArguments = getDensifyArguments();
    gathering.dispatch(splitChildren, {densifyArguments.threads}, densifyArguments);
    recordClear(gathering, gradientSums.getPtr(), count);
    recordClear(gathering, gradientCounts.getPtr(), count);
    if (std::expected<void, Error> submitted = submit(std::move(gathering)); !submitted)
        return submitted;
    ++densifications;
    return openSources();
}

std::expected<void, Error> GaussianModel::relocate() {
    std::vector<float> opacities(count);
    std::vector<float> scales(std::size_t{count} * 3);
    if (std::expected<void, Error> read = groups[Opacities].parameters.download(opacities); !read)
        return read;
    if (std::expected<void, Error> read = groups[Scales].parameters.download(scales); !read)
        return read;
    const bool faster = variant == SplattingVariant::Faster;
    std::vector<float> rotations(faster ? std::size_t{count} * 4 : 0);
    if (std::expected<void, Error> read = groups[Rotations].parameters.download(rotations); !read)
        return read;
    const std::vector<float> logits = opacities;
    std::ranges::transform(opacities, opacities.begin(), getSigmoid);
    std::vector<bool> dead(count, false);
    for (std::uint32_t index = 0; index < count; ++index)
        dead[index] = opacities[index] <= deadOpacity
                      || (faster && getSquaredNorm(std::span<const float>(rotations).subspan(std::size_t{index} * 4, 4)) < minQuaternionNorm);
    std::vector<std::uint32_t> sources(count);
    //! The Gaussians whose opacity changed, and those whose Adam moments restart; Faster-GS keeps the moments of a dead Gaussian that a copy replaces.
    std::vector<bool> changed(count, false);
    std::vector<bool> reset(count, false);
    for (std::uint32_t index = 0; index < count; ++index)
        sources[index] = index;
    std::mt19937_64 random(settings.seed * 0x9e3779b97f4a7c15ull + densifications);
    //! Gives each sampled Gaussian and its new copies the opacity and scale of the binomial formula.
    const auto share = [&](const std::vector<std::uint32_t>& targets, const std::vector<std::uint32_t>& picks) {
        std::vector<std::uint32_t> copies(opacities.size(), 1);
        for (const std::uint32_t pick : picks)
            ++copies[pick];
        std::vector<Copy> results(opacities.size());
        for (std::size_t index = 0; index < opacities.size(); ++index)
            if (copies[index] > 1)
                results[index] = faster ? getFasterCopy(opacities[index], copies[index]) : getCopy(opacities[index], copies[index]);
        for (std::size_t index = 0; index < picks.size(); ++index) {
            const std::uint32_t pick = picks[index];
            const std::uint32_t target = targets[index];
            sources[target] = sources[pick];
            changed[target] = true;
            reset[target] = !faster || target >= count;
        }
        for (std::size_t index = 0; index < opacities.size(); ++index) {
            if (copies[index] == 1)
                continue;
            changed[index] = true;
            reset[index] = true;
            opacities[index] = results[index].opacity;
            for (std::size_t axis = 0; axis < 3; ++axis)
                scales[index * 3 + axis] += std::log(results[index].scaleFactor);
        }
        for (std::size_t index = 0; index < picks.size(); ++index) {
            opacities[targets[index]] = opacities[picks[index]];
            for (std::size_t axis = 0; axis < 3; ++axis)
                scales[std::size_t{targets[index]} * 3 + axis] = scales[std::size_t{picks[index]} * 3 + axis];
        }
    };
    const auto sample = [&](const std::size_t total, const bool aliveOnly) {
        std::vector<double> weights(opacities.size());
        for (std::size_t index = 0; index < opacities.size(); ++index)
            weights[index] = aliveOnly && dead[index] ? 0.0 : opacities[index];
        std::discrete_distribution<std::uint32_t> distribution(weights.begin(), weights.end());
        std::vector<std::uint32_t> picks(total);
        for (std::uint32_t& pick : picks)
            pick = distribution(random);
        return picks;
    };
    std::vector<std::uint32_t> deadIndices;
    for (std::uint32_t index = 0; index < count; ++index)
        if (dead[index])
            deadIndices.push_back(index);
    if (deadIndices.size() == count)
        return fail(ErrorCode::InvalidState, "3DGS MCMC has no visible Gaussian to move the transparent ones to");
    if (!deadIndices.empty())
        share(deadIndices, sample(deadIndices.size(), true));
    const std::uint32_t total = std::max(count, static_cast<std::uint32_t>(std::min<double>(settings.maxGaussians, std::floor((1.0 + growthRate) * count))));
    std::vector<std::uint32_t> added(total - count);
    for (std::uint32_t index = 0; index < added.size(); ++index)
        added[index] = count + index;
    opacities.resize(total);
    scales.resize(std::size_t{total} * 3);
    sources.resize(total);
    changed.resize(total, false);
    reset.resize(total, false);
    if (!added.empty())
        share(added, sample(added.size(), false));
    std::vector<uint> momentIndices(total);
    for (std::uint32_t index = 0; index < total; ++index)
        momentIndices[index] = reset[index] ? Training::GpuAdam::noSource : index;
    if (std::expected<void, Error> uploaded = parameterSources.upload(std::span<const uint>(sources)); !uploaded)
        return uploaded;
    if (std::expected<void, Error> uploaded = momentSources.upload(std::span<const uint>(momentIndices)); !uploaded)
        return uploaded;
    if (std::expected<void, Error> gathered = gatherGroups(total); !gathered)
        return gathered;
    for (std::uint32_t index = 0; index < total; ++index)
        opacities[index] = changed[index] ? getLogit(opacities[index]) : logits[index];
    if (std::expected<void, Error> uploaded = groups[Opacities].parameters.upload(std::span<const float>(opacities)); !uploaded)
        return uploaded;
    if (std::expected<void, Error> uploaded = groups[Scales].parameters.upload(std::span<const float>(scales)); !uploaded)
        return uploaded;
    ++densifications;
    return openSources();
}

std::expected<void, Error> GaussianModel::reorder(const bool prune) {
    std::vector<float> means(std::size_t{count} * 3);
    std::vector<float> opacities(prune ? count : 0);
    std::vector<float> rotations(prune ? std::size_t{count} * 4 : 0);
    if (std::expected<void, Error> read = groups[Means].parameters.download(means); !read)
        return read;
    if (std::expected<void, Error> read = groups[Opacities].parameters.download(opacities); !read)
        return read;
    if (std::expected<void, Error> read = groups[Rotations].parameters.download(rotations); !read)
        return read;
    std::vector<uint> kept;
    kept.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index)
        if (!prune
            || (getSigmoid(opacities[index]) >= finalPruneOpacity
                && getSquaredNorm(std::span<const float>(rotations).subspan(std::size_t{index} * 4, 4)) >= minQuaternionNorm))
            kept.push_back(index);
    if (kept.empty())
        return fail(ErrorCode::InvalidState, "the prune after training removed every Gaussian");
    std::array<float, 3> low{};
    std::array<float, 3> high{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        low[axis] = std::numeric_limits<float>::max();
        high[axis] = std::numeric_limits<float>::lowest();
    }
    for (const uint index : kept)
        for (std::size_t axis = 0; axis < 3; ++axis) {
            low[axis] = std::min(low[axis], means[std::size_t{index} * 3 + axis]);
            high[axis] = std::max(high[axis], means[std::size_t{index} * 3 + axis]);
        }
    constexpr double cells = static_cast<double>((1u << mortonBits) - 1);
    std::vector<std::uint64_t> codes(count, 0);
    for (const uint index : kept)
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const double range = std::max(double{high[axis]} - double{low[axis]}, double{FLT_MIN});
            const double cell = std::clamp((double{means[std::size_t{index} * 3 + axis]} - low[axis]) / range, 0.0, 1.0) * cells;
            codes[index] |= spreadBits(static_cast<std::uint64_t>(cell)) << axis;
        }
    std::ranges::stable_sort(kept, [&](const uint left, const uint right) { return codes[left] < codes[right]; });
    if (std::expected<void, Error> uploaded = parameterSources.upload(std::span<const uint>(kept)); !uploaded)
        return uploaded;
    if (std::expected<void, Error> uploaded = momentSources.upload(std::span<const uint>(kept)); !uploaded)
        return uploaded;
    return gatherGroups(static_cast<std::uint32_t>(kept.size()));
}

std::expected<void, Error> GaussianModel::openFilter(const Scenes::Dataset& dataset) {
    if (dataset.train.empty())
        return fail(ErrorCode::InvalidArgument, "the 3D filter of Mip-Splatting needs train views");
    std::vector<TileSplatting::FilterCamera> cameras;
    float focal = 0.0f;
    for (const Scenes::View& view : dataset.train) {
        const Scenes::Camera& camera = view.camera;
        const float4 intrinsics = camera.intrinsics;
        const float width = static_cast<float>(camera.width);
        const float height = static_cast<float>(camera.height);
        focal = std::max({focal, intrinsics.x, intrinsics.y});
        cameras.push_back({{camera.worldToCamera[0], camera.worldToCamera[1], camera.worldToCamera[2]},
                           {(-filterGuardBand * width - intrinsics.z) / intrinsics.x, ((1.0f + filterGuardBand) * width - intrinsics.z) / intrinsics.x,
                            (-filterGuardBand * height - intrinsics.w) / intrinsics.y, ((1.0f + filterGuardBand) * height - intrinsics.w) / intrinsics.y}});
    }
    filterScale = std::sqrt(filterVariance) / focal;
    if (std::expected<void, Error> opened = filterCameras.open(*device, cameras.size()); !opened)
        return opened;
    if (std::expected<void, Error> uploaded = filterCameras.upload(std::span<const TileSplatting::FilterCamera>(cameras)); !uploaded)
        return uploaded;
    return filterMaximum.open(*device, 1);
}

std::expected<void, Error> GaussianModel::computeFilters() const {
    const TileSplatting::DensifyArguments filtering = getDensifyArguments();
    CommandList list(*device);
    list.dispatch(beginFilters, {1}, filtering);
    list.dispatch(measureFilters, {filtering.threads}, filtering);
    list.dispatch(finishFilters, {filtering.threads}, filtering);
    return submit(std::move(list));
}

template <class T>
std::expected<void, Error> GaussianModel::gather(Buffer<T>& buffer, const Buffer<uint>& sources, const std::uint32_t total, const std::uint32_t stride) {
    Buffer<T> gathered;
    if (std::expected<void, Error> opened = gathered.open(*device, std::size_t{capacity} * stride); !opened)
        return opened;
    CommandList list(*device);
    adam.recordGather(list, buffer.getPtr(), gathered.getPtr(), sources.getPtr(), total, stride);
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return submitted;
    buffer = std::move(gathered);
    return {};
}

std::expected<void, Error> GaussianModel::resetOpacity() const {
    TileSplatting::DensifyArguments reset = getDensifyArguments();
    reset.moments = groups[Opacities].moments.getPtr();
    CommandList list(*device);
    list.dispatch(resetOpacities, {reset.threads}, reset);
    return submit(std::move(list));
}

std::expected<TrainedGaussians, Error> GaussianModel::readGaussians() const {
    std::array<Readback<float>, GroupCount> readbacks;
    CommandList list(*device);
    for (std::size_t group = 0; group < GroupCount; ++group) {
        if (std::expected<void, Error> opened = readbacks[group].open(*device, std::size_t{count} * strides[group]); !opened)
            return std::unexpected(std::move(opened.error()));
        list.download(groups[group].parameters, readbacks[group]);
    }
    if (std::expected<void, Error> submitted = submit(std::move(list)); !submitted)
        return std::unexpected(std::move(submitted.error()));
    std::array<std::span<const float>, GroupCount> values;
    for (std::size_t group = 0; group < GroupCount; ++group) {
        std::expected<std::span<const float>, Error> read = readbacks[group].read();
        if (!read)
            return std::unexpected(std::move(read.error()));
        values[group] = *read;
    }
    TrainedGaussians gaussians;
    gaussians.shDegree = getShDegree();
    gaussians.means.assign(values[Means].begin(), values[Means].end());
    gaussians.scales.resize(values[Scales].size());
    std::ranges::transform(values[Scales], gaussians.scales.begin(), [](const float logScale) { return std::exp(logScale); });
    gaussians.opacities.resize(count);
    std::ranges::transform(values[Opacities], gaussians.opacities.begin(), [](const float logit) { return 1.0f / (1.0f + std::exp(-logit)); });
    gaussians.quaternions.resize(std::size_t{count} * 4);
    gaussians.sh.resize(std::size_t{count} * shCount * 3);
    for (std::size_t index = 0; index < count; ++index) {
        const std::span<const float> wxyz = values[Rotations].subspan(index * 4, 4);
        const float norm = std::sqrt(wxyz[0] * wxyz[0] + wxyz[1] * wxyz[1] + wxyz[2] * wxyz[2] + wxyz[3] * wxyz[3]);
        for (std::size_t component = 0; component < 4; ++component)
            gaussians.quaternions[index * 4 + component] = wxyz[(component + 1) % 4] / norm;
        const std::span<float> sh = std::span(gaussians.sh).subspan(index * shCount * 3, shCount * 3);
        std::ranges::copy(values[FeaturesDc].subspan(index * 3, 3), sh.begin());
        std::ranges::copy(values[FeaturesRest].subspan(index * (shCount - 1) * 3, (shCount - 1) * 3), sh.begin() + 3);
    }
    return gaussians;
}

Statistics GaussianModel::getStatistics() const {
    std::size_t floats = 0;
    for (const std::uint32_t stride : strides)
        floats += stride;
    return {count, std::size_t{count} * floats * sizeof(float)};
}

}
