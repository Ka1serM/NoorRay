#include "NoorRay/Render/PipelineCache.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <format>
#include <string_view>
#include <thread>
#include <utility>

#include "NoorRHI/Device/Interop.h"
#include "NoorRay/Core/Hash.h"
#include "NoorRay/Core/Log.h"
#include "NoorRay/Materials/Graph.h"
#include "NoorRay/Materials/GraphShader.h"
#include "NoorRay/Render/VariantKey.h"
#include "NoorRayShadersVariants.h"

namespace NoorRay::Render {

namespace {

//! The number of graph sets whose material kernels stay, so that a switch between the scenes of the sessions does not compile again.
constexpr std::size_t keptSets = 4;

//! A density graph of zero outputs for the medium kernels without exact density: NVIDIA stalls compiling the placeholder graph, which calls every helper.
std::expected<Materials::GraphCode, Core::Error> writeEmptyGraphCode() {
    Materials::GraphBuilder builder;
    const std::uint32_t zero = builder.constant(Core::float4{0.0f, 0.0f, 0.0f, 0.0f});
    for (std::size_t output = 0; output < Materials::graphOutputCount; ++output)
        builder.setOutput(static_cast<Materials::GraphOutput>(output), zero);
    Materials::Graph graph;
    if (auto opened = graph.open(builder.take(), "the empty volume graph"); !opened)
        return std::unexpected(std::move(opened.error()));
    return Materials::writeGraphCode(graph);
}

//! The compile time after which the pipeline cache goes to its file, so that a session that ends without closing the device keeps its kernels.
constexpr std::chrono::milliseconds saveAfter{500};

}

void PipelineCache::markReady(NoorRHI::Device& device, bool& ready, const std::chrono::steady_clock::time_point start, const std::string_view what) {
    if (std::exchange(ready, true))
        return;
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    Core::Log::info("compiled {}, ready {} ms after the request", what, elapsed.count());
    unsaved += elapsed;
    if (unsaved < saveAfter)
        return;
    unsaved = {};
    NoorRHI::Interop::savePipelineCacheInBackground(device);
}

PipelineCache::GraphSet PipelineCache::makeSet(const std::span<const std::shared_ptr<const Materials::GraphCode>> codes,
                                               const std::span<const std::shared_ptr<const Materials::GraphCode>> alphaCodes) {
    GraphSet set{Core::hashSeed, {}, Core::hashSeed};
    for (const std::shared_ptr<const Materials::GraphCode>& code : codes) {
        set.key = Core::combineHash(set.key, code->key);
        set.graphs.push_back(code->key);
    }
    for (const std::shared_ptr<const Materials::GraphCode>& code : alphaCodes)
        set.alphaKey = Core::combineHash(set.alphaKey, code->key);
    set.key = Core::combineHash(set.key, set.alphaKey);
    return set;
}

std::expected<void, Core::Error> PipelineCache::setGraphCodes(NoorRHI::Device& device, const std::span<const std::shared_ptr<const Materials::GraphCode>> codes,
                                                              const std::span<const std::shared_ptr<const Materials::GraphCode>> alphaCodes) {
    if (current.key != 0 && std::ranges::equal(codes, current.codes) && std::ranges::equal(alphaCodes, current.alphaCodes))
        return {};
    current.codes.assign(codes.begin(), codes.end());
    current.alphaCodes.assign(alphaCodes.begin(), alphaCodes.end());
    if (auto spliced = spliceMaterials(current.codes); !spliced)
        return spliced;
    for (const std::shared_ptr<const Materials::GraphCode>& code : current.codes)
        if (auto opened = openMaterial(device, *code); !opened)
            return std::unexpected(std::move(opened.error()));
    GraphSet set = makeSet(current.codes, current.alphaCodes);
    current.key = set.key;
    current.alphaKey = set.alphaKey;
    if (auto opened = openAlphaDonors(current.alphaCodes); !opened)
        return opened;
    std::erase_if(recentSets, [&](const GraphSet& other) { return other.key == set.key; });
    recentSets.push_back(std::move(set));
    dropUnusedSets();
    return {};
}

std::expected<void, Core::Error> PipelineCache::stageGraphCodes(NoorRHI::Device& device,
                                                                const std::span<const std::shared_ptr<const Materials::GraphCode>> codes,
                                                                const std::span<const std::shared_ptr<const Materials::GraphCode>> alphaCodes,
                                                                const std::shared_ptr<const Materials::GraphCode>& volume) {
    if (staged && std::ranges::equal(codes, staged->codes) && std::ranges::equal(alphaCodes, staged->alphaCodes) && staged->volume == volume)
        return {};
    Graphs next{{codes.begin(), codes.end()}, {alphaCodes.begin(), alphaCodes.end()}, volume};
    if (auto spliced = spliceMaterials(next.codes); !spliced)
        return spliced;
    for (const std::shared_ptr<const Materials::GraphCode>& code : next.codes)
        if (auto opened = openMaterial(device, *code); !opened)
            return std::unexpected(std::move(opened.error()));
    GraphSet set = makeSet(next.codes, next.alphaCodes);
    next.key = set.key;
    next.alphaKey = set.alphaKey;
    if (auto opened = openAlphaDonors(next.alphaCodes); !opened)
        return opened;
    staged = std::move(next);
    std::erase_if(recentSets, [&](const GraphSet& other) { return other.key == set.key; });
    recentSets.push_back(std::move(set));
    if (staged->volume)
        keepVolumeCode(staged->volume->key);
    dropUnusedSets();
    return {};
}

std::expected<void, Core::Error> PipelineCache::openAlphaDonors(const std::span<const std::shared_ptr<const Materials::GraphCode>> codes) {
    std::vector<std::pair<const Materials::GraphCode*, AlphaDonor*>> pending;
    for (const std::shared_ptr<const Materials::GraphCode>& code : codes) {
        std::unique_ptr<AlphaDonor>& donor = alphaDonors[code->key];
        if (donor)
            continue;
        donor = std::make_unique<AlphaDonor>();
        pending.emplace_back(code.get(), donor.get());
    }
    std::vector<std::expected<void, Core::Error>> results(pending.size());
    std::atomic<std::size_t> next = 0;
    {
        std::vector<std::jthread> workers(std::min<std::size_t>(std::max(std::thread::hardware_concurrency(), 1u), pending.size()));
        for (std::jthread& worker : workers)
            worker = std::jthread([&] {
                for (std::size_t index = next++; index < pending.size(); index = next++)
                    results[index] = Materials::spliceGraphShader(*Shaders::alphaGraph[0], *pending[index].first, pending[index].second->code,
                                                                  pending[index].second->shader, Materials::alphaGraphFunctionName);
            });
    }
    for (std::size_t index = 0; index < pending.size(); ++index)
        if (!results[index]) {
            for (const auto& [code, donor] : pending)
                alphaDonors.erase(code->key);
            return results[index];
        }
    return {};
}

void PipelineCache::dropUnusedSets() {
    const auto kept = [&](const GraphSet& set) { return set.key == current.key || (staged && set.key == staged->key); };
    while (recentSets.size() > keptSets) {
        const auto oldest = std::ranges::find_if(recentSets, [&](const GraphSet& set) { return !kept(set); });
        if (oldest == recentSets.end())
            break;
        recentSets.erase(oldest);
    }
    const auto unused = [&](const auto& item) {
        return std::ranges::none_of(recentSets, [&](const GraphSet& set) { return std::ranges::contains(set.graphs, item.first); });
    };
    std::erase_if(materials, unused);
    std::erase_if(graphKernels, [&](const auto& item) {
        const std::uint64_t key = item.second->alphaKey;
        return key != 0 && std::ranges::none_of(recentSets, [&](const GraphSet& set) { return set.alphaKey == key; });
    });
    const auto donates = [&](const std::span<const std::shared_ptr<const Materials::GraphCode>> codes, const std::uint64_t key) {
        return std::ranges::contains(codes, key, [](const auto& code) { return code->key; });
    };
    std::erase_if(alphaDonors,
                  [&](const auto& item) { return !donates(current.alphaCodes, item.first) && !(staged && donates(staged->alphaCodes, item.first)); });
}

void PipelineCache::setVolumeGraphCode(const std::shared_ptr<const Materials::GraphCode>& code) {
    current.volume = code;
    if (current.volume)
        keepVolumeCode(current.volume->key);
}

void PipelineCache::keepVolumeCode(const std::uint64_t key) {
    if (!recentVolumeCodes.empty() && recentVolumeCodes.back() == key)
        return;
    std::erase(recentVolumeCodes, key);
    recentVolumeCodes.push_back(key);
    const auto kept = [&](const std::uint64_t other) {
        return (current.volume && other == current.volume->key) || (staged && staged->volume && other == staged->volume->key);
    };
    while (recentVolumeCodes.size() > keptSets) {
        const auto oldest = std::ranges::find_if(recentVolumeCodes, [&](const std::uint64_t other) { return !kept(other); });
        if (oldest == recentVolumeCodes.end())
            break;
        recentVolumeCodes.erase(oldest);
    }
    std::erase_if(graphKernels, [&](const auto& item) {
        const std::uint64_t volumeKey = item.second->volumeKey;
        return volumeKey != 0 && volumeKey != emptyVolumeCode.key && !std::ranges::contains(recentVolumeCodes, volumeKey);
    });
}

std::expected<PipelineCache::GraphCalls, Core::Error> PipelineCache::getGraphCalls(const NoorRHI::Shader& shader) {
    if (const auto found = graphCallers.find(&shader); found != graphCallers.end())
        return found->second;
    std::expected<bool, Core::Error> volume = Materials::hasGraphFunction(shader.code[0]);
    if (!volume)
        return std::unexpected(std::move(volume.error()));
    std::expected<bool, Core::Error> alpha = Materials::hasGraphFunction(shader.code[0], Materials::alphaGraphSwitchName);
    if (!alpha)
        return std::unexpected(std::move(alpha.error()));
    //! The kernel code keeps the alpha graph switch for every specialization, and only one with the alpha test runs it.
    const bool alphaTest = (shader.specialization & static_cast<std::uint32_t>(LinkConstant::HasAlphaTest)) != 0;
    const GraphCalls calls{*volume, *alpha && alphaTest};
    graphCallers.emplace(&shader, calls);
    return calls;
}

std::expected<PipelineCache::Compute*, Core::Error> PipelineCache::openGraphs(NoorRHI::Device& device, const NoorRHI::Shader& shader, const GraphCalls calls,
                                                                              const bool async, const Graphs& graphs) {
    if (emptyVolumeCode.code.empty()) {
        std::expected<Materials::GraphCode, Core::Error> empty = writeEmptyGraphCode();
        if (!empty)
            return std::unexpected(std::move(empty.error()));
        emptyVolumeCode = std::move(*empty);
    }
    if (graphs.key == 0)
        return Core::fail(Core::ErrorCode::InvalidState, std::format("{} runs graphs, but the pipeline cache has no graph codes", shader.entryPoint));
    const Materials::GraphCode& volume = graphs.volume ? *graphs.volume : emptyVolumeCode;
    const std::uint64_t volumeKey = calls.volume ? volume.key : 0;
    const std::uint64_t alphaKey = calls.alpha ? graphs.alphaKey : 0;
    const std::uint64_t key =
        Core::combineHash(Core::combineHash(Core::hashValue(reinterpret_cast<std::uintptr_t>(&shader), Core::hashSeed), volumeKey), alphaKey);
    std::unique_ptr<Compute>& entry = graphKernels[key];
    if (entry)
        return entry.get();
    entry = std::make_unique<Compute>();
    entry->start = std::chrono::steady_clock::now();
    entry->volumeKey = volumeKey;
    entry->alphaKey = alphaKey;
    std::array<std::vector<std::byte>, 4> spliced;
    NoorRHI::Shader base = shader;
    if (calls.volume) {
        if (auto done = Materials::spliceGraphShader(shader, volume, spliced, base); !done) {
            graphKernels.erase(key);
            return std::unexpected(std::move(done.error()));
        }
    }
    if (!calls.alpha) {
        entry->code = std::move(spliced);
        entry->shader = base;
    }
    std::vector<const NoorRHI::Shader*> donors;
    donors.reserve(graphs.alphaCodes.size());
    for (const std::shared_ptr<const Materials::GraphCode>& code : graphs.alphaCodes)
        donors.push_back(&alphaDonors.at(code->key)->shader);
    //! The volume graph goes in first: the link copies a graph function of each alpha graph, which the splice would take for the volume graph.
    if (calls.alpha) {
        if (auto done = Materials::linkAlphaGraphShader(base, donors, entry->code, entry->shader); !done) {
            graphKernels.erase(key);
            return std::unexpected(std::move(done.error()));
        }
    }
    //! Only the kernel without scene graphs stays on disk for good; the code of a scene's graphs shares the bounded space of the material kernels.
    entry->shader.keepsPipeline = !(calls.volume && graphs.volume) && donors.empty();
    Core::Log::info("compiling {} with the volume graph {:016x} and {} alpha graphs {:016x}{}", shader.entryPoint, volumeKey, donors.size(), alphaKey,
                    async ? " in the background" : "");
    if (auto opened = async ? entry->pipeline.openAsync(device, entry->shader) : entry->pipeline.open(device, entry->shader); !opened) {
        graphKernels.erase(key);
        Core::Log::error("compiling {} with the volume graph {:016x} and the alpha graphs {:016x} failed: {}", shader.entryPoint, volumeKey, alphaKey,
                         opened.error().message);
        return Core::fail(std::move(opened.error()));
    }
    return entry.get();
}

std::expected<PipelineCache::Compute*, Core::Error> PipelineCache::openCompute(NoorRHI::Device& device, const NoorRHI::Shader& shader, const bool async,
                                                                               const bool next) {
    std::expected<GraphCalls, Core::Error> calls = getGraphCalls(shader);
    if (!calls)
        return std::unexpected(std::move(calls.error()));
    if (calls->volume || calls->alpha)
        return openGraphs(device, shader, *calls, async, next && staged ? *staged : current);
    std::unique_ptr<Compute>& entry = computes[&shader];
    if (entry)
        return entry.get();
    entry = std::make_unique<Compute>();
    entry->start = std::chrono::steady_clock::now();
    Core::Log::info("compiling {}{}", shader.entryPoint, async ? " in the background" : "");
    if (auto opened = async ? entry->pipeline.openAsync(device, shader) : entry->pipeline.open(device, shader); !opened) {
        computes.erase(&shader);
        Core::Log::error("compiling {} failed: {}", shader.entryPoint, opened.error().message);
        return Core::fail(std::move(opened.error()));
    }
    return entry.get();
}

std::expected<void, Core::Error> PipelineCache::spliceMaterials(const std::span<const std::shared_ptr<const Materials::GraphCode>> codes) {
    std::vector<std::pair<const Materials::GraphCode*, Material*>> pending;
    for (const std::shared_ptr<const Materials::GraphCode>& code : codes) {
        std::unique_ptr<Material>& entry = materials[code->key];
        if (entry)
            continue;
        entry = std::make_unique<Material>();
        entry->start = std::chrono::steady_clock::now();
        pending.emplace_back(code.get(), entry.get());
    }
    std::vector<std::expected<void, Core::Error>> results(pending.size());
    std::atomic<std::size_t> next = 0;
    {
        std::vector<std::jthread> workers(std::min<std::size_t>(std::max(std::thread::hardware_concurrency(), 1u), pending.size()));
        for (std::jthread& worker : workers)
            worker = std::jthread([&] {
                for (std::size_t index = next++; index < pending.size(); index = next++) {
                    results[index] = Materials::spliceGraphShader(*Shaders::evaluateMaterials[0], *pending[index].first, pending[index].second->code,
                                                                  pending[index].second->shader);
                }
            });
    }
    for (std::size_t index = 0; index < pending.size(); ++index)
        if (!results[index]) {
            materials.erase(pending[index].first->key);
            return results[index];
        }
    return {};
}

std::expected<PipelineCache::Material*, Core::Error> PipelineCache::openMaterial(NoorRHI::Device& device, const Materials::GraphCode& code) {
    std::unique_ptr<Material>& entry = materials[code.key];
    if (entry && entry->submitted)
        return entry.get();
    if (!entry) {
        entry = std::make_unique<Material>();
        entry->start = std::chrono::steady_clock::now();
        if (auto spliced = Materials::spliceGraphShader(*Shaders::evaluateMaterials[0], code, entry->code, entry->shader); !spliced) {
            materials.erase(code.key);
            return std::unexpected(std::move(spliced.error()));
        }
    }
    entry->shader.keepsPipeline = false;
    Core::Log::info("compiling the material kernel of the graph {:016x} in the background", code.key);
    if (auto opened = entry->pipeline.openAsync(device, entry->shader); !opened) {
        materials.erase(code.key);
        Core::Log::error("compiling the material kernel of the graph {:016x} failed: {}", code.key, opened.error().message);
        return Core::fail(std::move(opened.error()));
    }
    entry->submitted = true;
    return entry.get();
}

std::expected<const NoorRHI::ComputePipeline*, Core::Error> PipelineCache::getMaterial(NoorRHI::Device& device, const std::uint32_t program) {
    if (program == 0)
        return get(device, *Shaders::evaluateFixedMaterials[0]);
    if (program > current.codes.size())
        return Core::fail(Core::ErrorCode::InvalidArgument, std::format("the material program {} has no graph", program));
    const Materials::GraphCode& code = *current.codes[program - 1];
    std::expected<Material*, Core::Error> entry = openMaterial(device, code);
    if (!entry)
        return std::unexpected(std::move(entry.error()));
    if (auto waited = (*entry)->pipeline.wait(); !waited) {
        Core::Log::error("compiling the material kernel of the graph {:016x} failed: {}", code.key, waited.error().message);
        return Core::fail(std::move(waited.error()));
    }
    markReady(device, (*entry)->ready, (*entry)->start, std::format("the material kernel of the graph {:016x}", code.key));
    return &(*entry)->pipeline;
}

std::expected<const NoorRHI::ComputePipeline*, Core::Error> PipelineCache::get(NoorRHI::Device& device, const NoorRHI::Shader& shader) {
    std::expected<Compute*, Core::Error> entry = openCompute(device, shader, false, false);
    if (!entry)
        return std::unexpected(std::move(entry.error()));
    if (auto waited = (*entry)->pipeline.wait(); !waited) {
        Core::Log::error("compiling {} failed: {}", shader.entryPoint, waited.error().message);
        return Core::fail(std::move(waited.error()));
    }
    markReady(device, (*entry)->ready, (*entry)->start, shader.entryPoint);
    return &(*entry)->pipeline;
}

std::expected<bool, Core::Error> PipelineCache::isReady(NoorRHI::Device& device, const NoorRHI::Shader& shader, const bool next) {
    std::expected<Compute*, Core::Error> entry = openCompute(device, shader, true, next);
    if (!entry)
        return std::unexpected(std::move(entry.error()));
    if (!(*entry)->pipeline.isReady())
        return false;
    if (auto waited = (*entry)->pipeline.wait(); !waited) {
        Core::Log::error("compiling {} failed: {}", shader.entryPoint, waited.error().message);
        return Core::fail(std::move(waited.error()));
    }
    markReady(device, (*entry)->ready, (*entry)->start, shader.entryPoint);
    return true;
}

void PipelineCache::countMaterials(NoorRHI::Device& device, CompileProgress& progress, const bool next) {
    for (const std::shared_ptr<const Materials::GraphCode>& code : next&& staged ? staged->codes : current.codes) {
        const auto found = materials.find(code->key);
        if (found == materials.end() || !found->second->submitted)
            continue;
        ++progress.total;
        Material& material = *found->second;
        if (!material.pipeline.isReady())
            continue;
        ++progress.ready;
        markReady(device, material.ready, material.start, std::format("the material kernel of the graph {:016x}", code->key));
    }
}

}
