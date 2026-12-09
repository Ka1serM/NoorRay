#include <array>
#include <format>
#include <print>

#include "DiffRenderer.Tests/Tests.h"
#include "DiffRenderer/Methods/DirectVolume/DirectVolume.h"
#include "DiffRenderer/Training/Comparison.h"

namespace DiffRenderer::Tests {

using namespace NoorRHI;

namespace {

constexpr int iterations = 600;
constexpr double minimumPsnr = 45.0;

}

//! Learns the transfer function of the head phantom from its views; the images must match, while the transfer function itself is not unique.
Result testDirectVolume(Device& device) {
    const std::expected<Scenes::Dataset, std::string> dataset = Scenes::loadDataset("volume-phantom", {}, {});
    if (!dataset)
        return std::unexpected(dataset.error());
    Methods::DirectVolume method;
    const std::array<Methods::Method*, 1> methods{&method};
    const Training::Budget budget{.iterations = iterations, .seconds = 0.0, .evaluateEvery = 0, .testStride = 4};
    const Methods::Settings settings{.seed = 3, .iterations = iterations};
    Training::Comparison comparison;
    if (Result opened = check(comparison.open(device, *dataset, methods, budget, settings, "/var/tmp/diffrenderer-dvr-test")); !opened)
        return opened;
    while (!comparison.isFinished()) {
        if (comparison.getCurrentIndex() == 0 && comparison.getResults().front().getIterations() == iterations - 1) {
            const auto [colorError, extinctionError] = method.getTransferFunctionError();
            std::println("transfer function error: colour {:.4f}, extinction {:.4f}", colorError, extinctionError);
        }
        if (Result stepped = check(comparison.step()); !stepped)
            return stepped;
    }
    const Training::MethodResult& result = comparison.getResults().front();
    const double psnr = result.evaluations.back().psnr;
    std::println("dvr-tf: test PSNR {:.2f} dB, loss {:.6f} -> {:.6f}, {:.1f} s", psnr, result.losses.front(), result.losses.back(), result.trainSeconds);
    if (psnr < minimumPsnr)
        return std::unexpected(std::format("the test PSNR {:.2f} dB is below {:.1f} dB", psnr, minimumPsnr));
    return {};
}

}
