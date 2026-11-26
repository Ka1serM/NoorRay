#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <print>
#include <random>
#include <span>
#include <utility>
#include <vector>

#define ZLIB_CONST
#include <zlib.h>

#include "DiffRenderer.Tests/Tests.h"
#include "DiffRenderer/Methods/GaussianSpz.h"

namespace DiffRenderer::Tests {

namespace {

constexpr std::size_t gaussianCount = 600;
constexpr std::uint32_t shDegree = 3;
constexpr std::size_t shCount = 16;
constexpr std::size_t restCount = 15;
constexpr std::size_t headerSize = 16;
constexpr std::size_t inflateStep = std::size_t{1} << 16;
constexpr float roundingSlack = 1e-5f;
constexpr std::array<float, restCount> shFlips{-1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1};
constexpr std::array<float, 3> axisFlips{1, -1, -1};

std::expected<std::vector<std::uint8_t>, std::string> readGzip(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return std::unexpected(std::format("{} does not open", path.string()));
    const std::vector<std::uint8_t> compressed{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    z_stream stream{};
    if (inflateInit2(&stream, 16 + MAX_WBITS) != Z_OK)
        return std::unexpected("zlib does not start a gzip stream");
    stream.next_in = compressed.data();
    stream.avail_in = static_cast<uInt>(compressed.size());
    std::vector<std::uint8_t> data;
    int status = Z_OK;
    while (status == Z_OK) {
        const std::size_t size = data.size();
        data.resize(size + inflateStep);
        stream.next_out = data.data() + size;
        stream.avail_out = static_cast<uInt>(inflateStep);
        status = inflate(&stream, Z_NO_FLUSH);
        data.resize(size + inflateStep - stream.avail_out);
    }
    inflateEnd(&stream);
    if (status != Z_STREAM_END || stream.avail_in != 0)
        return std::unexpected(std::format("the SPZ file is not one complete gzip stream: zlib status {}", status));
    return data;
}

std::uint32_t readLittleEndian(const std::span<const std::uint8_t> bytes) {
    std::uint32_t value = 0;
    for (std::size_t index = 0; index < bytes.size(); ++index)
        value |= std::uint32_t{bytes[index]} << (8 * index);
    return value;
}

float readPosition(const std::span<const std::uint8_t> bytes) {
    const std::uint32_t value = readLittleEndian(bytes);
    const std::int32_t signedValue = (value & 0x800000u) != 0 ? static_cast<std::int32_t>(value | 0xff000000u) : static_cast<std::int32_t>(value);
    return static_cast<float>(signedValue) / 4096.0f;
}

Methods::TrainedGaussians makeGaussians() {
    std::mt19937 random(29);
    std::uniform_real_distribution<float> position(-40.0f, 40.0f);
    std::uniform_real_distribution<float> logScale(-9.0f, 5.0f);
    std::uniform_real_distribution<float> opacity(0.0f, 1.0f);
    std::uniform_real_distribution<float> color(-2.0f, 2.0f);
    std::uniform_real_distribution<float> sh(-0.8f, 0.8f);
    std::normal_distribution<float> component(0.0f, 1.0f);
    Methods::TrainedGaussians gaussians;
    gaussians.shDegree = shDegree;
    gaussians.antialiased = true;
    for (std::size_t index = 0; index < gaussianCount; ++index) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            gaussians.means.push_back(position(random));
            gaussians.scales.push_back(std::exp(logScale(random)));
        }
        const std::array<float, 4> quaternion{component(random), component(random), component(random), component(random)};
        const float norm = std::sqrt(quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1] + quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3]);
        for (const float value : quaternion)
            gaussians.quaternions.push_back(value / norm);
        gaussians.opacities.push_back(opacity(random));
        for (std::size_t channel = 0; channel < 3; ++channel)
            gaussians.sh.push_back(color(random));
        for (std::size_t value = 3; value < shCount * 3; ++value)
            gaussians.sh.push_back(sh(random));
    }
    gaussians.means[0] = 2047.9f;
    gaussians.means[4] = -2047.9f;
    return gaussians;
}

struct Errors {
    float position = 0.0f;
    float opacity = 0.0f;
    float color = 0.0f;
    float logScale = 0.0f;
    float rotation = 0.0f;
    float firstBand = 0.0f;
    float higherBands = 0.0f;
};

//! Decodes the layout of the SPZ format description apart from the writer, so the test checks the format and not only an inverse.
std::expected<Errors, std::string> compare(const Methods::TrainedGaussians& gaussians, const std::span<const std::uint8_t> data) {
    const std::size_t count = gaussians.opacities.size();
    if (data.size() != headerSize + count * (9 + 1 + 3 + 3 + 3 + restCount * 3))
        return std::unexpected(std::format("the SPZ data have {} bytes", data.size()));
    if (readLittleEndian(data.subspan(0, 4)) != 0x5053474e || readLittleEndian(data.subspan(4, 4)) != 2 || readLittleEndian(data.subspan(8, 4)) != count
        || data[12] != shDegree || data[13] != 12 || data[14] != 1 || data[15] != 0)
        return std::unexpected("the SPZ header is wrong");
    const std::span<const std::uint8_t> positions = data.subspan(headerSize, count * 9);
    const std::span<const std::uint8_t> alphas = data.subspan(headerSize + count * 9, count);
    const std::span<const std::uint8_t> colors = data.subspan(headerSize + count * 10, count * 3);
    const std::span<const std::uint8_t> scales = data.subspan(headerSize + count * 13, count * 3);
    const std::span<const std::uint8_t> rotations = data.subspan(headerSize + count * 16, count * 3);
    const std::span<const std::uint8_t> sh = data.subspan(headerSize + count * 19);
    Errors errors;
    for (std::size_t index = 0; index < count; ++index) {
        errors.opacity = std::max(errors.opacity, std::abs(alphas[index] / 255.0f - gaussians.opacities[index]));
        const std::span<const float> xyzw = std::span(gaussians.quaternions).subspan(index * 4, 4);
        const float sign = xyzw[3] < 0.0f ? -1.0f : 1.0f;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const std::size_t value = index * 3 + axis;
            const float position = readPosition(positions.subspan(value * 3, 3));
            errors.position = std::max(errors.position, std::abs(position - gaussians.means[value] * axisFlips[axis]));
            const float color = (colors[value] / 255.0f - 0.5f) / 0.15f;
            errors.color = std::max(errors.color, std::abs(color - gaussians.sh[index * shCount * 3 + axis]));
            const float logScale = scales[value] / 16.0f - 10.0f;
            errors.logScale = std::max(errors.logScale, std::abs(logScale - std::log(gaussians.scales[value])));
            const float rotation = rotations[value] / 127.5f - 1.0f;
            errors.rotation = std::max(errors.rotation, std::abs(rotation - xyzw[axis] * axisFlips[axis] * sign));
        }
        for (std::size_t coefficient = 1; coefficient < shCount; ++coefficient)
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const float decoded = (sh[(index * restCount + coefficient - 1) * 3 + channel] - 128.0f) / 128.0f;
                const float error = std::abs(decoded - gaussians.sh[(index * shCount + coefficient) * 3 + channel] * shFlips[coefficient - 1]);
                float& band = coefficient <= 3 ? errors.firstBand : errors.higherBands;
                band = std::max(band, error);
            }
    }
    return errors;
}

}

Result testSpz(NoorRHI::Device&) {
    const std::filesystem::path folder = "/var/tmp/diffrenderer-spz-test";
    std::filesystem::create_directories(folder);
    const Methods::TrainedGaussians gaussians = makeGaussians();
    if (const std::expected<void, std::string> written = Methods::writeGaussianSpz(gaussians, folder / "gaussians.spz"); !written)
        return std::unexpected(written.error());
    const std::expected<std::vector<std::uint8_t>, std::string> data = readGzip(folder / "gaussians.spz");
    if (!data)
        return std::unexpected(data.error());
    const std::expected<Errors, std::string> errors = compare(gaussians, *data);
    if (!errors)
        return std::unexpected(errors.error());
    std::println("spz: {} bytes for {} Gaussians, errors position {:.2e} opacity {:.2e} color {:.2e} log scale {:.2e} rotation {:.2e} sh {:.2e} {:.2e}",
                 std::filesystem::file_size(folder / "gaussians.spz"), gaussianCount, errors->position, errors->opacity, errors->color, errors->logScale,
                 errors->rotation, errors->firstBand, errors->higherBands);
    const std::array<std::pair<float, float>, 7> bounds{{{errors->position, 0.5f / 4096.0f},
                                                         {errors->opacity, 0.5f / 255.0f},
                                                         {errors->color, 0.5f / (0.15f * 255.0f)},
                                                         {errors->logScale, 0.5f / 16.0f},
                                                         {errors->rotation, 0.5f / 127.5f},
                                                         {errors->firstBand, 4.5f / 128.0f},
                                                         {errors->higherBands, 8.5f / 128.0f}}};
    if (!std::ranges::all_of(bounds, [](const std::pair<float, float>& bound) { return bound.first <= bound.second + roundingSlack; }))
        return std::unexpected("an SPZ value differs by more than its quantization step");
    Methods::TrainedGaussians far = gaussians;
    far.means[1] = 2048.0f;
    if (Methods::writeGaussianSpz(far, folder / "far.spz"))
        return std::unexpected("the SPZ writer takes a position that 24 bits do not hold");
    Methods::TrainedGaussians uneven = gaussians;
    uneven.scales.pop_back();
    if (Methods::writeGaussianSpz(uneven, folder / "uneven.spz"))
        return std::unexpected("the SPZ writer takes arrays of different lengths");
    return {};
}

}
