#include "DiffRenderer/Methods/GaussianSpz.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <span>
#include <vector>

#define ZLIB_CONST
#include <zlib.h>

namespace DiffRenderer::Methods {

namespace {

constexpr std::uint32_t magic = 0x5053474e;
constexpr std::uint32_t version = 2;
constexpr std::uint8_t fractionalBits = 12;
constexpr std::uint8_t antialiasedFlag = 0x1;
constexpr std::size_t shCount = 16;
constexpr float colorScale = 0.15f;
constexpr float maxPosition = 1 << 23;
constexpr float minScale = 1e-12f;
//! The default packing of SPZ keeps 5 bits of the degree 1 coefficients and 4 bits of the higher ones.
constexpr std::int32_t firstBandBucket = 8;
constexpr std::int32_t higherBandBucket = 16;
constexpr std::size_t firstBandCount = 3;
//! COLMAP and the PLY of 3DGS use RDF axes; RUB keeps x and flips y and z, which flips the sign of these SH coefficients after the first.
constexpr std::array<float, shCount - 1> shFlips{-1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1};
constexpr std::array<float, 3> axisFlips{1, -1, -1};
constexpr int gzipWindowBits = 16 + MAX_WBITS;
constexpr int memoryLevel = 9;
constexpr std::size_t compressionStep = std::size_t{1} << 20;

std::uint8_t toByte(const float value) {
    return static_cast<std::uint8_t>(std::clamp(std::round(value), 0.0f, 255.0f));
}

std::uint8_t quantizeSh(const float value, const std::int32_t bucket) {
    const auto level = static_cast<std::int32_t>(std::round(value * 128.0f) + 128.0f);
    return static_cast<std::uint8_t>(std::clamp((level + bucket / 2) / bucket * bucket, 0, 255));
}

void appendLittleEndian(std::vector<std::uint8_t>& bytes, const std::uint32_t value, const std::size_t size) {
    for (std::size_t index = 0; index < size; ++index)
        bytes.push_back(static_cast<std::uint8_t>(value >> (8 * index)));
}

std::expected<std::vector<std::uint8_t>, std::string> compressGzip(const std::span<const std::uint8_t> data) {
    z_stream stream{};
    if (deflateInit2(&stream, Z_DEFAULT_COMPRESSION, Z_DEFLATED, gzipWindowBits, memoryLevel, Z_DEFAULT_STRATEGY) != Z_OK)
        return std::unexpected("zlib does not start a gzip stream");
    std::vector<std::uint8_t> compressed;
    std::size_t offset = 0;
    int status = Z_OK;
    while (status == Z_OK) {
        if (stream.avail_in == 0) {
            const std::size_t size = std::min(data.size() - offset, compressionStep);
            stream.next_in = data.data() + offset;
            stream.avail_in = static_cast<uInt>(size);
            offset += size;
        }
        const std::size_t written = compressed.size();
        compressed.resize(written + compressionStep);
        stream.next_out = compressed.data() + written;
        stream.avail_out = static_cast<uInt>(compressionStep);
        status = deflate(&stream, offset == data.size() ? Z_FINISH : Z_NO_FLUSH);
        compressed.resize(written + compressionStep - stream.avail_out);
    }
    deflateEnd(&stream);
    if (status != Z_STREAM_END)
        return std::unexpected(std::format("zlib does not compress the SPZ data: error {}", status));
    return compressed;
}

}

std::expected<void, std::string> writeGaussianSpz(const TrainedGaussians& gaussians, const std::filesystem::path& path) {
    const std::size_t count = gaussians.opacities.size();
    const std::size_t rest = std::size_t{gaussians.shDegree + 1} * (gaussians.shDegree + 1) - 1;
    if (gaussians.shDegree > 3 || gaussians.means.size() != count * 3 || gaussians.scales.size() != count * 3 || gaussians.quaternions.size() != count * 4
        || gaussians.sh.size() != count * shCount * 3)
        return std::unexpected("the trained Gaussians have arrays of different lengths");
    for (const std::vector<float>* values : {&gaussians.means, &gaussians.quaternions, &gaussians.scales, &gaussians.opacities, &gaussians.sh})
        if (!std::ranges::all_of(*values, [](const float value) { return std::isfinite(value); }))
            return std::unexpected("the trained Gaussians have values that are not finite");
    if (!std::ranges::all_of(gaussians.means, [](const float value) { return std::abs(std::round(value * (1 << fractionalBits))) < maxPosition; }))
        return std::unexpected(std::format("a Gaussian is farther than {} from the origin, which the 24-bit positions of SPZ do not hold",
                                           maxPosition / (1 << fractionalBits)));
    std::vector<std::uint8_t> data;
    data.reserve(16 + count * (19 + rest * 3));
    appendLittleEndian(data, magic, 4);
    appendLittleEndian(data, version, 4);
    appendLittleEndian(data, static_cast<std::uint32_t>(count), 4);
    appendLittleEndian(data, gaussians.shDegree, 1);
    appendLittleEndian(data, fractionalBits, 1);
    appendLittleEndian(data, gaussians.antialiased ? antialiasedFlag : 0, 1);
    appendLittleEndian(data, 0, 1);
    for (std::size_t index = 0; index < count * 3; ++index) {
        const float position = gaussians.means[index] * axisFlips[index % 3] * (1 << fractionalBits);
        appendLittleEndian(data, static_cast<std::uint32_t>(static_cast<std::int32_t>(std::round(position))), 3);
    }
    for (const float opacity : gaussians.opacities)
        data.push_back(toByte(opacity * 255.0f));
    for (std::size_t index = 0; index < count * 3; ++index)
        data.push_back(toByte(gaussians.sh[index / 3 * shCount * 3 + index % 3] * (colorScale * 255.0f) + 0.5f * 255.0f));
    for (const float scale : gaussians.scales)
        data.push_back(toByte((std::log(std::max(scale, minScale)) + 10.0f) * 16.0f));
    for (std::size_t index = 0; index < count; ++index) {
        const std::span<const float> xyzw = std::span(gaussians.quaternions).subspan(index * 4, 4);
        const float norm = std::sqrt(xyzw[0] * xyzw[0] + xyzw[1] * xyzw[1] + xyzw[2] * xyzw[2] + xyzw[3] * xyzw[3]);
        const float sign = xyzw[3] < 0.0f ? -1.0f : 1.0f;
        for (std::size_t axis = 0; axis < 3; ++axis)
            data.push_back(toByte(xyzw[axis] * axisFlips[axis] * sign / norm * 127.5f + 127.5f));
    }
    for (std::size_t index = 0; index < count; ++index)
        for (std::size_t coefficient = 1; coefficient <= rest; ++coefficient)
            for (std::size_t channel = 0; channel < 3; ++channel)
                data.push_back(quantizeSh(gaussians.sh[(index * shCount + coefficient) * 3 + channel] * shFlips[coefficient - 1],
                                          coefficient <= firstBandCount ? firstBandBucket : higherBandBucket));
    const std::expected<std::vector<std::uint8_t>, std::string> compressed = compressGzip(data);
    if (!compressed)
        return std::unexpected(compressed.error());
    std::ofstream file(path, std::ios::binary);
    if (!file)
        return std::unexpected(std::format("{} does not open for writing", path.string()));
    file.write(reinterpret_cast<const char*>(compressed->data()), static_cast<std::streamsize>(compressed->size()));
    if (!file)
        return std::unexpected(std::format("the write of {} failed", path.string()));
    return {};
}

}
