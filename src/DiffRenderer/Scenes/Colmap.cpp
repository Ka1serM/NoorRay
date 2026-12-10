#include <algorithm>
#include <format>
#include <fstream>
#include <sstream>
#include <string_view>
#include <unordered_map>

#include "DiffRenderer/Scenes/Loading.h"

namespace DiffRenderer::Scenes {

namespace {

class BinaryReader {
public:
    explicit BinaryReader(const std::filesystem::path& path) : stream(path, std::ios::binary) {}

    bool isGood() const { return static_cast<bool>(stream); }

    template <class T>
    T read() {
        T value{};
        stream.read(reinterpret_cast<char*>(&value), sizeof(T));
        return value;
    }

    std::string readText() {
        std::string text;
        std::getline(stream, text, '\0');
        return text;
    }

    void skip(const std::streamoff size) { stream.seekg(size, std::ios::cur); }

private:
    std::ifstream stream;
};

struct ColmapCamera {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    NoorRHI::float4 intrinsics{};
};

struct ColmapImage {
    std::string name;
    Matrix3 rotation{};
    Vector3 translation{};
    std::uint32_t cameraId = 0;
};

constexpr std::array<std::string_view, 4> modelNames{"SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL"};
constexpr std::array<std::size_t, 4> parameterCounts{3, 4, 4, 5};

//! COLMAP model ids: 0 SIMPLE_PINHOLE, 1 PINHOLE, 2 SIMPLE_RADIAL, 3 RADIAL; the radial terms are dropped as in 3DGS.
ColmapCamera makeColmapCamera(const std::int32_t model, const std::uint32_t width, const std::uint32_t height, const std::array<double, 5>& parameters) {
    const bool separateFocals = model == 1;
    const double focalY = separateFocals ? parameters[1] : parameters[0];
    const double centerX = separateFocals ? parameters[2] : parameters[1];
    const double centerY = separateFocals ? parameters[3] : parameters[2];
    return ColmapCamera{
        width, height, {static_cast<float>(parameters[0]), static_cast<float>(focalY), static_cast<float>(centerX), static_cast<float>(centerY)}};
}

std::expected<ColmapCamera, std::string> readCameraModel(BinaryReader& reader, const std::int32_t model, const std::uint32_t width,
                                                         const std::uint32_t height) {
    if (model < 0 || model >= static_cast<std::int32_t>(parameterCounts.size()))
        return std::unexpected(std::format("the COLMAP camera model {} is not a pinhole model", model));
    std::array<double, 5> parameters{};
    for (std::size_t index = 0; index < parameterCounts[static_cast<std::size_t>(model)]; ++index)
        parameters[index] = reader.read<double>();
    return makeColmapCamera(model, width, height, parameters);
}

std::expected<std::unordered_map<std::uint32_t, ColmapCamera>, std::string> readCameras(const std::filesystem::path& path) {
    BinaryReader reader(path);
    if (!reader.isGood())
        return std::unexpected(std::format("{} does not open", path.string()));
    std::unordered_map<std::uint32_t, ColmapCamera> cameras;
    const auto count = reader.read<std::uint64_t>();
    for (std::uint64_t index = 0; index < count; ++index) {
        const auto id = reader.read<std::uint32_t>();
        const auto model = reader.read<std::int32_t>();
        const auto width = static_cast<std::uint32_t>(reader.read<std::uint64_t>());
        const auto height = static_cast<std::uint32_t>(reader.read<std::uint64_t>());
        std::expected<ColmapCamera, std::string> camera = readCameraModel(reader, model, width, height);
        if (!camera)
            return std::unexpected(std::move(camera.error()));
        cameras.emplace(id, *camera);
    }
    if (!reader.isGood())
        return std::unexpected(std::format("{} is truncated", path.string()));
    return cameras;
}

Matrix3 toRotation(const double w, const double x, const double y, const double z) {
    return {{{1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y},
             {2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x},
             {2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y}}};
}

std::expected<std::vector<ColmapImage>, std::string> readImages(const std::filesystem::path& path) {
    BinaryReader reader(path);
    if (!reader.isGood())
        return std::unexpected(std::format("{} does not open", path.string()));
    std::vector<ColmapImage> images(reader.read<std::uint64_t>());
    constexpr std::streamoff observationSize = 2 * sizeof(double) + sizeof(std::int64_t);
    for (ColmapImage& image : images) {
        reader.skip(sizeof(std::uint32_t));
        std::array<double, 7> pose{};
        for (double& value : pose)
            value = reader.read<double>();
        image.rotation = toRotation(pose[0], pose[1], pose[2], pose[3]);
        image.translation = {pose[4], pose[5], pose[6]};
        image.cameraId = reader.read<std::uint32_t>();
        image.name = reader.readText();
        reader.skip(static_cast<std::streamoff>(reader.read<std::uint64_t>()) * observationSize);
    }
    if (!reader.isGood())
        return std::unexpected(std::format("{} is truncated", path.string()));
    std::ranges::sort(images, {}, &ColmapImage::name);
    return images;
}

std::expected<PointCloud, std::string> readPoints(const std::filesystem::path& path) {
    BinaryReader reader(path);
    if (!reader.isGood())
        return std::unexpected(std::format("{} does not open", path.string()));
    const auto count = reader.read<std::uint64_t>();
    PointCloud points;
    points.positions.reserve(count);
    points.colors.reserve(count);
    constexpr float colorScale = 1.0f / 255.0f;
    for (std::uint64_t index = 0; index < count; ++index) {
        reader.skip(sizeof(std::uint64_t));
        const auto x = reader.read<double>();
        const auto y = reader.read<double>();
        const auto z = reader.read<double>();
        const auto color = reader.read<std::array<std::uint8_t, 3>>();
        reader.skip(sizeof(double));
        reader.skip(static_cast<std::streamoff>(reader.read<std::uint64_t>()) * 2 * sizeof(std::int32_t));
        points.positions.push_back({static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)});
        points.colors.push_back({color[0] * colorScale, color[1] * colorScale, color[2] * colorScale});
    }
    if (!reader.isGood())
        return std::unexpected(std::format("{} is truncated", path.string()));
    return points;
}

}

class TextReader {
public:
    explicit TextReader(const std::filesystem::path& path) : stream(path) {}

    bool isGood() const { return static_cast<bool>(stream); }

    bool readRecord(std::istringstream& record) {
        std::string line;
        while (std::getline(stream, line)) {
            if (line.empty() || line.front() == '#')
                continue;
            record = std::istringstream(line);
            return true;
        }
        return false;
    }

    //! The second line of an image in images.txt holds its observations, and COLMAP writes it empty for an image without any.
    void skipLine() {
        std::string line;
        std::getline(stream, line);
    }

private:
    std::ifstream stream;
};

std::expected<std::unordered_map<std::uint32_t, ColmapCamera>, std::string> readTextCameras(const std::filesystem::path& path) {
    TextReader reader(path);
    if (!reader.isGood())
        return std::unexpected(std::format("{} does not open", path.string()));
    std::unordered_map<std::uint32_t, ColmapCamera> cameras;
    std::istringstream record;
    while (reader.readRecord(record)) {
        std::uint32_t id = 0;
        std::string name;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        record >> id >> name >> width >> height;
        const auto found = std::ranges::find(modelNames, name);
        if (found == modelNames.end())
            return std::unexpected(std::format("{}: the camera model {} is not a pinhole model", path.string(), name));
        const auto model = static_cast<std::int32_t>(found - modelNames.begin());
        std::array<double, 5> parameters{};
        for (std::size_t index = 0; index < parameterCounts[static_cast<std::size_t>(model)]; ++index)
            record >> parameters[index];
        if (!record)
            return std::unexpected(std::format("{}: the camera {} is incomplete", path.string(), id));
        cameras.emplace(id, makeColmapCamera(model, width, height, parameters));
    }
    return cameras;
}

std::expected<std::vector<ColmapImage>, std::string> readTextImages(const std::filesystem::path& path) {
    TextReader reader(path);
    if (!reader.isGood())
        return std::unexpected(std::format("{} does not open", path.string()));
    std::vector<ColmapImage> images;
    std::istringstream record;
    while (reader.readRecord(record)) {
        std::uint32_t id = 0;
        std::array<double, 7> pose{};
        ColmapImage& image = images.emplace_back();
        record >> id;
        for (double& value : pose)
            record >> value;
        record >> image.cameraId >> image.name;
        if (!record)
            return std::unexpected(std::format("{}: the image {} is incomplete", path.string(), id));
        image.rotation = toRotation(pose[0], pose[1], pose[2], pose[3]);
        image.translation = {pose[4], pose[5], pose[6]};
        reader.skipLine();
    }
    std::ranges::sort(images, {}, &ColmapImage::name);
    return images;
}

std::expected<PointCloud, std::string> readTextPoints(const std::filesystem::path& path) {
    TextReader reader(path);
    if (!reader.isGood())
        return std::unexpected(std::format("{} does not open", path.string()));
    PointCloud points;
    constexpr float colorScale = 1.0f / 255.0f;
    std::istringstream record;
    while (reader.readRecord(record)) {
        std::uint64_t id = 0;
        NoorRHI::float3 position{};
        std::array<std::uint32_t, 3> color{};
        record >> id >> position.x >> position.y >> position.z >> color[0] >> color[1] >> color[2];
        if (!record)
            return std::unexpected(std::format("{}: the point {} is incomplete", path.string(), id));
        points.positions.push_back(position);
        points.colors.push_back({static_cast<float>(color[0]) * colorScale, static_cast<float>(color[1]) * colorScale, static_cast<float>(color[2]) * colorScale});
    }
    return points;
}

struct ColmapModel {
    std::unordered_map<std::uint32_t, ColmapCamera> cameras;
    std::vector<ColmapImage> images;
    PointCloud points;
};

template <class T>
std::expected<void, std::string> take(std::expected<T, std::string>&& read, T& destination) {
    if (!read)
        return std::unexpected(std::move(read.error()));
    destination = std::move(*read);
    return {};
}

//! A model folder holds the binary files or, as COLMAP writes with --output_type TXT, the text files.
std::expected<ColmapModel, std::string> readModel(const std::filesystem::path& folder) {
    ColmapModel model;
    const bool binary = std::filesystem::exists(folder / "cameras.bin");
    if (std::expected<void, std::string> read = take(binary ? readCameras(folder / "cameras.bin") : readTextCameras(folder / "cameras.txt"), model.cameras);
        !read)
        return std::unexpected(std::move(read.error()));
    if (std::expected<void, std::string> read = take(binary ? readImages(folder / "images.bin") : readTextImages(folder / "images.txt"), model.images); !read)
        return std::unexpected(std::move(read.error()));
    if (std::expected<void, std::string> read = take(binary ? readPoints(folder / "points3D.bin") : readTextPoints(folder / "points3D.txt"), model.points);
        !read)
        return std::unexpected(std::move(read.error()));
    return model;
}

std::expected<PointCloud, std::string> readColmapPoints(const std::filesystem::path& model) {
    if (std::filesystem::exists(model / "points3D.bin"))
        return readPoints(model / "points3D.bin");
    return readTextPoints(model / "points3D.txt");
}

std::expected<Dataset, std::string> loadColmap(const std::filesystem::path& folder, const std::filesystem::path& imageFolder,
                                               const std::filesystem::path& normalFolder, const LoadOptions& options) {
    if (options.downscale == 0 || options.trainStride == 0 || options.testStride == 0)
        return std::unexpected("the downscale and the strides must be at least 1");
    std::expected<ColmapModel, std::string> model = readModel(folder);
    if (!model)
        return std::unexpected(std::move(model.error()));
    DatasetSource source;
    for (std::size_t index = 0; index < model->images.size(); ++index) {
        const ColmapImage& image = model->images[index];
        const auto camera = model->cameras.find(image.cameraId);
        if (camera == model->cameras.end())
            return std::unexpected(std::format("{}: the image {} has the unknown camera {}", folder.string(), image.name, image.cameraId));
        const ColmapCamera& intrinsics = camera->second;
        const bool test = options.testInterval != 0 && index % options.testInterval == 0;
        std::vector<ViewSource>& split = test ? source.test : source.train;
        split.push_back({image.name, makeCamera(image.rotation, image.translation, intrinsics.intrinsics, intrinsics.width, intrinsics.height),
                         imageFolder / image.name, normalFolder.empty() ? std::filesystem::path() : normalFolder / image.name});
    }
    Dataset dataset;
    dataset.points = std::move(model->points);
    setBounds(dataset, source.train);
    if (std::expected<void, std::string> loaded = loadViews(dataset, source, options); !loaded)
        return std::unexpected(std::move(loaded.error()));
    return dataset;
}

std::expected<Dataset, std::string> loadMip360(const std::filesystem::path& folder, const std::uint32_t imageScale, const LoadOptions& options) {
    return loadColmap(folder / "sparse/0", folder / std::format("images_{}", imageScale), {}, options);
}

}
