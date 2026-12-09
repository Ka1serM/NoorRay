#include "NoorRay.Python/Blender/GridSet.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <system_error>
#include <unordered_map>

#include "NoorRay/Core/Hash.h"

namespace NoorRay::Python {

namespace {

//! The grids of files that a volume still holds, by the file, its time and the grid name, so a volume that reads again keeps them.
std::unordered_map<std::uint64_t, std::weak_ptr<const Scene::SparseGrid>>& fileGrids() {
    static std::unordered_map<std::uint64_t, std::weak_ptr<const Scene::SparseGrid>> grids;
    return grids;
}

//! A fluid grid gets a hash of its own per read rather than a hash of its values, which would read all of them again.
std::uint64_t nextFluidHash() {
    static std::atomic<std::uint64_t> next{0};
    return Core::combineHash(Core::hashString("fluid grid"), ++next);
}

}

GridSet::GridSet(Reader& reader, Diagnostics& diagnostics, const Object& volume, std::string path)
    : reader(reader), diagnostics(diagnostics), path(std::move(path)) {
    const Object render = reader.get(volume, "render");
    clipping = std::max(reader.number(render, "clipping"), 0.0f);
    fullPrecision = reader.text(render, "precision") != "VARIABLE";
    std::error_code error;
    const auto time = std::filesystem::last_write_time(this->path, error);
    fileHash = Core::hashString(this->path, Core::hashValue(error ? 0 : time.time_since_epoch().count()));
}

GridSet::GridSet(Reader& reader, Diagnostics& diagnostics, const Object& fluid) : reader(reader), diagnostics(diagnostics), fluid(fluid) {
    //! Cycles renders a fluid domain from its float grids.
    fullPrecision = true;
}

std::shared_ptr<const Scene::SparseGrid> GridSet::find(const std::string& name) {
    if (name.empty())
        return nullptr;
    const auto [found, inserted] = grids.try_emplace(name);
    if (inserted)
        found->second = fluid ? readFluid(name) : readFile(name);
    return found->second;
}

std::shared_ptr<const Scene::SparseGrid> GridSet::readFile(const std::string& name) {
    if (path.empty()) {
        diagnostics.unsupported("a volume without grids does not render");
        return nullptr;
    }
    const std::uint64_t hash = Core::hashString(name, fileHash);
    std::weak_ptr<const Scene::SparseGrid>& cached = fileGrids()[hash];
    if (std::shared_ptr<const Scene::SparseGrid> grid = cached.lock())
        return grid;
    if (!file) {
        file.emplace();
        if (auto opened = file->open(path); !opened) {
            diagnostics.unsupported(opened.error().message);
            return nullptr;
        }
    }
    std::expected<std::optional<Scene::SparseGrid>, Core::Error> read = file->readGrid(name, hash);
    if (!read) {
        diagnostics.unsupported(read.error().message);
        return nullptr;
    }
    if (!*read)
        return nullptr;
    auto grid = std::make_shared<const Scene::SparseGrid>(std::move(**read));
    std::erase_if(fileGrids(), [](const auto& item) { return item.second.expired(); });
    fileGrids()[hash] = grid;
    return grid;
}

std::shared_ptr<const Scene::SparseGrid> GridSet::readFluid(const std::string& name) {
    const Object read = reader.helper("fluid_grid", std::array{fluid, reader.string(name)});
    if (reader.failed() || !read)
        return nullptr;
    const std::vector<Object> parts = reader.items(read);
    if (parts.size() != 3)
        return nullptr;
    //! The voxels per axis, then the channels.
    const Values size = reader.values(parts[0]);
    Scene::SparseGrid grid;
    grid.name = name;
    grid.denseSize = {static_cast<std::uint32_t>(size.values[0]), static_cast<std::uint32_t>(size.values[1]), static_cast<std::uint32_t>(size.values[2])};
    //! The matrix places the corner of voxel 0 at the low corner of the domain, and index space has the centre of voxel 0 at 0.
    Core::Transform centre;
    for (int axis = 0; axis < 3; ++axis)
        centre.rows[axis][3] = 0.5f;
    grid.indexToObject = reader.matrix(parts[1]) * centre;
    grid.channels = size.count == 4 ? static_cast<std::uint32_t>(size.values[3]) : 0u;
    const std::span<const std::byte> bytes = reader.bytes(parts[2]);
    if (reader.failed() || (grid.channels != 1 && grid.channels != 3) || bytes.empty()
        || bytes.size() != std::size_t{grid.denseSize.x} * grid.denseSize.y * grid.denseSize.z * grid.channels * sizeof(float))
        return nullptr;
    grid.values = std::vector<std::byte>(bytes.begin(), bytes.end());
    const std::span<const float> values(reinterpret_cast<const float*>(grid.values.data()), bytes.size() / sizeof(float));
    grid.maximum = std::max(std::ranges::max(values), 0.0f);
    if (!std::isfinite(grid.maximum))
        grid.maximum = 0.0f;
    grid.hash = nextFluidHash();
    return std::make_shared<const Scene::SparseGrid>(std::move(grid));
}

}
