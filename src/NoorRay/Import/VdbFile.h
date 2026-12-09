#pragma once

#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "NoorRay/Core/Error.h"
#include "NoorRay/Scene/SparseGrid.h"

namespace NoorRay::Import {

//! The grids of an OpenVDB file, which TinyVDB decodes one at a time when a volume asks for them.
class VdbFile {
public:
    VdbFile();
    VdbFile(VdbFile&&) noexcept;
    VdbFile& operator=(VdbFile&&) noexcept;
    ~VdbFile();

    [[nodiscard]] std::expected<void, Core::Error> open(const std::filesystem::path& path);
    std::vector<std::string> getGridNames() const;
    //! One channel for a number, boolean or mask grid, three for a vector grid; hash names the grid in the device caches.
    [[nodiscard]] std::expected<std::optional<Scene::SparseGrid>, Core::Error> readGrid(const std::string& name, std::uint64_t hash);

private:
    struct File;
    std::unique_ptr<File> file;
};

}
