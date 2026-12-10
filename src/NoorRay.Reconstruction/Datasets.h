#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace NoorRay::Reconstruction {

enum class DatasetKind : std::uint8_t {
    //! A COLMAP model in sparse/0 and the images in images or images_N, as Mip-NeRF 360.
    Posed,
    //! transforms_train.json and transforms_test.json with RGBA renders, as NeRF synthetic; sparse/0 may add the points at the known poses.
    Synthetic,
    //! Only photographs: COLMAP finds the poses first.
    Photos,
};

struct DatasetEntry {
    std::string group;
    std::string name;
    DatasetKind kind = DatasetKind::Photos;
    std::filesystem::path folder;
};

std::optional<DatasetKind> detectDataset(const std::filesystem::path& folder);
//! The root when it is a dataset, else the datasets in its subfolders and one level below them, sorted by group and name.
std::vector<DatasetEntry> scanDatasets(const std::filesystem::path& root);
const char* getDatasetKindName(DatasetKind kind);
//! The root that the user chose last, or empty.
std::filesystem::path loadDatasetsRoot();
void saveDatasetsRoot(const std::filesystem::path& root);

}
