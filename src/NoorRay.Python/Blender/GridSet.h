#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>

#include "NoorRay.Python/Blender/Diagnostics.h"
#include "NoorRay.Python/Blender/Reader.h"
#include "NoorRay/Import/VdbFile.h"
#include "NoorRay/Scene/SparseGrid.h"

namespace NoorRay::Python {

//! Read on first use, from an OpenVDB file through TinyVDB or a fluid domain; the device builds the bricks, so the host only reads the grids.
class GridSet {
public:
    //! A volume data-block with the path of its OpenVDB file at this frame.
    GridSet(Reader& reader, Diagnostics& diagnostics, const Object& volume, std::string path);
    //! The object of a fluid domain.
    GridSet(Reader& reader, Diagnostics& diagnostics, const Object& fluid);

    //! Null when the object has no such scalar grid.
    std::shared_ptr<const Scene::SparseGrid> find(const std::string& name);

    //! The density below which a cell without emission is empty, and whether the bricks keep 16 bits.
    float getClipping() const { return clipping; }
    bool isFullPrecision() const { return fullPrecision; }

private:
    std::shared_ptr<const Scene::SparseGrid> readFile(const std::string& name);
    std::shared_ptr<const Scene::SparseGrid> readFluid(const std::string& name);

    Reader& reader;
    Diagnostics& diagnostics;
    Object fluid;
    std::string path;
    std::optional<Import::VdbFile> file;
    std::uint64_t fileHash = 0;
    std::map<std::string, std::shared_ptr<const Scene::SparseGrid>> grids;
    float clipping = 0.0f;
    bool fullPrecision = false;
};

}
