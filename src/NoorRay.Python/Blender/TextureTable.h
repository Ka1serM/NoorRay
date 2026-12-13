#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "NoorRay.Python/Blender/Diagnostics.h"
#include "NoorRay.Python/Blender/Reader.h"
#include "NoorRay.Python/Blender/SkyTexture.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Core/MappedFile.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Python {

//! Straight keeps the colours of the file and Premultiplied scales them by alpha, as Cycles does for a node whose Alpha output has no link.
enum class AlphaUse : std::uint8_t { Straight, Premultiplied };

//! The texture of an image, and for a tiled (UDIM) image the columns and rows of its atlas.
struct ImageTexture {
    Scene::TextureHandle texture;
    std::uint32_t columns = 1;
    std::uint32_t rows = 1;
    //! True when a lookup divides the filtered texels, which hold the stored colours scaled by alpha, by alpha before it decodes sRGB.
    bool associated = false;
};

//! The scene texture of each Blender image and colour space, decoded once from its file, its packed data or its pixels.
class TextureTable {
public:
    //! The side limit is halved as Cycles' texture limit, 0 for none; scale is Cycles' texture resolution and a new limit forgets the images.
    bool setLimit(std::uint32_t texels, float scale);
    //! The image user picks the frame of a sequence. An image without data is magenta, as in Cycles, and a warning.
    ImageTexture get(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, const Object& image, const Object& user, bool isColor,
                     AlphaUse alpha = AlphaUse::Straight, bool needsTexels = false);
    //! Starts the decode of a file image on another thread, as get with its colour space would; an image without a file is left to get.
    void start(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, const Object& image);
    //! Waits for the images that get decodes on other threads and gives their texels to the scene; before the scene goes to the GPU.
    void finish(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene);
    //! The texels of a texture that get gave, after its decode on another thread ends.
    const Scene::Texture* texels(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, Scene::TextureHandle texture);
    void forgetImage(std::uint32_t image);
    //! Removes the textures that nothing uses from the scene.
    void removeUnused(Scene::Scene& scene, const std::set<std::pair<std::uint32_t, std::uint32_t>>& used);
    //! The table of an IES profile, one per profile text.
    [[nodiscard]] std::expected<Scene::TextureHandle, Core::Error> ies(Scene::Scene& scene, const std::string& name, std::string_view profile);
    //! The table of a Sky Texture, one per setting.
    Scene::TextureHandle sky(Scene::Scene& scene, const std::string& name, const SkySettings& settings);
    //! The texture of an image file outside Blender's data, such as a studio light, as Blender decodes it; needsTexels keeps its texels for the CPU, as in get.
    Scene::TextureHandle file(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, const std::string& path, bool needsTexels);
    void clear() {
        textures.clear();
        pending.clear();
        iesTables.clear();
        skyTables.clear();
        files.clear();
    }

private:
    //! The session_uid of the image, the path of its frame, its colour space and the use of its alpha.
    using Key = std::tuple<std::uint32_t, std::string, std::string, AlphaUse>;

    //! The texels of a file that another thread decoded, and true when a texel is not opaque.
    struct Decoded {
        std::optional<Scene::Texture> texture;
        bool translucent = false;
    };
    using DecodeResult = std::shared_future<std::shared_ptr<const Decoded>>;
    //! An image by its path, its size, the time of its file or the hash of its packed bytes, and the options of its decode.
    struct DecodeKey {
        std::string path;
        std::uintmax_t bytes = 0;
        std::int64_t time = 0;
        std::uint8_t change = 0;
        std::uint32_t texels = 0;
        bool shared = false;
        //! The colour space of texels that the CPU converted; empty for a decode, which does not depend on it.
        std::string space;
        auto operator<=>(const DecodeKey&) const = default;
    };
    //! An image whose file another thread decodes; the packed data keeps its bytes alive, and the decode of a file owns its mapping.
    struct Pending {
        Key key;
        ImageTexture result;
        Object image;
        Object packed;
        std::string space;
        DecodeResult decoded;
    };

    //! The decode that a session began for the key, else the one that start begins, so that the next render decodes only the changed files.
    static DecodeResult cachedDecode(const DecodeKey& key, const std::function<DecodeResult()>& start);
    //! The decode that a session began for the key, if any.
    static std::optional<DecodeResult> findDecode(const DecodeKey& key);

    void settle(Reader& reader, Diagnostics& diagnostics, Scene::Scene& scene, Pending& entry);

    std::map<Key, ImageTexture> textures;
    std::vector<Pending> pending;
    std::uint32_t limit = 0;
    float resolution = 1.0f;
    std::map<std::size_t, Scene::TextureHandle> iesTables;
    std::map<SkySettings, Scene::TextureHandle> skyTables;
    //! The textures of image files by their path and whether the CPU reads their texels.
    std::map<std::pair<std::string, bool>, Scene::TextureHandle> files;
};

}
