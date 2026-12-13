#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "NoorRay.Python/Blender/Diagnostics.h"
#include "NoorRay.Python/Blender/MaterialReader.h"
#include "NoorRay.Python/Blender/MeshReader.h"
#include "NoorRay.Python/Blender/Reader.h"
#include "NoorRay.Python/Blender/StrandReader.h"
#include "NoorRay.Python/Blender/TextureTable.h"
#include "NoorRay/Core/Error.h"
#include "NoorRay/Scene/Scene.h"

namespace NoorRay::Python {

//! The lighting of a rendered viewport from its shading popover, as Cycles' BlenderViewportParameters.
struct ViewportLighting {
    bool sceneWorld = true;
    bool sceneLights = true;
    //! The file of the studio light that stands in for the world, its turn about z, its strength and how much of it camera rays see.
    std::string studioLight;
    float rotation = 0.0f;
    float intensity = 1.0f;
    float backgroundAlpha = 1.0f;

    bool operator==(const ViewportLighting&) const = default;
};

//! Keeps a NoorRay scene equal to a Blender depsgraph: it reads meshes and materials again only when the depsgraph updates name them.
class SceneSync {
public:
    [[nodiscard]] std::expected<void, Core::Error> sync(Scene::Scene& scene, const Object& depsgraph, bool approximate);
    //! Reads the transforms of the objects and the camera at the time of the depsgraph as motion key key of keys; the last key gives the scene the keys.
    [[nodiscard]] std::expected<void, Core::Error> syncMotion(Scene::Scene& scene, const Object& depsgraph, std::uint32_t key, std::uint32_t keys);
    //! Removes the motion keys of every object and the camera.
    void clearMotion(Scene::Scene& scene);
    std::vector<std::string> takeWarnings() { return std::move(warnings); }
    //! The viewport sets the camera itself, so later syncs keep it and do not restart the accumulation twice.
    void keepCamera() { keepsCamera = true; }
    //! The next sync lights the scene as the viewport shading says; a final render keeps the default, the lighting of the scene.
    void setLighting(ViewportLighting value) { lighting = std::move(value); }
    //! The camera of the Blender scene, also while the viewport keeps its own.
    const Scene::Camera& getCamera() const { return blenderCamera; }
    //! The motion keys of the Blender camera from the last syncMotion, or none.
    const std::vector<Core::Transform>& getCameraMotion() const { return cameraMotion; }

private:
    //! The object, or for an instance the instancer, the persistent id within it and a one.
    using InstanceKey = std::array<std::uintptr_t, 10>;
    //! The evaluated mesh and the original materials of its slots.
    using MeshKey = std::vector<std::uintptr_t>;

    struct MaterialRecord {
        Scene::MaterialHandle handle;
        Materials::MaterialNeeds needs;
        //! A material with a volume shader, and the volume that it fills a mesh with, read when a mesh first needs it.
        bool hasVolume = false;
        std::optional<Scene::Volume> volume;
        bool volumeRead = false;
        //! The originals of the node trees the material reads, so that a change of one of them reads the material again.
        std::vector<std::uintptr_t> trees;
        //! Counts the reads of the material, so that a volume of it knows when to change.
        std::uint64_t version = 0;
        std::uint64_t generation = 0;
    };
    struct MeshRecord {
        Scene::MeshHandle handle;
        MeshRequest request;
        MeshLayout layout;
        //! The objects that used the mesh in its last generation.
        std::uint32_t users = 0;
        std::uint64_t generation = 0;
    };
    struct InstanceRecord {
        Scene::InstanceHandle handle;
        Scene::MeshHandle mesh;
        Core::Transform transform;
        Scene::InstanceFlags flags = Scene::InstanceFlags::None;
        Core::float4 color{1.0f, 1.0f, 1.0f, 1.0f};
        std::uint32_t passIndex = 0;
        float random = 0.0f;
        float terminatorOffset = 0.1f;
        std::vector<Core::float4> attributes;
        std::uintptr_t original = 0;
        std::uint32_t lightSet = 0;
        std::uint64_t lightMask = ~std::uint64_t{0};
        std::uint64_t generation = 0;
    };
    struct LightRecord {
        Scene::LightHandle handle;
        std::uintptr_t original = 0;
        std::uint64_t lightMask = ~std::uint64_t{0};
        std::uint64_t generation = 0;
    };
    //! The volume of an object from its material and its grids or its shape.
    struct ObjectVolume {
        std::optional<Scene::Volume> volume;
        std::uint64_t materialVersion = 0;
        std::uintptr_t material = 0;
        std::uintptr_t data = 0;
        std::string path;
        std::uint64_t version = 0;
        std::uint64_t generation = 0;
    };
    struct StrandRecord {
        std::vector<Scene::MeshHandle> handles;
        std::vector<Scene::MaterialHandle> materials;
        std::uint64_t generation = 0;
    };
    struct VolumeRecord {
        Scene::VolumeHandle handle;
        Core::Transform transform;
        std::uint64_t version = 0;
        std::uint32_t lightSet = 0;
        std::uint64_t generation = 0;
    };
    //! An emitter with a receiver collection, or a light that volumes do not see, as Cycles' light linking.
    struct Emitter {
        //! The original objects of the receiver collection, true where they are included.
        std::unordered_map<std::uintptr_t, bool> members;
        bool linked = false;
        bool include = false;
        bool volumes = true;
    };
    struct LightLinking;
    //! What every instance of one evaluated object shares within a sync.
    struct ObjectState {
        enum class Kind : std::uint8_t { Skip, Geometry, Light };
        Kind kind = Kind::Skip;
        std::uintptr_t original = 0;
        Scene::MeshHandle mesh;
        //! The meshes of the particle hair.
        std::vector<Scene::MeshHandle> strands;
        Scene::InstanceFlags flags = Scene::InstanceFlags::None;
        //! The Object Info node: the object colour and pass index.
        Core::float4 color{1.0f, 1.0f, 1.0f, 1.0f};
        std::uint32_t passIndex = 0;
        //! The Geometry Offset of the Shadow Terminator panel.
        float terminatorOffset = 0.1f;
        Scene::Light light;
        //! The volume that fills a mesh, or the grids of a volume object or fluid domain; its transform leads to the object.
        const ObjectVolume* volume = nullptr;
    };
    struct Pass;
    using Source = std::pair<std::uintptr_t, std::uint32_t>;

    void readUpdates(Pass& pass, const Object& depsgraph);
    //! Starts the decodes of the file images of the depsgraph together, so that a material that needs the texels of one waits only for that one.
    void startImages(Pass& pass, const Object& depsgraph);
    //! Reads every material of the depsgraph, also one that geometry nodes instance on some frames only, so that the kernels do not change.
    void keepMaterials(Pass& pass, const Object& depsgraph);
    void removeUnusedTextures(Scene::Scene& scene);
    void readEmitters(Pass& pass, const Object& depsgraph);
    //! The light set of a receiver: one set per distinct group of linked emitters that reach it; set 0 holds the receivers outside every collection.
    std::uint32_t lightSet(Pass& pass, std::uintptr_t original, bool volume);
    std::uint64_t lightMask(const Pass& pass, std::uintptr_t original) const;
    void applyLightLinking(Pass& pass);
    void syncInstance(Pass& pass, const Object& instance);
    //! The key of an object instance; parent is the original of the instancer, or 0 with the original of the object.
    static std::optional<InstanceKey> readKey(Reader& reader, const Object& instance, bool instanced, std::uintptr_t parent, std::uintptr_t original);
    void applyMotion(Scene::Scene& scene, std::uint32_t keys);
    //! Reads the vertices of a deforming mesh object at the time of the depsgraph as motion key key of keys.
    void readDeformation(Reader& reader, const Scene::Scene& scene, const Object& depsgraph, const Object& object, std::uint32_t key, std::uint32_t keys);
    ObjectState resolveObject(Pass& pass, const Object& object, std::uintptr_t parent);
    MaterialRecord* material(Pass& pass, const Object& material);
    //! The mesh of the surfaces, curves or points of the object, or none.
    Scene::MeshHandle resolveMesh(Pass& pass, const Object& object, const std::string& type, std::uintptr_t original, std::uintptr_t parent);
    //! The meshes of the particle hair of an object, which are read again when the object or a material changes.
    const std::vector<Scene::MeshHandle>& resolveStrands(Pass& pass, const Object& object, std::uintptr_t original, std::uintptr_t parent);
    const ObjectVolume* resolveVolume(Pass& pass, const Object& object, std::uintptr_t original, std::uintptr_t parent);
    //! Gives a volume the bounds of the mesh that it fills, and the filled share of their cells when the mesh is not a box.
    void shapeVolume(Pass& pass, const Object& data, Scene::Volume& volume);
    bool isStale(const Pass& pass, std::uintptr_t original, std::uintptr_t parent, std::uintptr_t data) const;
    void placeInstance(Pass& pass, const InstanceKey& key, Scene::MeshHandle mesh, const ObjectState& state, const Core::Transform& transform,
                       std::uint32_t lightSet, float random, const std::vector<Core::float4>& attributes);
    //! The values of the instance attributes that the materials read; parent is the instancer of an instance.
    std::vector<Core::float4> readAttributes(Pass& pass, const Object& object, const Object& parent, const InstanceKey& key);
    Scene::Light readLight(Pass& pass, const Object& object);
    void placeLight(Pass& pass, const InstanceKey& key, std::uintptr_t original, Scene::Light light, const Core::Transform& transform);
    void placeVolume(Pass& pass, const InstanceKey& key, const Scene::Volume& source, std::uint64_t version, const Core::Transform& transform,
                     std::uint32_t lightSet);
    void syncCamera(Pass& pass);
    void readPanorama(Reader& reader, const Object& camera, Scene::Camera& result);
    void syncWorld(Pass& pass);
    void syncWorldVolume(Pass& pass, const Object& world, const Materials::NodeTree& tree);
    //! Cycles' world of a viewport without the scene world: the studio light lights the scene, and camera rays see it over the world colour.
    std::shared_ptr<Materials::NodeTree> studioWorld(Pass& pass, const Object& world) const;
    //! The sky table of the world; a new setting replaces the last table, so an animated sun keeps one table.
    Scene::TextureHandle worldSkyTable(Pass& pass, const Object& node);
    void removeUnseen(Scene::Scene& scene);
    void reset(Scene::Scene& scene);

    std::uint64_t generation = 0;
    //! Materials read in one mode do not hold in the other.
    bool approximate = false;
    //! The depsgraph and the session_uid of its scene, which Blender never gives again in a session, of the last sync.
    Source source;
    std::map<std::uintptr_t, MaterialRecord> materials;
    //! True when the last sync did not walk the materials of the depsgraph, so that the materials no instance showed stay.
    bool keptMaterials = false;
    bool walkedMaterials = false;
    MaterialRecord defaultMaterial;
    std::map<MeshKey, MeshRecord> meshes;
    //! The mesh of each object and dupli parent in the last pass, so that a modifier result, which is new data at each update, keeps its mesh.
    std::map<std::array<std::uintptr_t, 2>, MeshKey> meshOwners;
    std::map<InstanceKey, InstanceRecord> instances;
    std::map<InstanceKey, LightRecord> lights;
    std::map<InstanceKey, VolumeRecord> volumes;
    std::map<std::array<std::uintptr_t, 2>, ObjectVolume> objectVolumes;
    std::map<std::array<std::uintptr_t, 2>, StrandRecord> strands;
    std::optional<std::pair<std::uint64_t, Scene::Volume>> worldVolume;
    std::uint64_t versions = 0;
    Materials::AttributeTables attributeTables;
    Scene::CameraHandle camera;
    Scene::Camera blenderCamera;
    //! The motion keys read so far, with the number of keys each has.
    std::map<InstanceKey, std::pair<std::vector<Core::Transform>, std::uint32_t>> motionKeys;
    std::pair<std::vector<Core::Transform>, std::uint32_t> cameraKeys;
    //! The deformed vertices read so far for each mesh, with the number of keys each has.
    std::map<const MeshRecord*, std::pair<Scene::MeshMotion, std::uint32_t>> deformKeys;
    std::vector<Core::Transform> cameraMotion;
    bool keepsCamera = false;
    ViewportLighting lighting;
    TextureTable textures;
    std::optional<std::pair<SkySettings, Scene::TextureHandle>> worldSky;
    std::vector<std::string> warnings;
};

}
