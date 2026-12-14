#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"
#include "NoorRay/Shaders/Common/CameraRecords.h"
#include "NoorRay/Shaders/Common/Shared.h"
#include "NoorRay/Shaders/Materials/MaterialRecords.h"
#include "NoorRay/Shaders/Spectral/SpectralRecords.h"

NR_NAMESPACE_BEGIN

static const uint instanceMaskCamera = 1u;
static const uint instanceMaskShadow = 2u;
static const uint instanceMaskDiffuse = 4u;
static const uint instanceMaskGlossy = 8u;
static const uint instanceMaskTransmission = 16u;
static const uint instanceMaskVolumeScatter = 32u;

//! The ray flags of each query of the mesh TLAS: RAY_FLAG_CULL_BACK_FACING_TRIANGLES, which culls only the instances without the no-cull flag.
static const uint meshRayFlags = 0x10u;

static const uint instanceFlagDoubleSided = 1u;
static const uint instanceFlagEmissive = 2u;
static const uint instanceFlagHoldout = 4u;

static const uint lightTypePoint = 0u;
static const uint lightTypeSpot = 1u;
static const uint lightTypeRect = 2u;
static const uint lightTypeDisk = 3u;
static const uint lightTypeSphere = 4u;
static const uint lightTypeDirectional = 5u;
static const uint lightTypeTriangle = 6u;
//! LightRecord.linking.w of a triangle light whose emission varies over the triangle or the direction: next event estimation evaluates its shader.
static const uint lightEmissionEvaluated = 1u;

//! The bits of LightRecord.linking.z: a texture over the leaving direction, the falloff power, the light options, and from bit 8 the max bounces.
static const uint lightFlagLeavingTexture = 1u;
static const uint lightFalloffShift = 1u;
static const uint lightFalloffMask = 3u << lightFalloffShift;
static const uint lightFlagNoShadow = 1u << 3;
//! A triangle emitter whose front or back face light sampling skips, as Cycles' Emission Sampling.
static const uint lightFlagNoFront = 1u << 4;
static const uint lightFlagNoBack = 1u << 5;
//! A point or spot light with a radius is a sphere, as Cycles without Soft Falloff; else a disk that faces the receiver.
static const uint lightFlagSphere = 1u << 6;
//! Only camera rays hit the light, so next event estimation takes it at full weight, as Cycles without Multiple Importance.
static const uint lightFlagNoMis = 1u << 7;
//! The max bounces of a light, as Cycles: the vertices after this bounce get no light from it; 255 is no limit.
static const uint lightBouncesShift = 8u;
static const uint lightBouncesUnlimited = 255u;
//! The rays that do not see a light or the environment, as Cycles' Ray Visibility, in LightRecord.linking.z and in the scene flags.
static const uint lightHiddenDiffuse = 1u;
static const uint lightHiddenGlossy = 2u;
static const uint lightHiddenTransmission = 4u;
static const uint lightHiddenVolumeScatter = 8u;
static const uint lightHiddenShift = 16u;
static const uint lightHiddenMask = 15u;
static const uint lightFlagCamera = 1u << 20;
//! A light whose shader reads only the Ray Length: its emission at distance d is the table of LightRecord.meta.yz at log2(d / near) over the range.
static const uint lightFlagDistanceTable = 1u << 21;
static const uint lightDistanceTableSize = 1024u;
static const float lightDistanceTableNear = 1e-3f;
static const float lightDistanceTableOctaves = 27.0f;

//! The bits of environmentParams.z: picks lights by power alone, camera rays see some lights, and from bit 2 the rays that do not see the environment.
static const uint sceneFlagByPower = 1u;
static const uint sceneFlagCameraLights = 2u;
static const uint sceneHiddenShift = 2u;

static const uint volumeKindHomogeneous = 0u;
static const uint volumeKindGrid = 1u;
//! A volume whose density graph the medium kernels run at each point; its sparse grid only gives the majorant.
static const uint volumeKindGraph = 2u;
//! A density graph baked to a sparse grid: cells of volumeBrickSize voxels, each a constant or a brick of 8-bit samples between the cell minimum and maximum.
static const uint volumeKindSparse = 3u;
//! Grids of a VDB or a fluid built to bricks of a 3D atlas, in the index space of the first grid; see Shaders/Scene/VolumeBricks.h.
static const uint volumeKindBricks = 4u;
static const uint volumeBrickSize = 8u;
//! A brick holds the samples at the voxel corners, so trilinear lookups stay inside one brick.
static const uint volumeBrickSamples = volumeBrickSize + 1u;
static const uint volumeBrickWords = (volumeBrickSamples * volumeBrickSamples * volumeBrickSamples + 3u) / 4u;
//! Tracking steps from block to block: per cell the steps cost more than the tighter majorant saves in a dense cloud.
static const uint volumeMajorantBlock = 8u;

static const uint invalidIndex = 0xffffffffu;

//! The streams of a mesh with one value per triangle corner, at the index of the corner in indices; the other streams have one per vertex.
static const uint meshCornerNormals = 1u;
static const uint meshCornerTangents = 2u;
static const uint meshCornerUvs = 4u;
static const uint meshCornerColors = 8u;

//! The UV sets that a hit interpolates for its shading: set 0 is the render UV map, and the others hold named attributes, two values each.
static const uint meshUvSets = 8u;
//! The UV sets after meshUvSets, which a graph reads on demand.
static const uint meshMoreUvSets = 24u;

//! Vertex streams in their packed encoding; positions holds three floats per vertex.
struct MeshRecord {
    //! boundsMin and boundsMax give the generated texture space.
    float4 boundsMin;
    float4 boundsMax;
    Ptr<float> positions;
    Ptr<uint> indices;
    Ptr<uint> normals;
    Ptr<uint> tangents;
    Ptr<float2> uvs[meshUvSets];
    Ptr<uint> colors;
    //! The scene material index of each triangle.
    Ptr<uint> triangleMaterials;
    //! The positions and smooth vertex normals before the displacement, three floats each, or null.
    Ptr<float> restPositions;
    Ptr<float> restNormals;
    //! The meshMoreUvSets streams after the shaded UV sets, or null when the mesh has none of them.
    Ptr<Ptr<float2>> moreUvs;
    uint vertexCount;
    uint triangleCount;
    //! The motion keys of a deforming mesh, evenly over the shutter, or 0: motionPositions has three floats per vertex and key, key after key.
    uint motionKeys;
    uint cornerStreams;
    Ptr<float> motionPositions;
    //! The normals of each key, key after key, or null for a mesh without normals.
    Ptr<uint> motionNormals;
    //! The positions of the frame before in the update after a position upload, otherwise null.
    Ptr<float> previousPositions;
};

//! Each transform is three rows of a 3x4 matrix.
struct InstanceData {
    float4 objectToWorld[3];
    float4 worldToObject[3];
    float4 previousObjectToWorld[3];
    //! Mesh, flags, override material or invalidIndex, first light; an emissive instance owns one triangle light per triangle.
    uint4 meta;
    //! The object colour as four halves in xy, the pass index and the random number of the object in 16 bits each, and the first of its attributes.
    uint4 info;
    //! First key in SceneData::motionKeys and key count (0 keeps objectToWorld); z the shadow terminator offset as a float.
    uint4 motion;
};

//! A light with motion keys: its record is at the reference transform, whose inverse brings the record back to the light space.
struct LightMotion {
    float4 referenceToLight[3];
    //! The first motion key in SceneData::motionKeys and the key count.
    uint4 keys;
};

//! Radiance is rgb in W/(sr m^2) for area lights, W/sr for points and W/m^2 for directional lights.
struct LightRecord {
    //! xyz, and w the radius; a triangle keeps the radiance of its back face in position.w, tangent.w and bitangent.w.
    float4 position;
    //! The light's -Z axis, and w the cosine of the outer cone or of the directional half angle.
    float4 direction;
    //! tangent and bitangent are the half extents of a rect or the disk axes; tangent.w is the spot smoothstep width.
    float4 tangent;
    float4 bitangent;
    float4 radiance;
    //! Type, instance, primitive, unused.
    uint4 meta;
    //! xy the light set mask, as Cycles' light linking; z the light flags; w the falloff smooth, or for a triangle lightEmissionEvaluated.
    uint4 linking;
};

//! A node of the sphere tree in depth-first order: a ray that misses the sphere goes on at skip, else at the next node; a leaf has its light.
struct LightSphereNode {
    float4 sphere;
    uint skip;
    uint light;
    uint2 padding;
};

//! The light set of an instance in the high bits of its flags, and of a volume in the high bits of its kind; up to 64 sets.
static const uint lightSetShift = 24u;
static const uint lightSetCount = 64u;

//! A node of the light tree of a light set: the SG light of its cluster, as Tokuyoshi et al. 2024, "Hierarchical Light Sampling with Accurate SG Lighting".
struct LightTreeNode {
    //! The flux-weighted mean position of the lights, and w the spatial variance of their positions.
    float4 mean;
    //! The vMF axis of the emission, and w its sharpness; a distant light has its direction to the light and the sharpness of its disk.
    float4 axis;
    //! x: flux / (2 pi * vMF integral), or a distant light's irradiance; y: bounding radius; z: plane offset; w: root share that choices by power give.
    float4 power;
    //! x: second child (the first follows the node) or leaf light; y: node flags; z: end of the subtree; w: float bits of the first child's power chance.
    uint4 meta;
};

static const uint lightNodeLeaf = 1u;
//! The largest SG sharpness of a light, as Tokuyoshi's SGLIGHT_SHARPNESS_MAX, which keeps the SG lighting finite.
static const float lightSharpnessMax = 2199023255552.0f;
//! All lights of the node emit to the front of one plane: dot(axis, p) = power.z; a receiver behind it gets nothing.
static const uint lightNodePlanar = 2u;
//! The meta.x of the distant node of the environment.
static const uint lightNodeEnvironment = 0xfffffffeu;
//! A light set descends from depth 0 to at most 64, one bit of the trail of a light per depth.
static const uint lightTreeMaxDepth = 64u;

//! The first choice of a light set is among the nodes of a cut of its tree at this depth, which bound the receiver closer than the root.
static const uint lightTreeCutDepth = 3u;
static const uint lightTreeCutSize = 8u;

//! The nodes of one light set: the tree from root, then the distant lights, whose importance does not fall off with distance.
struct LightTreeSet {
    uint root;
    uint nodeCount;
    uint firstDistant;
    uint distantCount;
    //! The nodes of the cut at lightTreeCutDepth from left to right, cutCount of them.
    uint cut[lightTreeCutSize];
    uint cutCount;
    uint3 padding;
};

//! The Gaussian TLAS holds one proxy instance per Gaussian with the cloud index as custom index.
struct GaussianCloudRecord {
    Ptr<float4> positionOpacity;
    Ptr<float4> rotations;
    Ptr<float4> scales;
    //! Half RGB triples, shStride halves per Gaussian.
    Ptr<uint> sh;
    float4 objectToWorld[3];
    float4 worldToObject[3];
    uint count;
    uint shDegree;
    uint shStride;
    uint firstInstance;
};

//! Coefficients are per metre in linear RGB.
struct VolumeRecord {
    float4 worldToObject[3];
    //! boundsMin.w is the density scale and boundsMax.w the phase anisotropy; the w of absorption, scattering and emission are the emission rate.
    float4 boundsMin;
    float4 boundsMax;
    float4 absorption;
    float4 scattering;
    float4 emission;
    uint4 resolution;
    //! Half pairs, x fastest.
    Ptr<uint> density;
    //! The bits of the largest grid density, which the device writes when it bakes the grid.
    AtomicPtr<uint> maximum;
    uint kind;
    //! The Draine alpha of the phase function; 0 is Henyey-Greenstein.
    float draineAlpha;
    //! The parameter values and textures of the density graph of a graph volume.
    Ptr<float4> graphParameters;
    Ptr<MaterialTextureRecord> graphTextures;
    //! Sparse: per cell x the half minimum and maximum, y the brick or invalidIndex for a constant cell; resolution counts the cells.
    Ptr<uint2> cells;
    Ptr<uint> bricks;
    //! Emission per metre as RGB9E5 at the voxels of resolution, and half pairs of the filled share of the mask cells; null for none.
    Ptr<uint> emissionGrid;
    Ptr<uint> mask;
    //! x is 1 with an emission grid.
    uint2 flags;
    //! w holds the bits of the smallest majorant, which gives an emissive volume enough collisions; for bricks, that of an emitting cell.
    uint4 maskResolution;
    //! Without 3D images the atlas words are in bricks and emissionGrid; xyz is the voxel of the corner of node 0, w the bytes of a density texel.
    int4 brickOrigin;
    //! xyz the nodes per axis, w the words of a row of the density atlas words.
    uint4 brickNodes;
    //! The density and emission 3D images, the sampler, and the brick flags.
    uint4 brickTextures;
    //! xyz the bricks per atlas side, w the words of an emission atlas row; brickEmission is an emitting cell's emission without an atlas.
    uint4 brickAtlas;
    float4 brickEmission;
    //! The 3D images of the colour atlas, the mask, the grid density and the grid emission; 0 for none, or where the buffers hold them.
    uint4 volumeTextures;
    //! The colour atlas words, in the rows of the emission atlas, without 3D images.
    Ptr<uint> albedoWords;
    //! The largest extinction per unit density over all wavelengths and colours.
    float extinctionBound;
    //! The volumeFlag bits.
    uint volumeFlags;
};

//! brickTextures.w: the atlases are 3D images, and the volume has an emission atlas.
static const uint brickFlagImages = 1u;
static const uint brickFlagEmissionAtlas = 2u;
//! volumeFlags: a brick volume with a colour atlas, which scales scattering by the colour and absorption by one minus it.
static const uint volumeFlagAlbedo = 1u;

//! What camera rays that miss the scene see, in sceneCenter.w.
static const float environmentTransparent = 0.0f;
static const float environmentVisible = 1.0f;
static const float environmentBlack = 2.0f;

//! The root that every kernel reads.
struct SceneData {
    Ptr<MeshRecord> meshes;
    Ptr<InstanceData> instances;
    Ptr<MaterialRecord> materials;
    Ptr<LightRecord> lights;
    //! The light trees of all light sets, a LightTreeSet per set, and per set and light x the leaf node of the light or invalidIndex.
    Ptr<LightTreeNode> lightNodes;
    Ptr<LightTreeSet> lightSets;
    Ptr<uint2> lightTrails;
    Ptr<GaussianCloudRecord> gaussianClouds;
    Ptr<VolumeRecord> volumes;
    //! The luminance pyramid of the environment map: its cells, then each coarser level, ending in the total.
    Ptr<float> environmentPyramid;
    Ptr<SpectralEntry> spectral;
    Ptr<ConductorSample> conductors;
    Ptr<uint> energyTables;
    AccelerationStructureHandle tlas;
    AccelerationStructureHandle gaussianTlas;
    //! The parameters of the graph materials, one float4 per slot.
    Ptr<float4> graphParameters;
    //! The triangle lights whose graph emission the material kernels bake each frame, grouped by graph program, and the first and count of each program.
    Ptr<uint> emitterLights;
    Ptr<uint2> emitterRanges;
    //! Mesh instances, lights, Gaussian clouds, volumes.
    uint4 counts;
    //! Texture, sampler, alias table width and height.
    uint4 environment;
    //! The texture and the sampler of the environment that camera rays see, for a world that shades them in another way; 0 for none.
    uint2 environmentCamera;
    //! The attributes of the instances, instanceAttributeCount for each.
    Ptr<float4> instanceAttributes;
    //! The sphere tree of the lights that rays can hit, and x its node count.
    Ptr<LightSphereNode> lightSpheres;
    uint2 lightSphereCount;
    //! rgb and strength.
    float4 environmentColor;
    //! Rotation about +Y, the average environment luminance for the light tree (0 when not sampled), the scene flags as bits, scene radius.
    float4 environmentParams;
    //! xyz is the centre of the scene bounds; w is environmentTransparent, environmentVisible or environmentBlack.
    float4 sceneCenter;
    //! The motion keys of the camera, the instances and the lights, four float4 per key as NoorRHI::MotionKey, or null without motion.
    Ptr<float4> motionKeys;
    //! The shutter times at evenly spaced quantiles of the shutter curve, or null for an even shutter.
    Ptr<float> shutter;
    //! Per light, or null when no light moves.
    Ptr<LightMotion> lightMotion;
    uint2 motionPadding;
    //! The shutter quantile count, the camera key count, 1 when anything moves, and 0.
    uint4 motion;
};

#if defined(__SLANG__)
//! The scene of a kernel: each field loads where it is read, so the kernel does not keep the whole record in registers.
struct SceneRecord {
    Ptr<SceneData> data;

    __init(Ptr<SceneData> record) { data = record; }
    property meshes : Ptr<MeshRecord> {
        get {
            return data[0].meshes;
        }
    }
    property instances : Ptr<InstanceData> {
        get {
            return data[0].instances;
        }
    }
    property materials : Ptr<MaterialRecord> {
        get {
            return data[0].materials;
        }
    }
    property lights : Ptr<LightRecord> {
        get {
            return data[0].lights;
        }
    }
    property lightNodes : Ptr<LightTreeNode> {
        get {
            return data[0].lightNodes;
        }
    }
    property lightSets : Ptr<LightTreeSet> {
        get {
            return data[0].lightSets;
        }
    }
    property lightTrails : Ptr<uint2> {
        get {
            return data[0].lightTrails;
        }
    }
    property gaussianClouds : Ptr<GaussianCloudRecord> {
        get {
            return data[0].gaussianClouds;
        }
    }
    property volumes : Ptr<VolumeRecord> {
        get {
            return data[0].volumes;
        }
    }
    property environmentPyramid : Ptr<float> {
        get {
            return data[0].environmentPyramid;
        }
    }
    property spectral : Ptr<SpectralEntry> {
        get {
            return data[0].spectral;
        }
    }
    property conductors : Ptr<ConductorSample> {
        get {
            return data[0].conductors;
        }
    }
    property energyTables : Ptr<uint> {
        get {
            return data[0].energyTables;
        }
    }
    property tlas : AccelerationStructureHandle {
        get {
            return data[0].tlas;
        }
    }
    property gaussianTlas : AccelerationStructureHandle {
        get {
            return data[0].gaussianTlas;
        }
    }
    property graphParameters : Ptr<float4> {
        get {
            return data[0].graphParameters;
        }
    }
    property emitterLights : Ptr<uint> {
        get {
            return data[0].emitterLights;
        }
    }
    property emitterRanges : Ptr<uint2> {
        get {
            return data[0].emitterRanges;
        }
    }
    property counts : uint4 {
        get {
            return data[0].counts;
        }
    }
    property environment : uint4 {
        get {
            return data[0].environment;
        }
    }
    property environmentCamera : uint2 {
        get {
            return data[0].environmentCamera;
        }
    }
    property instanceAttributes : Ptr<float4> {
        get {
            return data[0].instanceAttributes;
        }
    }
    property lightSpheres : Ptr<LightSphereNode> {
        get {
            return data[0].lightSpheres;
        }
    }
    property lightSphereCount : uint2 {
        get {
            return data[0].lightSphereCount;
        }
    }
    property environmentColor : float4 {
        get {
            return data[0].environmentColor;
        }
    }
    property environmentParams : float4 {
        get {
            return data[0].environmentParams;
        }
    }
    property sceneCenter : float4 {
        get {
            return data[0].sceneCenter;
        }
    }
    property motionKeys : Ptr<float4> {
        get {
            return data[0].motionKeys;
        }
    }
    property shutter : Ptr<float> {
        get {
            return data[0].shutter;
        }
    }
    property lightMotion : Ptr<LightMotion> {
        get {
            return data[0].lightMotion;
        }
    }
    property motion : uint4 {
        get {
            return data[0].motion;
        }
    }
};
#endif

NR_NAMESPACE_END

#if !defined(__SLANG__)
static_assert(sizeof(NoorRay::Shaders::MeshRecord) == 208);
static_assert(sizeof(NoorRay::Shaders::InstanceData) == 192);
static_assert(sizeof(NoorRay::Shaders::LightMotion) == 64);
static_assert(sizeof(NoorRay::Shaders::LightRecord) == 112);
static_assert(sizeof(NoorRay::Shaders::LightSphereNode) == 32);
static_assert(sizeof(NoorRay::Shaders::GaussianCloudRecord) == 144);
static_assert(sizeof(NoorRay::Shaders::VolumeRecord) == 352);
static_assert(sizeof(NoorRay::Shaders::SceneData) == 304);
static_assert(sizeof(NoorRay::Shaders::LightTreeNode) == 64);
static_assert(sizeof(NoorRay::Shaders::LightTreeSet) == 64);
static_assert(offsetof(NoorRay::Shaders::SceneData, counts) == 144);
#endif
