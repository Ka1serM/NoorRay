#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"
#include "NoorRay/Shaders/Common/Shared.h"

NR_NAMESPACE_BEGIN

//! Per cell, x is its brick plus one so a cleared slot is empty; a brick holds the next cells' first voxels so trilinear filtering never leaves it.
static const uint brickNodeCells = 8u;
static const uint brickNodeShift = 3u;
static const uint brickNone = 0u;
static const uint brickEmits = 0x80000000u;

//! A source grid entry that is a tile rather than a leaf.
static const uint brickSourceTile = 0x80000000u;
//! The flags of a source in origin.w: a dense grid, and a grid of three channels per voxel.
static const uint brickSourceDense = 1u;
static const uint brickSourceVector = 2u;

static const uint brickGroupSize = 64u;
//! The rows of a dispatch over more threads than one dimension of groups takes.
static const uint brickDispatchWidth = 65535u * brickGroupSize;

//! The entries of the blackbody table from 800 K in steps of 20 K, as the volume reader of the host built it.
static const uint brickBlackbodyEntries = 561u;

//! A sparse grid is indexed like the bricks, by leaves of 8^3 voxels; values are floats in the leaf order of OpenVDB.
struct BrickSource {
    Ptr<uint> nodes;
    Ptr<uint> entries;
    Ptr<float> values;
    Ptr<float4> tiles;
    //! From the index space of the volume to that of the grid.
    float4 toSource[3];
    //! Sparse: the leaf at the corner of node 0; dense: the voxel of value 0. w holds the brickSource flags.
    int4 origin;
    //! Sparse: the nodes per axis; dense: the voxels per axis. w is 1 when the grid has the index space of the volume.
    uint4 size;
};

//! The ramp reads the dot of the grid channels with weights.xyz, or with weights.w not 0 each channel through its own ramp channel.
struct BrickField {
    float4 value;
    uint grid;
    uint first;
    uint count;
    float inverseMaximum;
    float4 weights;
};

struct BrickEmission {
    BrickField color;
    BrickField strength;
    BrickField temperature;
    BrickField temperatureGrid;
    //! x is the blackbody intensity, below 0 for none.
    float4 blackbody;
};

struct BrickBuildArguments {
    Ptr<BrickSource> sources;
    Ptr<float4> fieldValues;
    Ptr<BrickEmission> emissions;
    Ptr<float4> blackbody;
    //! Per cell: xyz the cell from the first cell of the volume, w the index of its uint2 in records.
    Ptr<int4> cells;
    Ptr<uint2> records;
    //! The atlas words in the rows of a copy to the 3D images: density as 8 or 16 bits, emission as B10G11R11.
    Ptr<uint> densityWords;
    Ptr<uint> emissionWords;
    //! The colour atlas as B10G11R11, in the rows of the emission atlas; null without a colour field.
    Ptr<uint> albedoWords;
    AtomicPtr<uint> maximum;
    BrickField density;
    BrickField densityFactor;
    BrickField albedo;
    //! The voxel of the corner of cell 0, and the emission count.
    int4 origin;
    //! xyz the bricks per atlas side, w the cell count.
    uint4 atlas;
    //! The bytes of a row of the density and the emission atlas, the bytes of a density texel, and 1 to build the emission atlas.
    uint4 pitch;
    float clipping;
    //! 0 marks the cells, 1 writes the density atlas, 2 the emission atlas, 3 the colour atlas.
    uint pass;
    uint threads;
    uint emissionCount;
    //! 1 when the colour varies, which gives every cell that is not empty a brick.
    uint hasAlbedo;
};

NR_NAMESPACE_END
