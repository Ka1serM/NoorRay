#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace SparseVoxelLayout {

using namespace NoorRHI;

//! A pinhole camera at the render size; the rows are world to camera in the OpenCV convention.
struct Camera {
    float4 worldToCamera[3];
    float4 intrinsics;
    //! The camera position in xyz and the near distance in w.
    float4 origin;
    uint width;
    uint height;
    uint tilesX;
    uint tilesY;
};

//! The leaf voxels of the octree, one entry per voxel.
struct Voxels {
    //! The 48-bit octree path, low word first; level 1 is in the three highest bits, and the levels below the voxel level are zero.
    Ptr<uint2> paths;
    Ptr<uint> levels;
    //! The grid point of each corner, eight per voxel; corner 4x + 2y + z.
    Ptr<uint> corners;
    //! The raw density of each grid point, before the exp-linear activation.
    Ptr<float> densities;
    Ptr<float> sh0;
    //! Fifteen coefficients per voxel, three channels each.
    Ptr<float> shRest;
    //! The centre of the octree root in xyz and its edge length in w.
    float4 scene;
    uint count;
    uint threads;
    uint shDegree;
    uint padding;
};

struct RasterArguments {
    Camera camera;
    Voxels voxels;
    float4 background;
    //! The centre in xyz and the edge length in w of each voxel.
    Ptr<float4> centers;
    //! The eight raw corner densities of each visible voxel.
    Ptr<float> geometry;
    Ptr<float> colors;
    //! The pixel box of each voxel as (x << 16 | y) for the minimum and the maximum.
    Ptr<uint2> boxes;
    Ptr<uint> quadrants;
    Ptr<uint> duplicates;
    Ptr<uint> offsets;
    //! The instance count that fits the capacity, then the count that the voxels need.
    Ptr<uint> instanceCounts;
    //! The tile in bits 48 to 63 and the octree path in the order of the ray quadrant in bits 0 to 47.
    Ptr<uint2> keys;
    //! The ray quadrant in bits 29 to 31 and the voxel in bits 0 to 28.
    Ptr<uint> values;
    Ptr<uint2> ranges;
    AtomicPtr<uint> tileLast;
    Ptr<float> image;
    Ptr<float> transmittance;
    //! The sum of the weight times the contracted mean depth of each voxel, for the distortion loss.
    Ptr<float> distortion;
    Ptr<uint> contributors;
    AtomicPtr<uint> maxWeights;
    Ptr<float> imageGradient;
    Ptr<float> transmittanceGradient;
    //! The target at the render size, for the colour concentration loss.
    Ptr<float> target;
    AtomicPtr<float> geometryGradient;
    AtomicPtr<float> colorGradient;
    AtomicPtr<float> priorities;
    AtomicPtr<float> densityGradient;
    Ptr<float> sh0Gradient;
    Ptr<float> shRestGradient;
    uint instanceCapacity;
    uint trackWeights;
    uint computeColors;
    //! The weights of the distortion and the colour concentration loss, divided by the pixel count of the render.
    float distortionWeight;
    float concentrationWeight;
    float variationWeight;
    //! The stride of the kernels that loop over the instances.
    uint instanceThreads;
    uint padding;
    //! The distortion and the colour concentration loss of the render, which the forward pass adds.
    AtomicPtr<float> losses;
};

struct StatisticsArguments {
    Voxels voxels;
    //! The camera position in xyz.
    float4 origin;
    //! The view axis of the camera in xyz and the pixel size at unit depth in w.
    float4 axis;
    Ptr<float4> centers;
    Ptr<uint> cameraWeights;
    Ptr<uint> maxWeights;
    Ptr<float> intervals;
};

struct SampleRateArguments {
    Voxels voxels;
    Ptr<Camera> cameras;
    Ptr<float> rates;
    uint cameraCount;
    float near;
};

struct ImageArguments {
    Ptr<float> raw;
    Ptr<float> transmittance;
    Ptr<uint> target;
    Ptr<float> output;
    Ptr<float> targetResampled;
    //! The colour sums, the sums of the gradient times the transmittance, the squared errors, the SSIM values, the transmittance losses, then the losses of the
    //! rasterizer.
    AtomicPtr<float> sums;
    Ptr<float> outputGradient;
    AtomicPtr<float> rawGradient;
    Ptr<float> transmittanceGradient;
    //! The horizontal window sums, one plane per moment and channel.
    Ptr<float> rows;
    //! dLoss/dMean, dLoss/dSquares and dLoss/dProducts, one plane per term and channel.
    Ptr<float> partials;
    uint rawWidth;
    uint rawHeight;
    uint width;
    uint height;
    //! One for an unbounded scene, whose background is the mean colour of the render.
    uint meanBackground;
    float ssimWeight;
    float concentrationWeight;
    float insideWeight;
};

struct FillArguments {
    Ptr<uint> values;
    uint count;
    uint threads;
    uint value;
    uint padding;
};

struct TopologyArguments {
    Voxels voxels;
    Ptr<uint2> keys;
    Ptr<uint> values;
    Ptr<uint> flags;
    Ptr<uint> ranks;
    Ptr<uint> gridCount;
    Ptr<float> cornerValues;
    //! The voxel before the change of each voxel after it.
    Ptr<uint> sources;
    //! The child of the source voxel, or eight for a voxel that the change keeps.
    Ptr<uint> children;
    Ptr<uint> sourceCorners;
    Ptr<float> sourceDensities;
    uint count;
    uint threads;
};

}

#if !defined(__SLANG__)
#include <cstddef>
static_assert(sizeof(SparseVoxelLayout::Camera) == 96);
static_assert(offsetof(SparseVoxelLayout::Camera, origin) == 64);
static_assert(offsetof(SparseVoxelLayout::Camera, width) == 80);
static_assert(sizeof(SparseVoxelLayout::Voxels) == 80);
static_assert(offsetof(SparseVoxelLayout::Voxels, scene) == 48);
static_assert(offsetof(SparseVoxelLayout::Voxels, count) == 64);
static_assert(offsetof(SparseVoxelLayout::RasterArguments, voxels) == 96);
static_assert(offsetof(SparseVoxelLayout::RasterArguments, background) == 176);
static_assert(offsetof(SparseVoxelLayout::RasterArguments, centers) == 192);
static_assert(offsetof(SparseVoxelLayout::RasterArguments, instanceCapacity) == 400);
static_assert(sizeof(SparseVoxelLayout::RasterArguments) == 440);
static_assert(offsetof(SparseVoxelLayout::StatisticsArguments, origin) == 80);
static_assert(sizeof(SparseVoxelLayout::StatisticsArguments) == 144);
static_assert(sizeof(SparseVoxelLayout::SampleRateArguments) == 104);
static_assert(offsetof(SparseVoxelLayout::ImageArguments, rawWidth) == 88);
static_assert(sizeof(SparseVoxelLayout::ImageArguments) == 120);
static_assert(sizeof(SparseVoxelLayout::FillArguments) == 24);
static_assert(offsetof(SparseVoxelLayout::TopologyArguments, keys) == 80);
static_assert(sizeof(SparseVoxelLayout::TopologyArguments) == 168);
#endif
