#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace SurfaceRendering {

using namespace NoorRHI;

//! The albedo in rgb, the roughness and the metallic value of the principled BSDF of Burley 2012, for each node.
static const uint materialChannels = 5;

//! Values on the nodes origin + voxel * (x, y, z), x fastest; trilinear between the nodes.
struct Grid {
    //! The first node in xyz and the voxel size in w.
    float4 origin;
    //! The node counts in xyz and their product in w.
    uint4 size;
};

struct Arguments {
    //! The rows of the camera-to-world rotation transposed: the world directions of the camera x, y and z axes.
    float4 cameraRight;
    float4 cameraDown;
    float4 cameraForward;
    float4 cameraPosition;
    //! fx, fy, cx and cy in pixels.
    float4 intrinsics;
    //! The constant background in rgb; w is 1 when the rays that miss the surface see the environment map.
    float4 background;
    Grid grid;
    //! The grid that resample reads.
    Grid source;
    //! 1 in a component reverses that axis during the sweep.
    uint4 sweepFlip;
    //! The first x and y of the diagonal and the counts of x and y that the dispatch covers.
    uint4 sweepRange;
    Ptr<float> sdf;
    Ptr<float> material;
    //! A latitude-longitude map of linear RGB radiance, environmentWidth x environmentHeight, z up.
    Ptr<float> environment;
    AtomicPtr<float> sdfGradient;
    AtomicPtr<float> materialGradient;
    AtomicPtr<float> environmentGradient;
    Ptr<float> sourceSdf;
    Ptr<float> sourceMaterial;
    //! The running sums of the sampling weights along each row of the environment map.
    Ptr<float> environmentRows;
    //! The running sums of the row totals.
    Ptr<float> environmentMarginal;
    //! The unsigned distances of the fast sweeping.
    Ptr<float> distances;
    //! One bit for each node that the fast sweeping keeps fixed.
    Ptr<uint> frozen;
    //! sRGB for each pixel, rows from the top.
    Ptr<float> image;
    Ptr<float> imageGradient;
    //! The target of clear, clampUnit and clampPositive.
    Ptr<float> values;
    uint width;
    uint height;
    uint seed;
    uint environmentWidth;
    uint environmentHeight;
    uint count;
    uint threads;
    //! Each pixel takes samplesPerSide^2 stratified jittered rays.
    uint samplesPerSide;
    //! 1 adds the relaxed boundary term of Wang et al. 2024.
    uint boundaryTerm;
    //! The diagonal x + y + z of the swept nodes, in the flipped order of the sweep.
    uint sweepLevel;
    //! The SDF threshold epsilon of Wang et al. 2024, equation 10.
    float sdfThreshold;
    //! The sphere tracing stops below this value.
    float hitThreshold;
    //! The offset of the start of the rays from the bounds and of the shadow rays from the surface.
    float rayOffset;
    //! The factor on the image gradient: one over the views of a batch.
    float gradientScale;
    //! Twice the weight of the Laplacian regularizer, over the squared side of the unit cube of the paper.
    float laplacianScale;
    float padding0;
    float padding1;
    float padding2;
};

}
