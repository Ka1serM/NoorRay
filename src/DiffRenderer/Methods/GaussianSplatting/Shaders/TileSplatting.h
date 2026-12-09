#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"

namespace TileSplatting {

using namespace NoorRHI;

struct Parameters {
    Ptr<float> means;
    Ptr<float> featuresDc;
    Ptr<float> featuresRest;
    Ptr<float> opacities;
    Ptr<float> scales;
    Ptr<float> rotations;
};

struct View {
    float4 worldToCamera[3];
    float4 intrinsics;
    float4 background;
    uint width;
    uint height;
    uint tilesX;
    uint tilesY;
};

//! The camera and the colour of one render after the refinement of the view: beginFrame writes it from the view, its pose delta and its exposure.
struct Frame {
    float4 worldToCamera[3];
    //! The background over the gain, so that the gain of applyExposure restores it.
    float4 background;
    float4 gain;
};

//! The trained state of the view that a refined step renders.
struct Refinement {
    //! Rotation vector and translation, which change the world-to-camera transform.
    Ptr<float> poseDelta;
    Ptr<float> poseGradient;
    //! The logarithm of the gain of each channel.
    Ptr<float> exposure;
    Ptr<float> exposureGradient;
    //! dL/d of the rotation rows and the translation, then dL/d of the log gains.
    AtomicPtr<float> sums;
    Ptr<uint> normalTarget;
    Ptr<uint> target;
    //! The weight of the normal loss over the alpha of the target; zero without a normal prior.
    float normalScale;
    //! Zero renders the view as it is, as for a test view.
    uint trained;
};

struct Arguments {
    View view;
    Parameters parameters;
    //! dL/d of every parameter; preprocessBackward writes it and GpuAdam updates each group from it.
    Parameters gradients;
    //! The pixel mean in the pixel-centre-at-integer convention of the CUDA rasterizer, the depth and the radius.
    Ptr<float4> projected;
    Ptr<float4> conics;
    Ptr<float> colors;
    Ptr<uint> tilesTouched;
    Ptr<uint> offsets;
    //! One word per instance, its tile; instances are written in depth order, so a stable sort on the tile keeps them front to back.
    Ptr<uint> keys;
    Ptr<uint> values;
    //! The depth bits of each Gaussian, all ones when it covers no tile, and the Gaussians sorted by them.
    Ptr<uint> depthKeys;
    Ptr<uint> depthOrder;
    //! The transmittance and colour of every pixel of a tile before each bucket of its Gaussians as four halves, then the normal in the refined variant.
    Ptr<uint2> checkpoints;
    Ptr<uint> instanceCount;
    Ptr<uint> instanceTotal;
    Ptr<uint> ranges;
    Ptr<float> image;
    Ptr<float> finalTransmittance;
    Ptr<uint> lastContributors;
    Ptr<float> imageGradient;
    //! dL/dmean2D in pixels, dL/dconic, dL/dopacity and dL/dcolor of each Gaussian, then dL/dnormal in the refined variant.
    AtomicPtr<float> splatGradients;
    Ptr<float> gradientSums;
    Ptr<float> gradientCounts;
    Ptr<float> normals;
    Ptr<float> normalImage;
    Ptr<float> normalGradient;
    Ptr<Frame> frame;
    Refinement refinement;
    uint count;
    uint threads;
    uint instanceCapacity;
    uint shDegree;
    uint accumulate;
};

struct DensifyArguments {
    Parameters parameters;
    Parameters gradients;
    Ptr<float> gradientSums;
    Ptr<float> gradientCounts;
    Ptr<uint> outputs;
    Ptr<uint> offsets;
    Ptr<uint> newCount;
    Ptr<uint> parameterSources;
    Ptr<uint> momentSources;
    Ptr<uint> children;
    Ptr<float> destination;
    //! The packed Adam moments of the opacities.
    Ptr<uint> moments;
    uint count;
    uint threads;
    float gradientThreshold;
    float splitScale;
    float pruneOpacity;
    //! The largest scale that survives the prune, or infinity before the size prune starts.
    float pruneScale;
    float resetOpacity;
    uint seed;
    uint shDegree;
    //! The learning rate of the means times the noise rate of 3DGS MCMC.
    float noiseScale;
    float opacityWeight;
    float scaleWeight;
    float effectiveRankWeight;
    float shRestWeight;
};

}

#if !defined(__SLANG__)
#include <cstddef>
static_assert(sizeof(TileSplatting::View) == 96);
static_assert(offsetof(TileSplatting::View, background) == 64);
static_assert(offsetof(TileSplatting::View, width) == 80);
static_assert(sizeof(TileSplatting::Frame) == 80);
static_assert(offsetof(TileSplatting::Frame, background) == 48);
static_assert(offsetof(TileSplatting::Frame, gain) == 64);
#endif
