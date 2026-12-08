#pragma once

#include "NoorRHI/Shaders/ShaderTypes.h"
#include "NoorRay/Shaders/Common/Shared.h"
#if !defined(__SLANG__)
#include "NoorRay/Shaders/Materials/MaterialRecords.h"
#endif

NR_NAMESPACE_BEGIN

//! The confidence cap of a path reservoir as PathReservoir::confidenceCap of Reservoir Splatting.
static const float restirConfidenceCap = 20.0f;

//! Reconnection flags: the low byte is the path length, the index of the light vertex; x1 is the primary hit.
static const uint restirPathLengthMask = 0xffu;
static const uint restirLightIsNee = 1u << 8;
static const uint restirLightIsDistant = 1u << 9;
//! The x1 -> x2 segment passes through the surface at x1.
static const uint restirTransmission = 1u << 10;
//! x2 is a point of an analytic light or of a triangle light that NEE sampled, not a mesh hit; secondHit holds its position.
static const uint restirSecondIsLight = 1u << 11;
//! A delta light: a point or a sun without size, whose "area" pdf is its selection.
static const uint restirLightIsDelta = 1u << 12;
//! A shift of the sample must fail: a delta scatter at x1 or x2, a subsurface walk or a Gaussian before the reconnection.
static const uint restirNoReconnection = 1u << 13;
//! The light of the light vertex is evaluated by the material kernels; the shift keeps its stored emission.
static const uint restirLightIsEvaluated = 1u << 14;

//! The bin of a shift kernel holds the step of the spatial pass from bit 26 and the first job of the dispatch below it.
static const uint restirRoundShift = 26u;
static const uint restirJobMask = (1u << restirRoundShift) - 1u;
//! The distance of a primary vertex below which it is not one: -1 is a miss, -2 a vertex that a shift cannot use.
static const float restirPrimaryMiss = -1.5f;

//! The reconnection of a sample, as ReconnectionData of Reservoir Splatting; the light fields are for paths of length 2 and 3.
struct RestirReconnection {
    //! Barycentrics, primitive and instance of x1.
    uint4 firstHit;
    //! Barycentrics, primitive and instance of x2; or with restirSecondIsLight the position or the direction of the light point and the light.
    uint4 secondHit;
    //! The sub-pixel of the sample, an unused 1, secondaryPathJacobian; with delta tracking the last holds the transmittance up to x2.
    float4 pixel;
    //! The irradiance and the light pdf: area measure for a light at x2, solid angle for a light at x3.
    float4 irradiance;
    //! firstWi and secondWo as octahedral directions, the flags with the path length, the light index of the light vertex.
    uint4 meta;
    //! The distance from x2 to a light at x3, its emitter cosine, the selection pdf of NEE at x2, and the transmittance from x2 to x3 in the integrand.
    float4 light;
    //! w: the share of the lens vertex copy among the temporal passes (lensCopyShare); xyz are unused.
    float4 lens;
};

//! The NEE of the vertex of a pixel whose shadow ray is in flight; Shadow adds it as a candidate once the ray arrives.
struct RestirPendingLight {
    //! The rgb integrand of the candidate and the depth of its vertex.
    float4 integrand;
    //! The irradiance and the light pdf, as RestirReconnection.
    float4 irradiance;
    //! The light point or direction and the light.
    uint4 vertex;
    //! As RestirReconnection.light: distance, emitter cosine, selection.
    float4 light;
};

//! The per pixel state of Reservoir Splatting.
struct RestirRecord {
    //! The rgb integrand of the chosen candidate and the sum of the candidate weights (CandidateReservoir).
    Ptr<float4> candidates;
    //! The sum of the clamped integrands of all candidates of the pixel: the estimate of the path tracer.
    Ptr<float4> totals;
    //! The reconnection data of the path in flight, which a chosen candidate copies.
    Ptr<RestirReconnection> paths;
    //! The throughput up to and with the scatter at x2 that the path state left out, so that Russian roulette sees the rest only.
    Ptr<float4> early;
    Ptr<RestirReconnection> chosen;
    Ptr<RestirPendingLight> pending;
    //! The path reservoir of this frame: rgb integrand and total weight, then sub-pixel, confidence.
    Ptr<float4> reservoirs;
    Ptr<float4> reservoirPixels;
    //! The shifts of the spatial pass, one per pixel, of its sample to its neighbor: integrand and Jacobian.
    Ptr<float4> shifts;
    //! The reconnection of the neighbor sample after its shift to the central pixel.
    Ptr<RestirReconnection> shifted;
    //! The reservoirs after the spatial pass, as reservoirs, reservoirPixels and chosen; the temporal pass of the next frame reads them.
    Ptr<float4> spatialReservoirs;
    Ptr<float4> spatialPixels;
    Ptr<RestirReconnection> spatialPaths;
    //! The primary vertex of the pixel: octahedral normal, distance or restirPrimaryMiss, mean throughput, octahedral direction to the lens.
    Ptr<float4> primaries;
    //! The closure of the primary vertex.
    Ptr<PackedClosure> primaryClosures;
    //! The neighbor of the pixel in the step of the spatial pass, which the shifts pick and the resampling reads.
    Ptr<uint> partners;
    //! 1 when the path kernels stream their light into the candidates.
    uint enabled;
    uint seed;
    //! 1 when the spatial pass resamples the neighbors and splats the result; else the resolve splats the candidates.
    uint spatial;
    //! The gather radius of the spatial pass in pixels; the pixels pair up in blocks of the next power of two above it.
    float radius;
    //! 0 without temporal reuse; 1 when the temporal pass runs without history, 2 when the spatial buffers hold the reservoirs of the frame before.
    uint temporal;
    //! The neighbors of the spatial pass, one round of shifts each.
    uint neighbors;
};

NR_NAMESPACE_END

#if !defined(__SLANG__)
static_assert(sizeof(NoorRay::Shaders::RestirReconnection) == 112);
static_assert(sizeof(NoorRay::Shaders::RestirPendingLight) == 64);
static_assert(sizeof(NoorRay::Shaders::RestirRecord) == 152);
#endif
