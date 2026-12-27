import noorrhi;

#include "GaussianSplat.slang"

// Gaussian proxy geometry is non-opaque. Any-hit normally performs stochastic
// opacity/ellipsoid acceptance and rejects candidates before closest-hit,
// avoiding a raygen-side brute-force scan over the splat array.
[shader("anyhit")]
void main(inout RayPayload payload)
{
    const Frame frame = *root.arguments;
    // Proxy overdraw: every proxy triangle a camera ray crosses, accepted or not.
    if (frame.primaryRaysOnly != 0u && payload.depth == 0u && payload.shadowValid == 0u
        && (frame.extensionAovMask >> GaussianOverdrawAov & 1u) != 0u)
    {
        RWTexture2D<float4> overdraw = ResourceDescriptorHeap[
            frame.extensionAovImages[GaussianOverdrawAov]];
        overdraw[DispatchRaysIndex().xy] += float4(1.0, 1.0, 1.0, 0.0);
    }
    if (InstanceID() == payload.scatterInstance)
    {
        IgnoreHit();
        return;
    }
    const GaussianSplat splat = loadGaussianSplat(frame, InstanceID());
    GaussianHashSampler sampler;
    sampler.seed = payload.seed;
    // The proxy is instanced by the splat's R*S transform. Density is defined
    // in that normalized object space; using world rays made acceptance depend
    // on the scene's distance from the world origin.
    const GaussianHit accepted = sampleGaussian(sampler, splat.records, splat.id,
        ObjectRayOrigin(), ObjectRayDirection(), RayTMin(), RayTCurrent(),
        gaussianCutoffDistanceSq(splat.records), InstanceID() + 17u);
    if (!accepted.valid)
    {
        IgnoreHit();
        return;
    }
    payload.hit = 2u;
    payload.scatterInstance = InstanceID();
    payload.t = accepted.t;
}
