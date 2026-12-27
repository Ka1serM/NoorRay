#include "GaussianSplat.slang"
#include "AnalyticLights.slang"
#include "Environment.slang"

float3 sampleGaussianIsotropic(inout Rng rng)
{
    const float z = 2.0 * rng.nextFloat() - 1.0;
    const float phi = 6.28318530717958647692 * rng.nextFloat();
    const float radius = sqrt(max(1.0 - z * z, 0.0));
    return float3(radius * cos(phi), z, radius * sin(phi));
}

// Gaussian closest-hit consumes the candidate accepted by GaussianAnyHit and
// performs only the compact SH/AOV evaluation for the winning splat.
[shader("closesthit")]
void main(inout RayPayload payload)
{
    const Frame frame = *root.arguments;
    const GaussianSplat splat = loadGaussianSplat(frame, InstanceID());
    ByteBuffer records = splat.records;
    const uint gaussianId = splat.id;
    payload.hit = 2u;
    payload.scatterInstance = InstanceID();
    payload.cryptomatte = InstanceID();
    // Recompute for the committed instance: traversal may visit accepted
    // candidates out of distance order, so payload state from any-hit is not
    // guaranteed to belong to the final closest proxy triangle.
    float exactT;
    gaussianDistanceSq(ObjectRayOrigin(), ObjectRayDirection(), RayTMin(), exactT);
    payload.t = exactT;
    payload.position = WorldRayOrigin() + WorldRayDirection() * payload.t;
    ByteBuffer spectralTables = byteBuffer(frame.spectralTables);
    const SampledWavelengths wavelengths = sampleWavelengthsVisible(
        payload.wavelengthSample);
    const LightTable lights = makeLightTable(frame);
    if (hasAnalyticLights(frame))
    {
        const float3 rayDirection = normalize(WorldRayDirection());
        const AnalyticLightHit lightHit = intersectAnalyticLights(lights,
            spectralTables, WorldRayOrigin(), rayDirection, 0.001,
            payload.t, wavelengths);
        if (lightHit.valid && lightHit.distance < payload.t)
        {
            payload.hit = 4u;
            payload.t = lightHit.distance;
            payload.position = WorldRayOrigin() + rayDirection * lightHit.distance;
            payload.emissionSpectrum = lightHit.radiance;
            payload.lightPdf = lightHit.pdf;
            return;
        }
    }

    const uint renderDegree = uint(frame.extensionSettings[GaussianShDegreeSetting] + 0.5);
    const uint coefficientCount = min(gaussianUint(records, gaussianId,
        GaussianShCountOffset), (renderDegree + 1u) * (renderDegree + 1u));
    const uint order = coefficientCount >= 16u ? 3u
        : coefficientCount >= 9u ? 2u
        : coefficientCount >= 4u ? 1u : 0u;
    payload.radiance = max(evaluateGaussianSh(records, gaussianId, order,
        -WorldRayDirection()), 0.0);
    payload.albedo = payload.radiance;

    // The ellipsoid's gradient: the normalized-space point carried back to
    // world space by the transpose of the world-to-object map.
    const float3 localPoint = ObjectRayOrigin() + ObjectRayDirection() * exactT;
    const float3x4 worldToObject = WorldToObject3x4();
    payload.normal = normalize(localPoint.x * worldToObject[0].xyz
        + localPoint.y * worldToObject[1].xyz + localPoint.z * worldToObject[2].xyz);
    payload.geometricNormal = payload.normal;
    // Acceptance in the any-hit stage is stochastic and therefore already
    // carries the Gaussian's density in expectation, in both shading modes. A
    // path that reaches closest hit is fully covered; republishing the density
    // as alpha would composite it a second time.
    payload.alpha = 1.0;

    payload.bsdfWeight = float4(0.0);
    payload.emissionSpectrum = float4(0.0);
    payload.nextDirection = float3(0.0);
    payload.sampleValid = 0u;
    payload.directSpectrum = float4(0.0);
    payload.shadowDirection = float3(0.0);
    payload.shadowDistance = 0.0;
    payload.shadowValid = 0u;
    payload.bsdfPdf = 0.0;

    // Direct colour reproduces 3DGS display semantics and terminates. GI
    // mirrors the renderer path: SH is isotropic spectral albedo, direct light
    // evaluates albedo/(4*pi), and continuation samples the sphere uniformly.
    if (uint(frame.extensionSettings[GaussianShadingModeSetting] + 0.5)
        == GaussianShadingDirectColor)
        return;

    payload.hit = 3u;
    const SampledSpectrum gaussianAlbedo = rgbAlbedoToSpectrum(
        spectralTables, payload.albedo, wavelengths);
    Rng rng;
    rng.state = payload.seed ^ (0xC2B2AE35u * (payload.depth + 1u));

    if (hasAnalyticLights(frame)
        && frame.environment != nullptr)
    {
        Environment* environments = frame.environment;
        const Environment environment = environments[0];
        const float finiteWeight = max(lights.finiteWeight, 0.0);
        const float environmentWeight = max(environment.importanceWeight, 0.0);
        const float totalWeight = finiteWeight + environmentWeight;
        const float finiteProbability = totalWeight > 0.0
            ? finiteWeight / totalWeight : 0.0;
        const bool chooseFinite = finiteProbability > 0.0
            && (environmentWeight <= 0.0 || rng.nextFloat() < finiteProbability);
        SampledSpectrum radianceOverPdf = SampledSpectrum(0.0);
        float3 lightDirection = float3(0.0);
        float lightDistance = 0.0;
        bool lightValid = false;
        bool meshLight = false;
        if (chooseFinite)
        {
            const AnalyticLightSample light = sampleAnalyticLight(lights,
                spectralTables, payload.position, wavelengths, rng);
            lightDirection = light.direction;
            lightDistance = light.distance;
            radianceOverPdf = light.mesh
                ? SampledSpectrum(light.emissionMultiplier)
                : light.radianceOverSelectionPdf;
            radianceOverPdf /= max(finiteProbability, 1.0e-20);
            meshLight = light.mesh;
            payload.shadowInstance = light.instanceIndex;
            payload.shadowPrimitive = light.primitiveIndex;
            lightValid = light.valid;
        }
        else if (environmentWeight > 0.0)
        {
            const float environmentProbability = environmentWeight / totalWeight;
            const EnvironmentSample sample = sampleEnvironmentDirection(
                environment, rng);
            lightDirection = sample.direction;
            lightDistance = 1.0e16;
            radianceOverPdf = rgbIlluminantToSpectrum(spectralTables,
                environmentRadianceRgb(environment, sample.direction, false),
                wavelengths) / max(environmentProbability * sample.pdf, 1.0e-20);
            lightValid = sample.pdf > 0.0;
        }
        if (lightValid)
        {
            const SampledSpectrum direct = gaussianAlbedo * GaussianInv4Pi
                * radianceOverPdf;
            if (spectrumIsFinite(direct) && spectrumMaxComponent(direct) > 0.0)
            {
                payload.directSpectrum = direct;
                payload.shadowDirection = lightDirection;
                payload.shadowDistance = lightDistance;
                payload.shadowValid = meshLight ? 2u : 1u;
            }
        }
    }
    payload.bsdfWeight = gaussianAlbedo;
    payload.nextDirection = sampleGaussianIsotropic(rng);
    payload.sampleValid = spectrumIsFinite(gaussianAlbedo)
        && spectrumMaxComponent(gaussianAlbedo) > 0.0 ? 1u : 0u;
    payload.bsdfPdf = GaussianInv4Pi;
    payload.seed = rng.state;
}
