import NoorRHI;
import Common.Math;
import Common.Frame;
import Common.Sampling;

//! Cycles' sheen, Zeltner, Burley and Chiang's LTC fit: the frame turns the view into its xz plane, as make_orthonormals_safe_tangent.
Frame makeSheenFrame(float3 normal, float3 view) {
    const float3 bitangent = cross(normal, view);
    if (dot(bitangent, bitangent) < 1e-12)
        return makeFrame(normal);
    Frame frame;
    frame.normal = normal;
    frame.bitangent = normalize(bitangent);
    frame.tangent = cross(frame.bitangent, normal);
    return frame;
}

//! The LTC density of a local direction, as f * cos(i) of a unit-albedo lobe, which is also the pdf of sampleSheen.
float sheenDensity(float a, float b, float3 i) {
    const float lengthSquared = square(a * i.x + b * i.z) + square(a * i.y) + square(i.z);
    return invPi * max(i.z, 0.0) * square(a / lengthSquared);
}

float3 sampleSheen(float a, float b, float2 u) {
    const float2 disk = sampleConcentricDisk(u);
    const float diskZ = safeSqrt(1.0 - dot(disk, disk));
    return normalize(float3(disk.x - diskZ * b, disk.y, diskZ * a));
}
