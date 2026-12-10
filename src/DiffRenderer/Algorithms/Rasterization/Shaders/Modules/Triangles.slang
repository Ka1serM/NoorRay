struct TexelBuffer {
    Ptr<float> texels;
    int2 size;
};

float3 fetch(TexelBuffer texture, int2 texel) {
    const uint index = (texel.y * texture.size.x + texel.x) * 3;
    return float3(texture.texels[index], texture.texels[index + 1], texture.texels[index + 2]);
}

[Differentiable]
float3 sampleBilinear(no_diff TexelBuffer texture, float2 uv) {
    const float2 texel = (uv - no_diff floor(uv)) * float2(texture.size) - 0.5;
    const float2 base = no_diff floor(texel);
    const float2 weight = texel - base;
    int2 low = int2(base);
    int2 high = low + 1;
    low += select(low < 0, texture.size, int2(0));
    high -= select(high >= texture.size, texture.size, int2(0));
    const float3 bottom = lerp(no_diff fetch(texture, low), no_diff fetch(texture, int2(high.x, low.y)), weight.x);
    const float3 top = lerp(no_diff fetch(texture, int2(low.x, high.y)), no_diff fetch(texture, high), weight.x);
    return lerp(bottom, top, weight.y);
}

[Differentiable]
float2 getBarycentrics(float4 p0, float4 p1, float4 p2, no_diff float2 pixel) {
    const float2 q0 = p0.xy - pixel * p0.w;
    const float2 q1 = p1.xy - pixel * p1.w;
    const float2 q2 = p2.xy - pixel * p2.w;
    const float a0 = q1.x * q2.y - q1.y * q2.x;
    const float a1 = q2.x * q0.y - q2.y * q0.x;
    const float a2 = q0.x * q1.y - q0.y * q1.x;
    return float2(a0, a1) / (a0 + a1 + a2);
}
