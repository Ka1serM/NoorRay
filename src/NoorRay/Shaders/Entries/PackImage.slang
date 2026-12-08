import NoorRHI;
import Display.Records;

[shader("compute")]
[numthreads(8, 8, 1)]
void packImage(uint3 id : SV_DispatchThreadID) {
    const PackImageArguments arguments = rootArguments<PackImageArguments>();
    if (id.x >= arguments.width || id.y >= arguments.height)
        return;
    const float4 color = arguments.image[id.xy];
    arguments.destination[id.y * arguments.width + id.x] = uint2(f32tof16(color.x) | f32tof16(color.y) << 16, f32tof16(color.z) | f32tof16(color.w) << 16);
}
