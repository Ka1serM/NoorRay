import NoorRHI;
import Display.FilmAlpha;
import Display.Records;

[shader("compute")]
[numthreads(8, 8, 1)]
void stillMean(uint3 id : SV_DispatchThreadID) {
    const StillMeanArguments arguments = rootArguments<StillMeanArguments>();
    if (id.x >= arguments.width || id.y >= arguments.height)
        return;
    const uint2 filmSize = uint2(arguments.filmWidth, arguments.filmHeight);
    const float alpha = filmAlpha(arguments.film, filmSize, id.xy, uint2(arguments.width, arguments.height));
    const float3 color = arguments.upscaled != 0 ? arguments.image.Load(int2(id.xy)).xyz : arguments.film[id.y * filmSize.x + id.x].xyz;
    const uint index = id.y * arguments.width + id.x;
    const float4 current = float4(color, alpha);
    const float4 mean = arguments.count == 0 ? current : lerp(arguments.mean[index], current, 1.0 / float(arguments.count + 1));
    arguments.mean[index] = mean;
    if (arguments.shares != 0)
        arguments.destination[id.xy] = mean;
}
