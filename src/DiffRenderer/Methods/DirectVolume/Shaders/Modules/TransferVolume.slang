typealias Arguments = TransferMarching::Arguments;

static const float stopTransmittance = 1e-4;

struct Ray {
    float3 origin;
    float3 direction;
    float near;
    float far;
};

Ray getRay(Arguments arguments, uint2 pixel) {
    const float2 film = (float2(pixel) + 0.5 - arguments.intrinsics.zw) / arguments.intrinsics.xy;
    Ray ray;
    ray.origin = arguments.origin.xyz;
    ray.direction = normalize(film.x * arguments.rows[0].xyz + film.y * arguments.rows[1].xyz + arguments.rows[2].xyz);
    const float3 inverse = 1.0 / ray.direction;
    const float3 low = (-0.5 - ray.origin) * inverse;
    const float3 high = (0.5 - ray.origin) * inverse;
    const float3 near = min(low, high);
    const float3 far = max(low, high);
    ray.near = max(max(max(near.x, near.y), near.z), 0.0);
    ray.far = min(min(far.x, far.y), far.z);
    return ray;
}

uint getSampleCount(Arguments arguments, Ray ray) {
    if (ray.far <= ray.near)
        return 0;
    return uint(max(ceil((ray.far - ray.near) / arguments.stepSize - 0.5), 0.0));
}

float loadValue(Arguments arguments, int3 voxel) {
    if (any(voxel < 0) || voxel.x >= int(arguments.volumeWidth) || voxel.y >= int(arguments.volumeHeight) || voxel.z >= int(arguments.volumeDepth))
        return 0.0;
    return arguments.volume[(uint(voxel.z) * arguments.volumeHeight + uint(voxel.y)) * arguments.volumeWidth + uint(voxel.x)];
}

float sampleVolume(Arguments arguments, float3 position) {
    const float3 coordinate = (position + 0.5) * float3(arguments.volumeWidth, arguments.volumeHeight, arguments.volumeDepth) - 0.5;
    const float3 base = floor(coordinate);
    const float3 fraction = coordinate - base;
    const int3 voxel = int3(base);
    const float x00 = lerp(loadValue(arguments, voxel), loadValue(arguments, voxel + int3(1, 0, 0)), fraction.x);
    const float x10 = lerp(loadValue(arguments, voxel + int3(0, 1, 0)), loadValue(arguments, voxel + int3(1, 1, 0)), fraction.x);
    const float x01 = lerp(loadValue(arguments, voxel + int3(0, 0, 1)), loadValue(arguments, voxel + int3(1, 0, 1)), fraction.x);
    const float x11 = lerp(loadValue(arguments, voxel + int3(0, 1, 1)), loadValue(arguments, voxel + int3(1, 1, 1)), fraction.x);
    return lerp(lerp(x00, x10, fraction.y), lerp(x01, x11, fraction.y), fraction.z);
}

struct Sample {
    float3 color;
    float alpha;
    //! The lower of the two transfer function entries and the weight of the upper one.
    uint base;
    float fraction;
};

Sample shadeSample(Arguments arguments, Ray ray, uint index) {
    const float distance = ray.near + (float(index) + 0.5) * arguments.stepSize;
    const float value = sampleVolume(arguments, ray.origin + ray.direction * distance);
    const float position = clamp(value, 0.0, 1.0) * float(TransferMarching::entryCount - 1);
    Sample sample;
    sample.base = uint(min(floor(position), float(TransferMarching::entryCount - 2)));
    sample.fraction = position - float(sample.base);
    const float4 entry = lerp(arguments.transferFunction[sample.base], arguments.transferFunction[sample.base + 1], sample.fraction);
    sample.color = entry.xyz;
    sample.alpha = 1.0 - exp(-entry.w * arguments.stepSize);
    return sample;
}

uint getPixel(Arguments arguments, uint2 pixel) {
    return 3 * (pixel.y * arguments.width + pixel.x);
}

void renderPixel(Arguments arguments, uint2 pixel) {
    const Ray ray = getRay(arguments, pixel);
    const uint count = getSampleCount(arguments, ray);
    float3 color = float3(0.0);
    float transmittance = 1.0;
    for (uint index = 0; index < count && transmittance > stopTransmittance; ++index) {
        const Sample sample = shadeSample(arguments, ray, index);
        color += transmittance * sample.alpha * sample.color;
        transmittance *= 1.0 - sample.alpha;
    }
    color += transmittance * arguments.background.xyz;
    const uint index = getPixel(arguments, pixel);
    arguments.image[index] = color.x;
    arguments.image[index + 1] = color.y;
    arguments.image[index + 2] = color.z;
}

//! Collects the gradients of the entry pair that consecutive samples share, so a ray adds to the atomics only when its pair changes.
struct EntryGradients {
    int base;
    float4 low;
    float4 high;

    __init() {
        base = -1;
        low = float4(0.0);
        high = float4(0.0);
    }

    [mutating]
    void flush(Arguments arguments) {
        if (base < 0)
            return;
        const AtomicPtr<float> target = arguments.transferFunctionGradients + 4 * uint(base);
        for (uint channel = 0; channel < 4; ++channel) {
            if (low[channel] != 0.0)
                atomicAdd(target + channel, low[channel]);
            if (high[channel] != 0.0)
                atomicAdd(target + 4 + channel, high[channel]);
        }
        this = EntryGradients();
    }

    [mutating]
    void add(Arguments arguments, Sample sample, float4 gradient) {
        if (int(sample.base) != base) {
            flush(arguments);
            base = int(sample.base);
        }
        low += (1.0 - sample.fraction) * gradient;
        high += sample.fraction * gradient;
    }
}

//! The adjoint of the front-to-back compositing: an extinction change at a sample scales the light behind it.
void backwardPixel(Arguments arguments, uint2 pixel) {
    const uint index = getPixel(arguments, pixel);
    const float3 color = float3(arguments.image[index], arguments.image[index + 1], arguments.image[index + 2]);
    const float3 gradient = float3(arguments.imageGradients[index], arguments.imageGradients[index + 1], arguments.imageGradients[index + 2]);
    if (all(gradient == 0.0))
        return;
    const Ray ray = getRay(arguments, pixel);
    const uint count = getSampleCount(arguments, ray);
    EntryGradients gradients = EntryGradients();
    float3 accumulated = float3(0.0);
    float transmittance = 1.0;
    for (uint step = 0; step < count && transmittance > stopTransmittance; ++step) {
        const Sample sample = shadeSample(arguments, ray, step);
        const float weight = transmittance * sample.alpha;
        accumulated += weight * sample.color;
        transmittance *= 1.0 - sample.alpha;
        const float extinctionGradient = arguments.stepSize * dot(gradient, transmittance * sample.color - (color - accumulated));
        gradients.add(arguments, sample, float4(weight * gradient, extinctionGradient));
    }
    gradients.flush(arguments);
}
