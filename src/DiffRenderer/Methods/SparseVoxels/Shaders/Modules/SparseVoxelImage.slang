#include "SparseVoxelLayout.h"

typealias ImageArguments = SparseVoxelLayout::ImageArguments;

static const int radius = 5;
static const float window[11] = { 0.001028380, 0.007598758, 0.036000772, 0.109360690, 0.213005538, 0.266011725,
                                  0.213005538, 0.109360690, 0.036000772, 0.007598758, 0.001028380 };
static const float c1 = 0.01 * 0.01;
static const float c2 = 0.03 * 0.03;
static const uint momentCount = 5;
static const uint partialCount = 3;
static const uint squaredErrorSlot = 6;
static const uint ssimSlot = 7;
static const uint regularizerSlot = 8;

//! The taps of the bilinear filter of torch.nn.functional.interpolate with antialias, for one output index.
struct Taps {
    int start;
    int count;
    float center;
    float inverseScale;
    float total;

    float getWeight(int tap) {
        return max(0.0, 1.0 - abs((float(tap + start) - center + 0.5) * inverseScale));
    }
};

Taps getTaps(uint input, uint output, uint index) {
    const float scale = float(input) / float(output);
    const float support = scale >= 1.0 ? scale : 1.0;
    Taps taps;
    taps.inverseScale = scale >= 1.0 ? 1.0 / scale : 1.0;
    taps.center = scale * (float(index) + 0.5);
    taps.start = max(int(taps.center - support + 0.5), 0);
    taps.count = min(int(taps.center + support + 0.5), int(input)) - taps.start;
    taps.total = 0.0;
    for (int tap = 0; tap < taps.count; ++tap)
        taps.total += taps.getWeight(tap);
    return taps;
}

float decodeChannel(uint packed, uint channel) {
    return float((packed >> (channel * 8)) & 0xff) / 255.0;
}

float3 decodeTarget(uint packed) {
    return float3(decodeChannel(packed, 0), decodeChannel(packed, 1), decodeChannel(packed, 2));
}

float3 loadFloat3(Ptr<float> values, uint index) {
    return float3(values[index * 3], values[index * 3 + 1], values[index * 3 + 2]);
}

void addWaveSum(AtomicPtr<float> sums, uint slot, float value) {
    const float sum = WaveActiveSum(value);
    if (WaveIsFirstLane() && sum != 0.0)
        atomicAdd(sums + slot, sum);
}

float3 getMeanColor(ImageArguments arguments) {
    if (arguments.meanBackground == 0)
        return float3(0.0);
    const float pixels = float(arguments.rawWidth * arguments.rawHeight);
    return float3(atomicLoad(arguments.sums), atomicLoad(arguments.sums + 1), atomicLoad(arguments.sums + 2)) / pixels;
}

void resampleTargetImage(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    if (any(id.xy >= uint2(arguments.rawWidth, arguments.rawHeight)))
        return;
    const Taps columns = getTaps(arguments.width, arguments.rawWidth, id.x);
    const Taps rows = getTaps(arguments.height, arguments.rawHeight, id.y);
    float3 value = float3(0.0);
    for (int row = 0; row < rows.count; ++row)
        for (int column = 0; column < columns.count; ++column) {
            const uint source = uint(row + rows.start) * arguments.width + uint(column + columns.start);
            value += rows.getWeight(row) * columns.getWeight(column) * decodeTarget(arguments.target[source]);
        }
    const uint pixel = id.y * arguments.rawWidth + id.x;
    const float3 resampled = value / (rows.total * columns.total);
    arguments.targetResampled[pixel * 3] = resampled.x;
    arguments.targetResampled[pixel * 3 + 1] = resampled.y;
    arguments.targetResampled[pixel * 3 + 2] = resampled.z;
}

//! Sums the raw colours for the background of an unbounded scene, and the concentration and inside losses of the transmittance.
void sumRawImage(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    const bool inside = all(id.xy < uint2(arguments.rawWidth, arguments.rawHeight));
    const uint pixel = inside ? id.y * arguments.rawWidth + id.x : 0;
    const float3 color = inside ? loadFloat3(arguments.raw, pixel) : float3(0.0);
    const float transmittance = inside ? arguments.transmittance[pixel] : 0.0;
    const float pixels = float(arguments.rawWidth * arguments.rawHeight);
    const float concentration = transmittance * transmittance * (1.0 - transmittance) * (1.0 - transmittance);
    const float regularizer = (arguments.concentrationWeight * concentration + arguments.insideWeight * transmittance * transmittance) / pixels;
    if (arguments.meanBackground != 0)
        for (uint channel = 0; channel < 3; ++channel)
            addWaveSum(arguments.sums, channel, color[channel]);
    addWaveSum(arguments.sums, regularizerSlot, regularizer);
}

void resampleRawImage(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    if (any(id.xy >= uint2(arguments.width, arguments.height)))
        return;
    const float3 mean = getMeanColor(arguments);
    const Taps columns = getTaps(arguments.rawWidth, arguments.width, id.x);
    const Taps rows = getTaps(arguments.rawHeight, arguments.height, id.y);
    float3 value = float3(0.0);
    for (int row = 0; row < rows.count; ++row)
        for (int column = 0; column < columns.count; ++column) {
            const uint source = uint(row + rows.start) * arguments.rawWidth + uint(column + columns.start);
            value += rows.getWeight(row) * columns.getWeight(column) * (loadFloat3(arguments.raw, source) + arguments.transmittance[source] * mean);
        }
    const uint pixel = id.y * arguments.width + id.x;
    const float3 resampled = value / (rows.total * columns.total);
    arguments.output[pixel * 3] = resampled.x;
    arguments.output[pixel * 3 + 1] = resampled.y;
    arguments.output[pixel * 3 + 2] = resampled.z;
}

uint getPlane(ImageArguments arguments, uint index, uint channel) {
    return (index * 3 + channel) * arguments.width * arguments.height;
}

float loadOutput(ImageArguments arguments, uint pixel, uint channel) {
    return clamp(arguments.output[pixel * 3 + channel], 0.0, 1.0);
}

float loadTarget(ImageArguments arguments, uint pixel, uint channel) {
    return decodeChannel(arguments.target[pixel], channel);
}

bool isValidSsim(ImageArguments arguments, uint2 pixel) {
    return all(pixel >= uint2(radius)) && all(pixel + uint(radius) < uint2(arguments.width, arguments.height));
}

float getSsimCount(ImageArguments arguments) {
    return 3.0 * float(arguments.width - 2 * radius) * float(arguments.height - 2 * radius);
}

void filterSsimRows(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    if (any(id.xy >= uint2(arguments.width, arguments.height)))
        return;
    const uint pixel = id.y * arguments.width + id.x;
    for (uint channel = 0; channel < 3; ++channel) {
        float moments[momentCount] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
        for (int tap = -radius; tap <= radius; ++tap) {
            const int column = int(id.x) + tap;
            if (column < 0 || column >= int(arguments.width))
                continue;
            const uint source = id.y * arguments.width + uint(column);
            const float x = loadOutput(arguments, source, channel);
            const float y = loadTarget(arguments, source, channel);
            const float weight = window[tap + radius];
            moments[0] += weight * x;
            moments[1] += weight * y;
            moments[2] += weight * x * x;
            moments[3] += weight * y * y;
            moments[4] += weight * x * y;
        }
        for (uint moment = 0; moment < momentCount; ++moment)
            arguments.rows[getPlane(arguments, moment, channel) + pixel] = moments[moment];
    }
}

//! The SSIM of fused-ssim with valid padding and its partial derivatives by the mean, E[x^2] and E[xy] of the rendered image, scaled by dLoss/dSSIM.
void filterSsimColumns(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    const bool inside = all(id.xy < uint2(arguments.width, arguments.height));
    const bool valid = inside && isValidSsim(arguments, id.xy);
    const uint pixel = inside ? id.y * arguments.width + id.x : 0;
    const float scale = -arguments.ssimWeight / getSsimCount(arguments);
    const float squaredScale = 1.0 / float(3 * arguments.width * arguments.height);
    float ssim = 0.0;
    float squaredError = 0.0;
    for (uint channel = 0; inside && channel < 3; ++channel) {
        float moments[momentCount] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
        for (int tap = -radius; tap <= radius; ++tap) {
            const int row = int(id.y) + tap;
            if (row < 0 || row >= int(arguments.height))
                continue;
            const uint source = uint(row) * arguments.width + id.x;
            for (uint moment = 0; moment < momentCount; ++moment)
                moments[moment] += window[tap + radius] * arguments.rows[getPlane(arguments, moment, channel) + source];
        }
        const float difference = loadOutput(arguments, pixel, channel) - loadTarget(arguments, pixel, channel);
        squaredError += difference * difference * squaredScale;
        const float meanX = moments[0];
        const float meanY = moments[1];
        const float covariance = moments[4] - meanX * meanY;
        const float numerator1 = 2.0 * meanX * meanY + c1;
        const float numerator2 = 2.0 * covariance + c2;
        const float denominator1 = meanX * meanX + meanY * meanY + c1;
        const float denominator2 = moments[2] - meanX * meanX + moments[3] - meanY * meanY + c2;
        const float value = numerator1 * numerator2 / (denominator1 * denominator2);
        float partials[partialCount] = { 0.0, 0.0, 0.0 };
        if (valid) {
            ssim += value;
            const float product = denominator1 * denominator2;
            partials[0] = scale
                          * (2.0 * meanY * (numerator2 - numerator1) / product - 2.0 * meanX * value / denominator1
                             + 2.0 * meanX * value / denominator2);
            partials[1] = scale * -value / denominator2;
            partials[2] = scale * 2.0 * numerator1 / product;
        }
        for (uint partial = 0; partial < partialCount; ++partial)
            arguments.partials[getPlane(arguments, partial, channel) + pixel] = partials[partial];
    }
    addWaveSum(arguments.sums, squaredErrorSlot, squaredError);
    addWaveSum(arguments.sums, ssimSlot, ssim);
}

void filterSsimGradientRows(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    if (any(id.xy >= uint2(arguments.width, arguments.height)))
        return;
    const uint pixel = id.y * arguments.width + id.x;
    for (uint channel = 0; channel < 3; ++channel)
        for (uint partial = 0; partial < partialCount; ++partial) {
            float sum = 0.0;
            for (int tap = -radius; tap <= radius; ++tap) {
                const int column = int(id.x) + tap;
                if (column >= 0 && column < int(arguments.width))
                    sum += window[tap + radius] * arguments.partials[getPlane(arguments, partial, channel) + id.y * arguments.width + uint(column)];
            }
            arguments.rows[getPlane(arguments, partial, channel) + pixel] = sum;
        }
}

//! dLoss/dImage of the MSE and the SSIM term, masked where the clamp to [0, 1] cuts the value as in torch.clamp.
void filterSsimGradientColumns(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    if (any(id.xy >= uint2(arguments.width, arguments.height)))
        return;
    const uint pixel = id.y * arguments.width + id.x;
    const float squaredScale = 2.0 / float(3 * arguments.width * arguments.height);
    for (uint channel = 0; channel < 3; ++channel) {
        float filtered[partialCount] = { 0.0, 0.0, 0.0 };
        for (int tap = -radius; tap <= radius; ++tap) {
            const int row = int(id.y) + tap;
            if (row < 0 || row >= int(arguments.height))
                continue;
            for (uint partial = 0; partial < partialCount; ++partial)
                filtered[partial] += window[tap + radius] * arguments.rows[getPlane(arguments, partial, channel) + uint(row) * arguments.width + id.x];
        }
        const float raw = arguments.output[pixel * 3 + channel];
        const float x = clamp(raw, 0.0, 1.0);
        const float y = loadTarget(arguments, pixel, channel);
        const float gradient = filtered[0] + 2.0 * x * filtered[1] + y * filtered[2] + squaredScale * (x - y);
        arguments.outputGradient[pixel * 3 + channel] = raw >= 0.0 && raw <= 1.0 ? gradient : 0.0;
    }
}

void resampleImageBackward(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    if (any(id.xy >= uint2(arguments.width, arguments.height)))
        return;
    const uint pixel = id.y * arguments.width + id.x;
    const float3 gradient = loadFloat3(arguments.outputGradient, pixel);
    if (all(gradient == 0.0))
        return;
    const Taps columns = getTaps(arguments.rawWidth, arguments.width, id.x);
    const Taps rows = getTaps(arguments.rawHeight, arguments.height, id.y);
    const float normalization = 1.0 / (rows.total * columns.total);
    for (int row = 0; row < rows.count; ++row)
        for (int column = 0; column < columns.count; ++column) {
            const uint target = uint(row + rows.start) * arguments.rawWidth + uint(column + columns.start);
            const float3 value = rows.getWeight(row) * columns.getWeight(column) * normalization * gradient;
            for (uint channel = 0; channel < 3; ++channel)
                atomicAdd(arguments.rawGradient + target * 3 + channel, value[channel]);
        }
}

void sumRawGradients(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    const bool inside = all(id.xy < uint2(arguments.rawWidth, arguments.rawHeight));
    const uint pixel = inside ? id.y * arguments.rawWidth + id.x : 0;
    const float transmittance = inside ? arguments.transmittance[pixel] : 0.0;
    for (uint channel = 0; channel < 3; ++channel)
        addWaveSum(arguments.sums, 3 + channel, inside ? transmittance * atomicLoad(arguments.rawGradient + pixel * 3 + channel) : 0.0);
}

//! Adds the gradient of the mean background to every raw colour and writes dLoss/dT of the background, the concentration and the inside loss.
void finishRawGradients(uint3 id) {
    const ImageArguments arguments = rootArguments<ImageArguments>();
    if (any(id.xy >= uint2(arguments.rawWidth, arguments.rawHeight)))
        return;
    const uint pixel = id.y * arguments.rawWidth + id.x;
    const float pixels = float(arguments.rawWidth * arguments.rawHeight);
    const float3 mean = getMeanColor(arguments);
    const float3 meanGradient = arguments.meanBackground != 0
                                    ? float3(atomicLoad(arguments.sums + 3), atomicLoad(arguments.sums + 4), atomicLoad(arguments.sums + 5)) / pixels
                                    : float3(0.0);
    float3 gradient;
    for (uint channel = 0; channel < 3; ++channel) {
        gradient[channel] = atomicLoad(arguments.rawGradient + pixel * 3 + channel);
        atomicStore(arguments.rawGradient + pixel * 3 + channel, gradient[channel] + meanGradient[channel]);
    }
    const float transmittance = arguments.transmittance[pixel];
    const float opacity = 1.0 - transmittance;
    const float concentration = 2.0 * transmittance * opacity * opacity - 2.0 * transmittance * transmittance * opacity;
    arguments.transmittanceGradient[pixel] =
        dot(gradient, mean) + (arguments.concentrationWeight * concentration + arguments.insideWeight * 2.0 * transmittance) / pixels;
}
