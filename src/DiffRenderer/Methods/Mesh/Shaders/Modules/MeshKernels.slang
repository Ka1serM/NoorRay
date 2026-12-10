#include "MeshAntialias.slang"

static const uint maxLayers = MeshRasterizing::maxLayers;

bool isTextured(Arguments arguments) {
    return arguments.textureWidth > 0;
}

void clearAccumulators(Arguments arguments, uint index) {
    if (index < arguments.vertexCount * 4)
        atomicStore(arguments.clipGradient + index, 0.0);
    if (index < arguments.vertexCount * vertexChannels)
        atomicStore(arguments.vertexMaterialAccumulator + index, 0.0);
    if (index < arguments.vertexCount * 3) {
        atomicStore(arguments.normalSums + index, 0.0);
        atomicStore(arguments.tangentSums + index, 0.0);
        atomicStore(arguments.normalGradient + index, 0.0);
        atomicStore(arguments.tangentGradient + index, 0.0);
        atomicStore(arguments.shadingPositionGradient + index, 0.0);
        atomicStore(arguments.laplaceTerms + index, 0.0);
    }
    if (index < arguments.texelCount * texelChannels)
        atomicStore(arguments.texelAccumulator + index, 0.0);
}

void projectVertex(Arguments arguments, uint vertex) {
    arguments.clip[vertex] = project(loadVector(arguments.positions, vertex), arguments.projection);
}

//! auto_normals and compute_tangents of nvdiffrec: the area weighted face normals and the uv tangents of the faces, summed on the vertices.
void accumulateFace(Arguments arguments, uint triangle) {
    const uint3 vertices = getTriangle(arguments, triangle);
    const float3 p0 = loadVector(arguments.positions, vertices.x);
    const float3 p1 = loadVector(arguments.positions, vertices.y);
    const float3 p2 = loadVector(arguments.positions, vertices.z);
    const float3 normal = getAreaNormal(p0, p1, p2);
    [ForceUnroll] for (uint corner = 0; corner < 3; ++corner) addVector(arguments.normalSums, vertices[corner], normal);
    if (!isTextured(arguments))
        return;
    const float3 tangent =
        getFaceTangent(p0, p1, p2, loadUv(arguments, triangle * 3), loadUv(arguments, triangle * 3 + 1), loadUv(arguments, triangle * 3 + 2));
    [ForceUnroll] for (uint corner = 0; corner < 3; ++corner) addVector(arguments.tangentSums, vertices[corner], tangent);
}

void finishVertex(Arguments arguments, uint vertex) {
    const float3 normal = finishNormal(loadAtomicVector(arguments.normalSums, vertex));
    storeVector(arguments.normals, vertex, normal);
    if (isTextured(arguments))
        storeVector(arguments.tangents, vertex, finishTangent(loadAtomicVector(arguments.tangentSums, vertex), normal));
}

struct RasterVaryings {
    float4 position : SV_Position;
    nointerpolation uint triangle : TRIANGLE;
};

RasterVaryings rasterizeCorner(Arguments arguments, uint corner) {
    const float4 clip = arguments.clip[arguments.triangles[corner]];
    RasterVaryings output;
    output.position = float4(clip.x, -clip.y, clip.z, clip.w);
    output.triangle = corner / 3;
    return output;
}

//! The depth peeling of dr.DepthPeeler: a later layer keeps only the fragments behind the depth of the layer before it.
bool isPeeled(Arguments arguments, float4 position) {
    if (arguments.layer == 0)
        return false;
    const uint2 pixel = uint2(position.xy);
    return position.z <= arguments.peelDepth[pixel.y * arguments.projection.width + pixel.x];
}

float2 getRasterOutput(RasterVaryings input) {
    return float2(float(input.triangle + 1), input.position.z);
}

void resolveLayer(Arguments arguments, uint2 pixel) {
    const uint index = pixel.y * arguments.projection.width + pixel.x;
    const float2 value = arguments.ids.Load(int2(pixel)).xy;
    float4 result = float4(0.0);
    float peel = 2.0;
    if (value.x > 0.0) {
        const uint3 vertices = getTriangle(arguments, uint(value.x) - 1);
        const float3 edges =
            getEdgeFunctions(arguments.clip[vertices.x], arguments.clip[vertices.y], arguments.clip[vertices.z], getPixelCenter(arguments, pixel));
        const float area = edges.x + edges.y + edges.z;
        float2 barycentrics = area == 0.0 ? float2(1.0 / 3.0) : saturate(edges.xy / area);
        barycentrics /= max(barycentrics.x + barycentrics.y, 1.0);
        result = float4(barycentrics, value.y, value.x);
        peel = value.y;
    }
    arguments.raster[getLayerPixel(arguments, arguments.layer, index)] = result;
    arguments.peelDepth[index] = peel;
}

LayerSample evaluateSample(Arguments arguments, uint2 pixel, uint layerPixel, uint triangle) {
    const uint3 vertices = getTriangle(arguments, triangle);
    const PixelContext context = makeContext(arguments, pixel, layerPixel, triangle);
    if (isTextured(arguments))
        return shadeTextured(loadCorners(arguments, vertices), context, arguments);
    return shadeVertexColored(loadCorners(arguments, vertices), loadVertexMaterials(arguments, vertices), context, arguments);
}

void shadeLayer(Arguments arguments, uint2 pixel) {
    const uint layerPixel = getLayerPixel(arguments, arguments.layer, pixel.y * arguments.projection.width + pixel.x);
    const float4 raster = arguments.raster[layerPixel];
    LayerSample sample;
    sample.color = float4(0.0);
    sample.regularizers = float2(0.0);
    if (raster.w > 0.0)
        sample = evaluateSample(arguments, pixel, layerPixel, uint(raster.w) - 1);
    arguments.surface[layerPixel] = sample.color;
    arguments.regularizers[layerPixel] = sample.regularizers;
}

float getCoverage(Arguments arguments, uint layerPixel) {
    return arguments.raster[layerPixel].w > 0.0 ? 1.0 : 0.0;
}

float4 getBelow(Arguments arguments, uint layer, uint index) {
    if (layer + 1 < arguments.layerCount)
        return arguments.composite[getLayerPixel(arguments, layer + 1, index)];
    return arguments.background;
}

//! composite_buffer of nvdiffrec: the layer over the antialiased composite of the layers behind it, by its coverage times its kd alpha.
void compositeLayer(Arguments arguments, uint2 pixel) {
    const uint index = pixel.y * arguments.projection.width + pixel.x;
    const uint layerPixel = getLayerPixel(arguments, arguments.layer, index);
    const float4 surface = arguments.surface[layerPixel];
    const float weight = getCoverage(arguments, layerPixel) * surface.w;
    arguments.blended[layerPixel] = lerp(getBelow(arguments, arguments.layer, index), float4(surface.xyz, 1.0), weight);
}

void antialiasLayer(Arguments arguments, uint2 pixel) {
    arguments.composite[getLayerPixel(arguments, arguments.layer, pixel.y * arguments.projection.width + pixel.x)] =
        antialiasPixel(arguments, arguments.layer, pixel);
}

void finishImage(Arguments arguments, uint2 pixel) {
    const uint index = pixel.y * arguments.projection.width + pixel.x;
    storeVector(arguments.image, index, srgbFromLinear(arguments.composite[index].xyz));
}

float getTargetAlpha(Arguments arguments, uint index) {
    return float(arguments.target[index] >> 24) / 255.0;
}

//! The kd smoothness and occlusion terms of nvdiffrec on the composites of their buffers without antialiasing: the mean of the value times the alpha.
void startRegularizerBackward(Arguments arguments, uint index) {
    float3 before[maxLayers];
    float3 accumulated = float3(0.0);
    for (int layer = int(arguments.layerCount) - 1; layer >= 0; --layer) {
        const uint layerPixel = getLayerPixel(arguments, uint(layer), index);
        before[layer] = accumulated;
        const float weight = getCoverage(arguments, layerPixel) * arguments.surface[layerPixel].w;
        accumulated = lerp(accumulated, float3(arguments.regularizers[layerPixel], 1.0), weight);
    }
    const float smooth = arguments.weights.smooth;
    const float occlusion = arguments.weights.occlusion;
    float3 gradient = float3(smooth * accumulated.z, occlusion * accumulated.z, smooth * accumulated.x + occlusion * accumulated.y);
    for (uint layer = 0; layer < arguments.layerCount; ++layer) {
        const uint layerPixel = getLayerPixel(arguments, layer, index);
        const float coverage = getCoverage(arguments, layerPixel);
        const float weight = coverage * arguments.surface[layerPixel].w;
        arguments.regularizerGradient[layerPixel] = gradient.xy * weight;
        const float weightGradient = dot(gradient, float3(arguments.regularizers[layerPixel], 1.0) - before[layer]);
        arguments.surfaceGradient[layerPixel] = float4(0.0, 0.0, 0.0, coverage * weightGradient);
        gradient *= 1.0 - weight;
    }
}

//! The gradient of the front composite: the sRGB transfer of the image, and the mean squared error of its alpha against the mask of nvdiffrec.
void startPixelBackward(Arguments arguments, uint2 pixel) {
    const uint index = pixel.y * arguments.projection.width + pixel.x;
    const float4 composite = arguments.composite[index];
    var colour = diffPair(composite.xyz);
    bwd_diff(srgbFromLinear)(colour, loadVector(arguments.imageGradient, index));
    float alphaGradient = 0.0;
    if (arguments.weights.alpha > 0.0)
        alphaGradient = 2.0 * arguments.weights.alpha * (composite.w - getTargetAlpha(arguments, index));
    arguments.compositeGradient[index] = float4(colour.d, alphaGradient);
    startRegularizerBackward(arguments, index);
}

void antialiasLayerBackward(Arguments arguments, uint2 pixel) {
    arguments.blendedGradient[getLayerPixel(arguments, arguments.layer, pixel.y * arguments.projection.width + pixel.x)] =
        antialiasPixelBackward(arguments, arguments.layer, pixel);
}

void compositeLayerBackward(Arguments arguments, uint2 pixel) {
    const uint index = pixel.y * arguments.projection.width + pixel.x;
    const uint layerPixel = getLayerPixel(arguments, arguments.layer, index);
    const float4 gradient = arguments.blendedGradient[layerPixel];
    const float4 surface = arguments.surface[layerPixel];
    const float coverage = getCoverage(arguments, layerPixel);
    const float weight = coverage * surface.w;
    float4 surfaceGradient = arguments.surfaceGradient[layerPixel];
    surfaceGradient.xyz += gradient.xyz * weight;
    surfaceGradient.w += coverage * dot(gradient, float4(surface.xyz, 1.0) - getBelow(arguments, arguments.layer, index));
    arguments.surfaceGradient[layerPixel] = surfaceGradient;
    if (arguments.layer + 1 < arguments.layerCount)
        arguments.compositeGradient[getLayerPixel(arguments, arguments.layer + 1, index)] = gradient * (1.0 - weight);
}

void scatterCorners(Arguments arguments, uint3 vertices, Corners.Differential corners) {
    addClip(arguments, vertices.x, corners.clip0);
    addClip(arguments, vertices.y, corners.clip1);
    addClip(arguments, vertices.z, corners.clip2);
    addVector(arguments.shadingPositionGradient, vertices.x, corners.position0);
    addVector(arguments.shadingPositionGradient, vertices.y, corners.position1);
    addVector(arguments.shadingPositionGradient, vertices.z, corners.position2);
    addVector(arguments.normalGradient, vertices.x, corners.normal0);
    addVector(arguments.normalGradient, vertices.y, corners.normal1);
    addVector(arguments.normalGradient, vertices.z, corners.normal2);
    if (!isTextured(arguments))
        return;
    addVector(arguments.tangentGradient, vertices.x, corners.tangent0);
    addVector(arguments.tangentGradient, vertices.y, corners.tangent1);
    addVector(arguments.tangentGradient, vertices.z, corners.tangent2);
}

void scatterVertexMaterials(Arguments arguments, uint3 vertices, VertexMaterials.Differential materials) {
    addMaterial(arguments.vertexMaterialAccumulator, vertices.x, 0, materials.kd0);
    addMaterial(arguments.vertexMaterialAccumulator, vertices.y, 0, materials.kd1);
    addMaterial(arguments.vertexMaterialAccumulator, vertices.z, 0, materials.kd2);
    addMaterial(arguments.vertexMaterialAccumulator, vertices.x, 3, materials.ks0);
    addMaterial(arguments.vertexMaterialAccumulator, vertices.y, 3, materials.ks1);
    addMaterial(arguments.vertexMaterialAccumulator, vertices.z, 3, materials.ks2);
}

void shadeLayerBackward(Arguments arguments, uint2 pixel) {
    const uint layerPixel = getLayerPixel(arguments, arguments.layer, pixel.y * arguments.projection.width + pixel.x);
    const float4 raster = arguments.raster[layerPixel];
    if (raster.w <= 0.0)
        return;
    const uint triangle = uint(raster.w) - 1;
    const uint3 vertices = getTriangle(arguments, triangle);
    const PixelContext context = makeContext(arguments, pixel, layerPixel, triangle);
    LayerSample.Differential gradient;
    gradient.color = arguments.surfaceGradient[layerPixel];
    gradient.regularizers = arguments.regularizerGradient[layerPixel];
    var corners = diffPair(loadCorners(arguments, vertices));
    if (isTextured(arguments)) {
        bwd_diff(shadeTextured)(corners, context, arguments, gradient);
    } else {
        var materials = diffPair(loadVertexMaterials(arguments, vertices));
        bwd_diff(shadeVertexColored)(corners, materials, context, arguments, gradient);
        scatterVertexMaterials(arguments, vertices, materials.d);
    }
    scatterCorners(arguments, vertices, corners.d);
}

void tangentVertexBackward(Arguments arguments, uint vertex) {
    var sum = diffPair(loadAtomicVector(arguments.tangentSums, vertex));
    var normal = diffPair(loadVector(arguments.normals, vertex));
    bwd_diff(finishTangent)(sum, normal, loadAtomicVector(arguments.tangentGradient, vertex));
    storeVector(arguments.tangentSumGradient, vertex, sum.d);
    addVector(arguments.normalGradient, vertex, normal.d);
}

void normalVertexBackward(Arguments arguments, uint vertex) {
    var sum = diffPair(loadAtomicVector(arguments.normalSums, vertex));
    bwd_diff(finishNormal)(sum, loadAtomicVector(arguments.normalGradient, vertex));
    storeVector(arguments.normalSumGradient, vertex, sum.d);
}

float3 sumCorners(Ptr<float> values, uint3 vertices) {
    return loadVector(values, vertices.x) + loadVector(values, vertices.y) + loadVector(values, vertices.z);
}

void faceTriangleBackward(Arguments arguments, uint triangle) {
    const uint3 vertices = getTriangle(arguments, triangle);
    var p0 = diffPair(loadVector(arguments.positions, vertices.x));
    var p1 = diffPair(loadVector(arguments.positions, vertices.y));
    var p2 = diffPair(loadVector(arguments.positions, vertices.z));
    bwd_diff(getAreaNormal)(p0, p1, p2, sumCorners(arguments.normalSumGradient, vertices));
    float3 gradient0 = p0.d;
    float3 gradient1 = p1.d;
    float3 gradient2 = p2.d;
    if (isTextured(arguments)) {
        var q0 = diffPair(p0.p);
        var q1 = diffPair(p1.p);
        var q2 = diffPair(p2.p);
        bwd_diff(getFaceTangent)(q0, q1, q2, loadUv(arguments, triangle * 3), loadUv(arguments, triangle * 3 + 1), loadUv(arguments, triangle * 3 + 2),
                                 sumCorners(arguments.tangentSumGradient, vertices));
        gradient0 += q0.d;
        gradient1 += q1.d;
        gradient2 += q2.d;
    }
    addVector(arguments.shadingPositionGradient, vertices.x, gradient0);
    addVector(arguments.shadingPositionGradient, vertices.y, gradient1);
    addVector(arguments.shadingPositionGradient, vertices.z, gradient2);
}

float3 getLaplacePosition(Arguments arguments, uint vertex) {
    const float3 position = loadVector(arguments.positions, vertex);
    if (arguments.relativeLaplace == 0)
        return position;
    return position - loadVector(arguments.anchors, vertex);
}

//! laplace_regularizer_const of nvdiffrec: the sum of the edge vectors of the incident triangles of each vertex.
void accumulateLaplace(Arguments arguments, uint triangle) {
    const uint3 vertices = getTriangle(arguments, triangle);
    const float3 u0 = getLaplacePosition(arguments, vertices.x);
    const float3 u1 = getLaplacePosition(arguments, vertices.y);
    const float3 u2 = getLaplacePosition(arguments, vertices.z);
    addVector(arguments.laplaceTerms, vertices.x, u1 + u2 - 2.0 * u0);
    addVector(arguments.laplaceTerms, vertices.y, u0 + u2 - 2.0 * u1);
    addVector(arguments.laplaceTerms, vertices.z, u0 + u1 - 2.0 * u2);
}

//! The gradient of the weighted sum of the squared terms, each divided by twice the incident triangle count.
float3 getLaplaceTermGradient(Arguments arguments, uint vertex) {
    const float norm = arguments.laplaceNorms[vertex];
    return 2.0 * arguments.weights.laplace * loadAtomicVector(arguments.laplaceTerms, vertex) / (norm * norm);
}

void laplaceBackward(Arguments arguments, uint triangle) {
    const uint3 vertices = getTriangle(arguments, triangle);
    const float3 g0 = getLaplaceTermGradient(arguments, vertices.x);
    const float3 g1 = getLaplaceTermGradient(arguments, vertices.y);
    const float3 g2 = getLaplaceTermGradient(arguments, vertices.z);
    addVector(arguments.shadingPositionGradient, vertices.x, g1 + g2 - 2.0 * g0);
    addVector(arguments.shadingPositionGradient, vertices.y, g0 + g2 - 2.0 * g1);
    addVector(arguments.shadingPositionGradient, vertices.z, g0 + g1 - 2.0 * g2);
}

void gatherVertex(Arguments arguments, uint index) {
    if (index < arguments.vertexCount * vertexChannels)
        arguments.vertexMaterialGradient[index] = atomicLoad(arguments.vertexMaterialAccumulator + index);
    if (index >= arguments.vertexCount)
        return;
    const AtomicPtr<float> clip = arguments.clipGradient + index * 4;
    const float4 clipGradient = float4(atomicLoad(clip), atomicLoad(clip + 1), atomicLoad(clip + 2), atomicLoad(clip + 3));
    var position = diffPair(loadVector(arguments.positions, index));
    bwd_diff(project)(position, arguments.projection, clipGradient);
    storeVector(arguments.positionGradient, index, position.d + loadAtomicVector(arguments.shadingPositionGradient, index));
}

void gatherTexel(Arguments arguments, uint index) {
    if (index < arguments.textureWidth * arguments.textureHeight * texelChannels)
        arguments.texelGradient[index] = atomicLoad(arguments.texelAccumulator + index);
}

//! The clamps of nvdiffrec after every step: kd with its alpha in [0, 1], ks in [(0, minimum roughness, 0), 1], the normal map in [(-1, -1, 0), 1].
void clampMaterial(Arguments arguments, uint index) {
    const float textureLower[texelChannels] = {0.0, 0.0, 0.0, 0.0, 0.0, arguments.minimumRoughness, 0.0, -1.0, -1.0, 0.0};
    const float vertexLower[vertexChannels] = {0.0, 0.0, 0.0, 0.0, arguments.minimumRoughness, 0.0};
    if (isTextured(arguments)) {
        if (index >= arguments.textureWidth * arguments.textureHeight)
            return;
        [ForceUnroll] for (uint channel = 0; channel < texelChannels; ++channel) arguments.texels[index * texelChannels + channel] =
            clamp(arguments.texels[index * texelChannels + channel], textureLower[channel], 1.0);
        return;
    }
    if (index >= arguments.vertexCount)
        return;
    [ForceUnroll] for (uint channel = 0; channel < vertexChannels; ++channel) arguments.vertexMaterials[index * vertexChannels + channel] =
        clamp(arguments.vertexMaterials[index * vertexChannels + channel], vertexLower[channel], 1.0);
}
