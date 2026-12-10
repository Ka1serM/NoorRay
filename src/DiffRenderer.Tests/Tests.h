#pragma once

#include <expected>
#include <string>
#include <vector>

#include "DiffRenderer/Methods/Mesh/SurfaceMesh.h"
#include "DiffRenderer/Methods/Mesh/TextureAtlas.h"
#include "NoorRHI/NoorRHI.h"

namespace DiffRenderer::Tests {

using Result = std::expected<void, std::string>;

Result submit(NoorRHI::Device& device, NoorRHI::CommandList&& list);
Result check(const std::expected<void, NoorRHI::Error>& result);
//! kd with an opaque alpha, ks and a flat normal map in the texel values of the mesh rasterizer, baked from the vertex materials.
std::vector<float> bakeMeshMaterials(const DiffRenderer::Methods::SurfaceMesh& mesh, const DiffRenderer::Methods::TextureAtlas& atlas);
Result testLoss(NoorRHI::Device& device);
Result testScan(NoorRHI::Device& device);
Result testSort(NoorRHI::Device& device);
Result testAdam(NoorRHI::Device& device);
Result testComparison(NoorRHI::Device& device);
Result testMeshTexture(NoorRHI::Device& device);
Result testMeshGradients(NoorRHI::Device& device);
Result testSdfMethod(NoorRHI::Device& device);
Result testSdfGradients(NoorRHI::Device& device);
Result testSpz(NoorRHI::Device& device);
Result testRefinedSplatting(NoorRHI::Device& device);
Result testFasterSplatting(NoorRHI::Device& device);
Result testPathTracing(NoorRHI::Device& device);
Result testDirectVolume(NoorRHI::Device& device);
Result testPathTracedMesh(NoorRHI::Device& device);
Result testSparseVoxels(NoorRHI::Device& device);
#ifdef NOORRAY_GAUSSIAN_TRACING
Result testGaussianTracing(NoorRHI::Device& device);
Result testGaussianMethod(NoorRHI::Device& device);
#endif

}
