file(GLOB_RECURSE noorray_sources CONFIGURE_DEPENDS *.cpp)
if(PLATFORM_WEB)
    list(FILTER noorray_sources EXCLUDE REGEX "Desktop\\.cpp$")
else()
    list(FILTER noorray_sources EXCLUDE REGEX "Web\\.cpp$")
endif()
if(NOORRHI_BACKEND STREQUAL "WebGpu")
    list(FILTER noorray_sources EXCLUDE REGEX "Spirv\\.cpp$")
else()
    list(FILTER noorray_sources EXCLUDE REGEX "Wgsl\\.cpp$")
endif()
if(NOORRAY_GAUSSIAN_TRACING)
    list(FILTER noorray_sources EXCLUDE REGEX "/Gpu/GaussianAccelerationStructureDisabled\\.cpp$")
else()
    list(FILTER noorray_sources EXCLUDE REGEX "/Gpu/GaussianAccelerationStructure\\.cpp$")
endif()

noorray_add_shaders(NoorRayShaders RAY_QUERIES
    KERNELS
        Advance
        BinPaths
        BuildSamples
        Generate
        Regenerate
        BinEmission
        Finish
        Accumulate
        DenoisePrepare
        DenoiseGather
        DenoiseClear
        DenoiseComposite
        ToneMapVertex
        ToneMapFragment
        ReadImage
        WriteImage
        StillMean
        PackImage
        Extend:hasGaussians,hasVolumes,hasAlphaTest,staticGeometry
        LightMedium:hasGaussians,hasVolumes,hasAlphaTest,litGaussians,staticGeometry
        Shadow:hasGaussians,hasVolumes,hasAlphaTest,litGaussians,staticGeometry
        ShadeMedium:hasGaussians,hasVolumes,litGaussians
        ShadeSurface:hasDispersion,hasAlphaTest,hasSubsurface
        RestirBegin
        RestirResolve
        RestirExtend:hasGaussians,hasVolumes,hasAlphaTest,staticGeometry
        RestirShadeSurface:hasAlphaTest,hasSubsurface
        RestirDirectLight:hasSubsurface
        RestirShadow:hasGaussians,hasVolumes,hasAlphaTest,litGaussians,staticGeometry
        RestirShiftConnect:hasVolumes
        RestirShiftShadow:hasGaussians,hasAlphaTest,litGaussians,staticGeometry
        RestirShiftReconnect
        RestirShiftFinish
        RestirSpatial
        RestirTemporal
        DirectLight:hasDispersion,hasSubsurface
        SelectDirectLight
        SelectEmission
        ShadeSubsurface:hasAlphaTest,staticGeometry
        ShadeRaster:hasAlphaTest
        EvaluateMaterials
        EvaluateFixedMaterials
        AlphaGraph
        VisibilityVertex
        VisibilityFragment
        SolidPreview
        ResetSplats
        ProjectSplats
        PrepareSplatSort
        CountSplatDigits
        ReduceSplatHistogram
        ScanSplatPartials
        DownsweepSplatHistogram
        ScatterSplatDigits
        SplatVertex
        SplatFragment
        RadianceCacheResolve
        DisplaceVertices
        DisplaceGraph
        DisplaceFaceNormals
        DisplaceVertexNormals
        DisplaceScatter
        BakeGraph
        AverageLightBake
        EnvironmentCells
        EnvironmentPyramid
        EncodeBc7
        PrepareTexels
        BuildBricks
    INCLUDES "${PROJECT_SOURCE_DIR}/external/SHARC/include")

add_library(NoorRay STATIC ${noorray_sources} $<TARGET_OBJECTS:NoorRayShaders>)
add_library(NoorRay::NoorRay ALIAS NoorRay)
target_compile_definitions(NoorRay PRIVATE NOORRAY_WEBGPU=$<STREQUAL:${NOORRHI_BACKEND},WebGpu> NOORRAY_SPECTRAL=$<BOOL:${NOORRAY_SPECTRAL}>)
add_dependencies(NoorRay NoorRayShaders)
noorray_code_options(NoorRay)
target_compile_features(NoorRay PUBLIC cxx_std_23)
#! WebGPU has no border colour, so a Clip texture samples the edge texel there.
target_compile_definitions(NoorRay PRIVATE NOORRAY_SAMPLER_BORDER=$<IF:$<STREQUAL:${NOORRHI_BACKEND},WebGpu>,0,1>)
target_include_directories(NoorRay PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_include_directories(NoorRay PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/NoorRayShaders")
target_link_libraries(NoorRay PUBLIC NoorRHI::NoorRHI PRIVATE stb wuffs tinygltf tinyobjloader tinyexr tinyvdbio)
target_precompile_headers(NoorRay PRIVATE <algorithm> <cstdint> <expected> <memory> <span> <string> <string_view> <vector>)
