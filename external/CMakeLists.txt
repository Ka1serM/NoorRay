#! Third-party projects compile without warnings: they are not ours to fix.
set(no_warnings -w)
function(add_external_subdirectory source)
    get_directory_property(options COMPILE_OPTIONS)
    add_compile_options(${no_warnings})
    add_subdirectory(${source} ${ARGN} EXCLUDE_FROM_ALL SYSTEM)
    set_directory_properties(PROPERTIES COMPILE_OPTIONS "${options}")
endfunction()

#! NoorRHI is RmlKit's, so that the app and the builds without it compile one copy.
set(submodules RmlKit RmlKit/external/NoorRHI stb tinyexr tinygltf tinyobjloader tinyvdbio wuffs xatlas)
if(NOORRAY_BUILD_RECONSTRUCTION AND PLATFORM_WINDOWS)
    list(APPEND submodules zlib)
endif()
foreach(submodule ${submodules})
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${submodule}/.git")
        message(FATAL_ERROR "external/${submodule} is missing. Run: git submodule update --init --recursive")
    endif()
endforeach()

#! The app shares the NoorRHI of RmlKit; a build without the app adds it alone.
if(NOT TARGET NoorRHI::NoorRHI)
    add_subdirectory(RmlKit/external/NoorRHI NoorRHI EXCLUDE_FROM_ALL)
endif()

#! OpenDLSS-RR is a plain Vulkan library: it borrows the device of NoorRHI and records into its command buffers.
if(NOORRAY_OPENDLSS_RR)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/OpenDLSS-RR/.git")
        message(FATAL_ERROR "external/OpenDLSS-RR is missing. Run: git submodule update --init --recursive")
    endif()
    set(SLANGC "${NOORRHI_SLANGC}")
    add_external_subdirectory(OpenDLSS-RR)
endif()

add_library(stb INTERFACE)
target_include_directories(stb SYSTEM INTERFACE stb)

#! Wuffs decodes PNG several times faster than stb_image.
add_library(wuffs STATIC wuffs/release/c/wuffs-v0.4.c)
target_include_directories(wuffs SYSTEM INTERFACE wuffs/release/c)
target_compile_definitions(wuffs PRIVATE WUFFS_IMPLEMENTATION)
target_compile_definitions(wuffs PUBLIC WUFFS_CONFIG__MODULES WUFFS_CONFIG__MODULE__BASE WUFFS_CONFIG__MODULE__ADLER32 WUFFS_CONFIG__MODULE__CRC32
                           WUFFS_CONFIG__MODULE__DEFLATE WUFFS_CONFIG__MODULE__ZLIB WUFFS_CONFIG__MODULE__PNG)
target_compile_options(wuffs PRIVATE ${no_warnings})

add_library(tinygltf INTERFACE)
target_include_directories(tinygltf SYSTEM INTERFACE tinygltf)
target_compile_definitions(tinygltf INTERFACE TINYGLTF_NOEXCEPTION JSON_NOEXCEPTION TINYGLTF_NO_STB_IMAGE TINYGLTF_NO_STB_IMAGE_WRITE TINYGLTF_NO_INCLUDE_STB_IMAGE TINYGLTF_NO_INCLUDE_STB_IMAGE_WRITE)

add_library(tinyobjloader INTERFACE)
target_include_directories(tinyobjloader SYSTEM INTERFACE tinyobjloader)

add_library(tinyexr STATIC tinyexr/tinyexr.cc tinyexr/deps/miniz/miniz.c)
target_include_directories(tinyexr SYSTEM PUBLIC tinyexr tinyexr/deps/miniz)
target_compile_definitions(tinyexr PUBLIC TINYEXR_USE_MINIZ=1 TINYEXR_USE_THREAD=1)
target_compile_options(tinyexr PRIVATE ${no_warnings})

#! TinyVDB reads OpenVDB files with its own LZ4 for Blosc; its zip goes through the miniz that tinyexr compiles.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tinyvdb_io.c" "#define TINYVDB_IO_IMPLEMENTATION\n#include \"tinyvdb_io.h\"\n")
add_library(tinyvdbio STATIC "${CMAKE_CURRENT_BINARY_DIR}/tinyvdb_io.c" tinyvdbio/src/lz4.c)
target_include_directories(tinyvdbio SYSTEM PUBLIC tinyvdbio/src)
target_link_libraries(tinyvdbio PRIVATE tinyexr)
target_compile_options(tinyvdbio PRIVATE ${no_warnings})

add_library(xatlas STATIC xatlas/source/xatlas/xatlas.cpp)
target_include_directories(xatlas SYSTEM PUBLIC xatlas/source/xatlas)
target_compile_options(xatlas PRIVATE ${no_warnings})

#! llvm-mingw has no zlib, so Windows compiles the submodule; Linux links the zlib of the system, which the COLMAP bridge of the plugin loads too.
if(NOORRAY_BUILD_RECONSTRUCTION AND PLATFORM_WINDOWS)
    add_library(zlib STATIC zlib/adler32.c zlib/compress.c zlib/crc32.c zlib/deflate.c zlib/gzclose.c zlib/gzlib.c zlib/gzread.c zlib/gzwrite.c zlib/infback.c
                zlib/inffast.c zlib/inflate.c zlib/inftrees.c zlib/trees.c zlib/uncompr.c zlib/zutil.c)
    target_include_directories(zlib SYSTEM PUBLIC zlib)
    target_compile_options(zlib PRIVATE ${no_warnings})
    add_library(ZLIB::ZLIB ALIAS zlib)
elseif(NOORRAY_BUILD_RECONSTRUCTION)
    find_package(ZLIB REQUIRED GLOBAL)
endif()

#! Blender's permissive sky sources stay unmodified; Compat/BlenderSky replaces their two GPL headers.
add_library(blendersky STATIC BlenderSky/source/sky_single_scattering.cpp BlenderSky/source/sky_multiple_scattering.cpp BlenderSky/source/sky_hosek.cpp)
target_include_directories(blendersky SYSTEM PUBLIC BlenderSky/include Compat/BlenderSky)
target_compile_features(blendersky PRIVATE cxx_std_20)
target_compile_options(blendersky PRIVATE ${no_warnings})
