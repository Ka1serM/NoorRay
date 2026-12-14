include_guard(GLOBAL)

#! The bit order is the order of NoorRay::Render::LinkConstant.
set(NOORRAY_LINK_CONSTANTS hasGaussians hasVolumes hasDispersion hasAlphaTest litGaussians hasSubsurface staticGeometry CACHE INTERNAL "")
cmake_path(SET NOORRAY_SHADER_DIR NORMALIZE "${CMAKE_CURRENT_LIST_DIR}/../src/NoorRay/Shaders")
#! NoorRayShaderConfig.h gives the build options to the shader preprocessor; slangc depfiles rebuild the shaders when it changes.
set(NOORRAY_SHADER_CONFIG_DIR "${CMAKE_BINARY_DIR}/NoorRayShaderConfig" CACHE INTERNAL "")

#! KERNELS takes Name:constant,constant items: Entries/Name.slang has the [shader] wrappers of one entry point called name, and each subset of the constants gets a specialization of the one compiled kernel.
function(noorray_add_shaders target)
    cmake_parse_arguments(PARSE_ARGV 1 shaders "RAY_QUERIES" "" "KERNELS;SOURCES;INCLUDES")
    if(shaders_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "noorray_add_shaders: unknown arguments ${shaders_UNPARSED_ARGUMENTS}")
    endif()
    list(LENGTH NOORRAY_LINK_CONSTANTS constant_count)
    math(EXPR mask_count "1 << ${constant_count}")
    math(EXPR last_mask "${mask_count} - 1")
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/${target}Entries")
    set(sources ${shaders_SOURCES})
    set(includes "")
    set(tables "")
    set(names "")
    foreach(kernel IN LISTS shaders_KERNELS)
        string(REGEX REPLACE ":.*" "" name "${kernel}")
        list(APPEND names "${name}")
    endforeach()
    foreach(kernel IN LISTS shaders_KERNELS)
        string(REPLACE ":" ";" parts "${kernel}")
        list(GET parts 0 name)
        set(constants "")
        list(LENGTH parts part_count)
        if(part_count GREATER 1)
            list(GET parts 1 constants)
            string(REPLACE "," ";" constants "${constants}")
        endif()
        if(NOT NOORRAY_GAUSSIAN_TRACING)
            list(REMOVE_ITEM constants hasGaussians litGaussians)
        endif()
        #! restirMode: a ReSTIR PT kernel always streams into the reservoirs, a kernel with a ReSTIR twin never does, any other one asks the frame.
        set(restir_mode 2)
        if(name MATCHES "^Restir")
            set(restir_mode 1)
        elseif("Restir${name}" IN_LIST names)
            set(restir_mode 0)
        endif()
        set(entry "${NOORRAY_SHADER_DIR}/Entries/${name}.slang")
        if(NOT EXISTS "${entry}")
            message(FATAL_ERROR "noorray_add_shaders: ${entry} does not exist")
        endif()
        #! The kernel copies the entry text, because noorrhi_add_shaders finds the ray tracing stages in the text of a source.
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${entry}")
        file(READ "${entry}" entry_text)
        set(used 0)
        foreach(constant IN LISTS constants)
            list(FIND NOORRAY_LINK_CONSTANTS "${constant}" bit)
            if(bit LESS 0)
                message(FATAL_ERROR "noorray_add_shaders: ${name} uses the unknown link constant ${constant}")
            endif()
            math(EXPR used "${used} | (1 << ${bit})")
        endforeach()
        string(SUBSTRING "${name}" 0 1 first)
        string(TOLOWER "${first}" first)
        string(SUBSTRING "${name}" 1 -1 rest)
        set(function "${first}${rest}")
        #! The kernel compiles once: each used constant is a specialization constant, with its bit as the id, that the pipeline sets when it opens; the others fold away as false.
        set(content "")
        set(index 0)
        foreach(constant IN LISTS NOORRAY_LINK_CONSTANTS)
            math(EXPR bit "(${used} >> ${index}) & 1")
            if(bit)
                string(APPEND content "[vk::constant_id(${index})] const bool ${constant}Switch = false;\nexport static const bool ${constant} = ${constant}Switch;\n")
            else()
                string(APPEND content "export static const bool ${constant} = false;\n")
            endif()
            math(EXPR index "${index} + 1")
        endforeach()
        string(APPEND content "export static const uint restirMode = ${restir_mode};\n#line 1 \"${entry}\"\n${entry_text}")
        set(kernel_source "${generated}/${name}Kernel.slang")
        file(CONFIGURE OUTPUT "${kernel_source}" CONTENT "${content}" @ONLY)
        list(APPEND sources "${kernel_source}")
        string(APPEND includes "#include \"${name}Kernel.slang.h\"\n")
        set(pointers "")
        set(specializations "")
        foreach(mask RANGE ${last_mask})
            math(EXPR variant "${mask} & ${used}")
            if(variant EQUAL 0)
                string(APPEND pointers "&${name}Kernel::${function}, ")
            else()
                string(APPEND pointers "&${name}Kernel::${function}S${variant}, ")
            endif()
            if(mask EQUAL variant AND variant GREATER 0)
                list(APPEND specializations ${variant})
            endif()
        endforeach()
        noorrhi_specialize_shader("${kernel_source}" ${specializations})
        string(REGEX REPLACE ", $" "" pointers "${pointers}")
        string(APPEND tables "inline constexpr std::uint32_t ${function}Constants = ${used};\n")
        string(APPEND tables "inline const std::array<const NoorRHI::Shader*, ${mask_count}> ${function}{${pointers}};\n")
    endforeach()

    set(options "")
    if(shaders_RAY_QUERIES)
        list(APPEND options RAY_QUERIES)
    endif()
    set(spectral 0)
    if(NOORRAY_SPECTRAL)
        set(spectral 1)
    endif()
    file(CONFIGURE OUTPUT "${NOORRAY_SHADER_CONFIG_DIR}/NoorRayShaderConfig.h" CONTENT "\
//! Generated by noorray_add_shaders from the build options.
#pragma once

#define NOORRAY_SPECTRAL @spectral@
" @ONLY)
    noorrhi_add_shaders(${target} ${options} ${sources} INCLUDES "${NOORRAY_SHADER_DIR}" "${PROJECT_SOURCE_DIR}/src" "${NOORRAY_SHADER_CONFIG_DIR}" ${shaders_INCLUDES})
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${target}/${target}Variants.h" CONTENT "\
//! Generated by noorray_add_shaders: each table is indexed by the link constant mask.
#pragma once

#include <array>
#include <cstdint>

#include \"NoorRHI/Pipelines/Pipeline.h\"
${includes}
namespace NoorRay::Shaders {

${tables}
}
" @ONLY)
endfunction()

