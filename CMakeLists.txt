cmake_minimum_required(VERSION 3.26)

project(nrmsd_short_align LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)

option(NRMSD_ENABLE_IPO "Enable interprocedural optimization" OFF)
set(
    NRMSD_OPTIMIZATION_LEVEL
    ""
    CACHE STRING
    "Override the compiler optimization level (0, 1, 2, 3, s, or fast)"
)
set_property(
    CACHE NRMSD_OPTIMIZATION_LEVEL
    PROPERTY STRINGS "" 0 1 2 3 s fast
)

set(Python_FIND_STRATEGY LOCATION)
set(Python_FIND_VIRTUALENV FIRST)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

set(CMAKE_FIND_PACKAGE_PREFER_CONFIG TRUE)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

message(STATUS "Python executable: ${Python_EXECUTABLE}")

set(NRMSD_NATIVE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/nrmsd_short_align/_native_src")

if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(NRMSD_CCACHE_EXECUTABLE ccache)
    if(NRMSD_CCACHE_EXECUTABLE)
        set(CMAKE_CXX_COMPILER_LAUNCHER "${NRMSD_CCACHE_EXECUTABLE}")
    endif()
endif()

if(NRMSD_ENABLE_IPO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT NRMSD_IPO_SUPPORTED OUTPUT NRMSD_IPO_ERROR)
    if(NOT NRMSD_IPO_SUPPORTED)
        message(FATAL_ERROR "IPO is not supported: ${NRMSD_IPO_ERROR}")
    endif()
endif()

function(nrmsd_configure_target target_name)
    target_compile_features("${target_name}" PRIVATE cxx_std_20)
    set_target_properties(
        "${target_name}"
        PROPERTIES
            CXX_EXTENSIONS OFF
    )
    target_include_directories(
        "${target_name}"
        PRIVATE "${NRMSD_NATIVE_ROOT}"
    )
    target_link_libraries("${target_name}" PRIVATE OpenMP::OpenMP_CXX)
    set_property(
        TARGET "${target_name}"
        PROPERTY INTERPROCEDURAL_OPTIMIZATION "${NRMSD_ENABLE_IPO}"
    )

    if(NRMSD_OPTIMIZATION_LEVEL)
        if(NOT NRMSD_OPTIMIZATION_LEVEL MATCHES "^(0|1|2|3|s|fast)$")
            message(
                FATAL_ERROR
                "NRMSD_OPTIMIZATION_LEVEL must be 0, 1, 2, 3, s, or fast"
            )
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(
                "${target_name}"
                PRIVATE "-O${NRMSD_OPTIMIZATION_LEVEL}"
            )
        endif()
    endif()
endfunction()

function(nrmsd_add_module target_name python_module)
    string(REPLACE "." ";" module_parts "${python_module}")
    list(POP_BACK module_parts output_name)
    string(JOIN "/" install_directory ${module_parts})

    pybind11_add_module("${target_name}" MODULE NO_EXTRAS ${ARGN})
    set_target_properties(
        "${target_name}"
        PROPERTIES
            OUTPUT_NAME "${output_name}"
            LIBRARY_OUTPUT_DIRECTORY
                "${CMAKE_CURRENT_BINARY_DIR}/python/${install_directory}"
            RUNTIME_OUTPUT_DIRECTORY
                "${CMAKE_CURRENT_BINARY_DIR}/python/${install_directory}"
    )
    nrmsd_configure_target("${target_name}")
    install(
        TARGETS "${target_name}"
        LIBRARY DESTINATION "${install_directory}" COMPONENT python
        RUNTIME DESTINATION "${install_directory}" COMPONENT python
    )
endfunction()

nrmsd_add_module(
    nrmsd_native_rmsd
    nrmsd_short_align._native.rmsd
    nrmsd_short_align/_native_src/rmsd/core.cpp
    nrmsd_short_align/_native_src/rmsd/metric.cpp
    nrmsd_short_align/_native_src/rmsd/bindings.cpp
)
nrmsd_add_module(
    nrmsd_native_alignment_approximate
    nrmsd_short_align._native.alignment.approximate
    nrmsd_short_align/_native_src/alignment/approximate/core.cpp
    nrmsd_short_align/_native_src/alignment/approximate/correspondence_fit.cpp
    nrmsd_short_align/_native_src/alignment/approximate/correspondence_dp.cpp
    nrmsd_short_align/_native_src/alignment/approximate/gapless_correspondence.cpp
    nrmsd_short_align/_native_src/alignment/approximate/spectral/spectral_layout.cpp
    nrmsd_short_align/_native_src/alignment/approximate/spectral/spectral_token_bank.cpp
    nrmsd_short_align/_native_src/alignment/approximate/spectral/token_bank_io.cpp
    nrmsd_short_align/_native_src/alignment/approximate/spectral/spectral_pose.cpp
    nrmsd_short_align/_native_src/alignment/approximate/spectral/spectral_pose_ranking.cpp
    nrmsd_short_align/_native_src/alignment/approximate/spectral/spectral_support_pairs.cpp
    nrmsd_short_align/_native_src/alignment/approximate/spectral/spectral_pose_generation.cpp
    nrmsd_short_align/_native_src/alignment/approximate/refinement.cpp
    nrmsd_short_align/_native_src/alignment/approximate/multiscale_batch.cpp
    nrmsd_short_align/_native_src/alignment/approximate/common/batch_io.cpp
    nrmsd_short_align/_native_src/alignment/approximate/common/correspondence_fit.cpp
    nrmsd_short_align/_native_src/alignment/approximate/bindings.cpp
)

nrmsd_add_module(
    nrmsd_native_alignment_exact
    nrmsd_short_align._native.alignment.exact
    nrmsd_short_align/_native_src/alignment/exact/core.cpp
    nrmsd_short_align/_native_src/alignment/exact/gapless.cpp
    nrmsd_short_align/_native_src/alignment/exact/search_setup.cpp
    nrmsd_short_align/_native_src/alignment/exact/search_bounds.cpp
    nrmsd_short_align/_native_src/alignment/exact/search_relaxation.cpp
    nrmsd_short_align/_native_src/alignment/exact/search_traversal.cpp
    nrmsd_short_align/_native_src/alignment/exact/sampling.cpp
    nrmsd_short_align/_native_src/alignment/exact/common/identity_rmsd.cpp
    nrmsd_short_align/_native_src/alignment/exact/batch.cpp
    nrmsd_short_align/_native_src/alignment/exact/bindings.cpp
)


