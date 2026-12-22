cmake_minimum_required(VERSION 3.24)

# Use CMake's standard CUDA compiler discovery (honours CUDACXX and nvcc on
# PATH); callers may still override with -DCMAKE_CUDA_COMPILER=... .
if(NOT DEFINED CMAKE_CUDA_COMPILER AND DEFINED ENV{CUDACXX} AND NOT "$ENV{CUDACXX}" STREQUAL "")
    set(CMAKE_CUDA_COMPILER "$ENV{CUDACXX}" CACHE FILEPATH "CUDA compiler")
endif()
# Newer CUDA nvcc releases reject the system GCC 16 host compiler; prefer the
# installed GCC 14 for nvcc's host pass when the system GCC is newer than 14
# and the caller did not choose a host compiler explicitly.
if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND EXISTS "/usr/bin/g++-14")
    find_program(MAPLE_SYSTEM_GXX NAMES g++)
    if(MAPLE_SYSTEM_GXX)
        execute_process(COMMAND ${MAPLE_SYSTEM_GXX} -dumpversion
            OUTPUT_VARIABLE MAPLE_SYSTEM_GCC_VERSION
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(MAPLE_SYSTEM_GCC_VERSION VERSION_GREATER 14)
            set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++-14" CACHE FILEPATH "CUDA host compiler")
        endif()
    endif()
endif()

project(maple_engine LANGUAGES CXX CUDA)

# Must be set after project() enables CUDA: compiler detection otherwise
# populates CMAKE_CUDA_ARCHITECTURES with its own default before this point.
set(CMAKE_CUDA_ARCHITECTURES 61 CACHE STRING "GTX 1060 sm_61 only" FORCE)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(CUDAToolkit REQUIRED)

include(${CMAKE_SOURCE_DIR}/cmake/MapleCudaFlags.cmake)

# ---- vendored ggml-cuda with sm_61 FA kernels (third_party/, never edited) ----
set(BUILD_SHARED_LIBS            OFF CACHE BOOL "" FORCE)
set(GGML_CUDA                    ON  CACHE BOOL "" FORCE)
set(GGML_CUDA_FA                 ON  CACHE BOOL "" FORCE)
set(GGML_CUDA_FA_ALL_QUANTS      OFF CACHE BOOL "" FORCE)  # Q4_0/Q4_0 vec+tile are always instantiated
set(GGML_CUDA_GRAPHS             OFF CACHE BOOL "" FORCE)  # no CUDA Graphs anywhere
set(GGML_CUDA_NO_VMM             ON  CACHE BOOL "" FORCE)  # ggml_cuda_pool_leg (cudaMalloc/free)
set(GGML_CUDA_NCCL               OFF CACHE BOOL "" FORCE)
set(GGML_CUDA_FORCE_MMQ          OFF CACHE BOOL "" FORCE)
set(GGML_CUDA_FORCE_CUBLAS       OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE                  OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE                  OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP                  OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS             OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES          OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/llama.cpp/ggml EXCLUDE_FROM_ALL)

# ---- FlashAttention bridge: one extra source file inside ggml-cuda ----
if(EXISTS ${CMAKE_SOURCE_DIR}/fa_bridge/maple_fa_bridge.cu)
    target_sources(ggml-cuda PRIVATE ${CMAKE_SOURCE_DIR}/fa_bridge/maple_fa_bridge.cu)
else()
    message(WARNING "fa_bridge/maple_fa_bridge.cu not found; ggml-cuda built without the Maple FA bridge")
endif()
# ggml's own include/ directory must precede src/ so that upstream includes of
# "gguf.h" (ggml-impl.h) resolve to ggml/include/gguf.h, not maple's src/gguf.h.
target_include_directories(ggml-cuda PRIVATE
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/fa_bridge
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/src/ggml-cuda)

# ---- maple kernels (CUDA, sm_61 SASS/PTX) ----
set(MAPLE_KERNEL_SOURCES
    kernels/norm.cu
    kernels/tq1_gemv.cu
    kernels/tq1_gemm.cu
    kernels/q4k_gemv.cu
    kernels/router.cu
    kernels/moe_decode.cu
    kernels/moe_prefill.cu
    kernels/attn_post.cu
    kernels/mask.cu)
set(MAPLE_KERNEL_SOURCES_PRESENT)
foreach(src ${MAPLE_KERNEL_SOURCES})
    if(EXISTS ${CMAKE_SOURCE_DIR}/${src})
        list(APPEND MAPLE_KERNEL_SOURCES_PRESENT ${src})
    endif()
endforeach()
if(MAPLE_KERNEL_SOURCES_PRESENT)
    add_library(maple_kernels STATIC ${MAPLE_KERNEL_SOURCES_PRESENT})
    target_include_directories(maple_kernels PUBLIC
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/kernels)
    maple_apply_cuda_flags(maple_kernels)
    target_link_libraries(maple_kernels PUBLIC CUDA::cudart)
else()
    message(WARNING "No kernel sources found under kernels/; creating an INTERFACE placeholder for maple_kernels")
    add_library(maple_kernels INTERFACE)
    target_include_directories(maple_kernels INTERFACE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/kernels)
    target_link_libraries(maple_kernels INTERFACE CUDA::cudart)
endif()

# ---- maple core + CLI ----
add_library(maple_core STATIC
    src/config.cpp
    src/gguf.cpp
    src/weights.cpp
    src/workspace.cpp
    src/kv_cache.cpp
    src/host_embed.cpp
    src/tokenizer.cpp
    src/sampler.cpp
    src/model.cpp
    src/engine.cpp
    src/chat_template.cpp
    src/http_server.cpp
    src/tui.cpp)
target_include_directories(maple_core PUBLIC
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/kernels)
target_compile_options(maple_core PRIVATE -O3 -Wall -Wextra -Wpedantic)
target_link_libraries(maple_core PUBLIC maple_kernels ggml-cuda ggml CUDA::cudart)

add_executable(maple_engine src/main.cpp)
target_link_libraries(maple_engine PRIVATE maple_core)

option(MAPLE_BUILD_TESTS "Build maple-engine tests" ON)
if(MAPLE_BUILD_TESTS)
    include(CTest)
    enable_testing()
    if(EXISTS ${CMAKE_SOURCE_DIR}/tests/CMakeLists.txt)
        add_subdirectory(tests)   # tests/CMakeLists.txt is owned by E
    else()
        message(STATUS "tests/CMakeLists.txt not found; skipping tests subdirectory")
    endif()
endif()
