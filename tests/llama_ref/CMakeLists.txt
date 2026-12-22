# Standalone llama.cpp reference harness for logit verification (§11.2).
#
# Builds its own copy of the pinned third_party/llama.cpp with CUDA for
# sm_61. It never shares targets with the engine build so llama/ggml graph
# code is not linked into maple_engine.
cmake_minimum_required(VERSION 3.24)
# Use CMake's standard CUDA compiler discovery (honours CUDACXX and nvcc on
# PATH); callers may still override with -DCMAKE_CUDA_COMPILER=... .
if(NOT DEFINED CMAKE_CUDA_COMPILER AND DEFINED ENV{CUDACXX} AND NOT "$ENV{CUDACXX}" STREQUAL "")
    set(CMAKE_CUDA_COMPILER "$ENV{CUDACXX}" CACHE FILEPATH "CUDA compiler")
endif()
# Newer CUDA nvcc releases reject the system GCC 16 host compiler; prefer GCC 14
# when the system GCC is newer than 14 and the caller did not choose a host
# compiler explicitly.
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
project(maple_llama_ref LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Must be forced after project() enables CUDA: compiler detection otherwise
# populates CMAKE_CUDA_ARCHITECTURES with its own default first.
set(CMAKE_CUDA_ARCHITECTURES 61 CACHE STRING "GTX 1060 sm_61 only" FORCE)
if(NOT DEFINED CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

get_filename_component(MAPLE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(MAPLE_MODEL_FILE
    "${MAPLE_ROOT}/models/maple-preview-TQ1_0-head-Q4_K.gguf"
    CACHE FILEPATH "Maple GGUF model for the reference dump tool")

# ---- llama.cpp / ggml configuration (must precede add_subdirectory) -------
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(LLAMA_FATAL_WARNINGS OFF CACHE BOOL "" FORCE)

set(GGML_CUDA ON CACHE BOOL "" FORCE)
set(GGML_CUDA_FA ON CACHE BOOL "" FORCE)
set(GGML_CUDA_FA_ALL_QUANTS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA_GRAPHS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA_NO_VMM ON CACHE BOOL "" FORCE)
set(GGML_CUDA_NCCL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)

add_subdirectory("${MAPLE_ROOT}/third_party/llama.cpp" "${CMAKE_BINARY_DIR}/llama.cpp")

add_executable(llama_ref_dump llama_ref_dump.cpp)
target_compile_features(llama_ref_dump PRIVATE cxx_std_17)
target_compile_options(llama_ref_dump PRIVATE -O3 -Wall -Wextra)
target_compile_definitions(llama_ref_dump PRIVATE
    MAPLE_MODEL_PATH="${MAPLE_MODEL_FILE}")
target_link_libraries(llama_ref_dump PRIVATE llama)
