# maple-engine verification suite and benchmark harness.
# Owned by Agent E: everything in tests/ is test-only and never linked into
# maple_engine itself.

set(MAPLE_TESTS_DIR  "${CMAKE_CURRENT_SOURCE_DIR}")
set(MAPLE_ROOT_DIR   "${CMAKE_SOURCE_DIR}")
set(MAPLE_MODEL_FILE "${MAPLE_ROOT_DIR}/models/maple-preview-TQ1_0-head-Q4_K.gguf")

# Independent scalar CPU reference shared by all tests / benchmarks.
add_library(maple_ref STATIC
    ${MAPLE_TESTS_DIR}/ref_cpu.cpp
)
target_include_directories(maple_ref PUBLIC ${MAPLE_TESTS_DIR})
target_compile_features(maple_ref PUBLIC cxx_std_17)
target_compile_options(maple_ref PRIVATE -O3 -Wall -Wextra -Wpedantic)
target_link_libraries(maple_ref PUBLIC CUDA::cudart)

function(maple_test_setup target)
    target_include_directories(${target} PRIVATE
        ${MAPLE_TESTS_DIR}
        ${MAPLE_ROOT_DIR}
        ${MAPLE_ROOT_DIR}/src
        ${MAPLE_ROOT_DIR}/kernels
        ${MAPLE_ROOT_DIR}/fa_bridge
        ${MAPLE_ROOT_DIR}/third_party/llama.cpp/ggml/include
        ${MAPLE_ROOT_DIR}/third_party/llama.cpp/ggml/src
    )
    target_compile_definitions(${target} PRIVATE
        MAPLE_SOURCE_DIR="${MAPLE_ROOT_DIR}"
        MAPLE_GGUF_PATH="${MAPLE_MODEL_FILE}"
        MAPLE_MODEL_PATH="${MAPLE_MODEL_FILE}"
    )
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra>"
    )
    maple_apply_cuda_flags(${target})
endfunction()

# ---------------------------------------------------------------------------
# L0: manifest / format tests (no GPU required)
# ---------------------------------------------------------------------------
add_executable(test_manifest test_manifest.cpp)
target_link_libraries(test_manifest PRIVATE maple_core maple_ref)
maple_test_setup(test_manifest)
add_test(NAME test_manifest COMMAND test_manifest)
set_tests_properties(test_manifest PROPERTIES LABELS "L0;manifest" TIMEOUT 180)

add_executable(test_quant test_quant.cpp)
target_link_libraries(test_quant PRIVATE maple_ref ggml)
maple_test_setup(test_quant)
add_test(NAME test_quant COMMAND test_quant)
set_tests_properties(test_quant PROPERTIES LABELS "L0;quant" TIMEOUT 240)

# ---------------------------------------------------------------------------
# L1: kernel tests against the scalar reference
# ---------------------------------------------------------------------------
add_executable(test_dense_kernels test_dense_kernels.cu)
target_link_libraries(test_dense_kernels PRIVATE maple_kernels maple_ref CUDA::cudart)
maple_test_setup(test_dense_kernels)
add_test(NAME test_dense_kernels COMMAND test_dense_kernels)
set_tests_properties(test_dense_kernels PROPERTIES LABELS "L1;dense" TIMEOUT 900)

add_executable(test_router_moe test_router_moe.cu)
target_link_libraries(test_router_moe PRIVATE maple_kernels maple_ref CUDA::cudart)
maple_test_setup(test_router_moe)
add_test(NAME test_router_moe COMMAND test_router_moe)
set_tests_properties(test_router_moe PROPERTIES LABELS "L1;router;moe" TIMEOUT 1500)

add_executable(test_attention test_attention.cu)
target_link_libraries(test_attention PRIVATE
    maple_core maple_kernels ggml-cuda ggml maple_ref CUDA::cudart)
maple_test_setup(test_attention)
add_test(NAME test_attention COMMAND test_attention)
set_tests_properties(test_attention PROPERTIES LABELS "L1;attention" TIMEOUT 2400)

# ---------------------------------------------------------------------------
# L2: model integration (requires the GGUF and the 6 GiB GPU)
# ---------------------------------------------------------------------------
add_executable(test_model_integration test_model_integration.cpp)
target_link_libraries(test_model_integration PRIVATE maple_core maple_ref)
maple_test_setup(test_model_integration)
add_test(NAME test_model_integration COMMAND test_model_integration)
set_tests_properties(test_model_integration PROPERTIES LABELS "L2;integration" TIMEOUT 3600)

# ---------------------------------------------------------------------------
# Benchmarks (built with the suite, not registered as CTest tests)
# ---------------------------------------------------------------------------
add_executable(bench_kernels bench_kernels.cu)
target_link_libraries(bench_kernels PRIVATE
    maple_core maple_kernels ggml-cuda ggml maple_ref CUDA::cudart)
maple_test_setup(bench_kernels)

add_executable(bench_model bench_model.cpp)
target_link_libraries(bench_model PRIVATE maple_core maple_ref)
maple_test_setup(bench_model)
