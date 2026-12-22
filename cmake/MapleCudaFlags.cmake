# Shared nvcc flags for maple-owned CUDA targets (sm_61 only; no --use_fast_math).
# Kept in one place so kernel and test targets use identical code-generation flags.

set(MAPLE_CUDA_COMPILE_OPTIONS
    -O3
    --generate-line-info
    -Xptxas=-warn-spills)

function(maple_apply_cuda_flags target)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${MAPLE_CUDA_COMPILE_OPTIONS}>)
endfunction()
