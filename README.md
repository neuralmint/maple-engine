# maple-engine

Custom C++/CUDA inference engine for **Maple-Preview 20B-A1B** (native ternary MoE) tuned for
sm_61 (Pascal, GTX 10-series.) Has server TUI, SWA-safe host-RAM prompt caching, and an OpenAI-compatible
HTTP/SSE API.

**ALL REFERENCES ARE FOR THE 1060 6GB!!! DO NOT COMPARE AGAINST NON-1060 CARDS!!! RESULTS WILL VARY!!!**

## Results

Reference hardware: **GTX 1060 6 GB**, **i7-4790**, CUDA 12.9. Model variant: Q4 head.

I reached **220tok/s** on short ctx (look below), less on more. Context was in Q4.

### Decode throughput (`--router-f16`)

| context | active traffic / tok | 6L full FA | decode speed | ms / tok | eff. BW (% of 192 GB/s) |
|---|---:|---:|---:|---:|---:|
| **short (18)** | 384 MB | 0.060 ms | **222.7 tok/s** | 4.49 ms | 85.5 GB/s (**44.5%**) |
| **2,048** | 400 MB | 0.150 ms | **189.8 tok/s** | 5.27 ms | 75.9 GB/s (**39.5%**) |
| **16,384** | 448 MB | 0.863 ms | **166.9 tok/s** | 5.99 ms | 74.8 GB/s (**39.0%**) |
| **20,000** | 460 MB | ~1.05 ms | **164.4 tok/s** | 6.08 ms | 75.6 GB/s (**39.4%**) |
| **65,536** | 618 MB | 3.061 ms | **~130 tok/s** *(estimate)* | ~7.6 ms | 80.3 GB/s (**41.8%**) |

*(The `Q4_K` LM head alone hits **162.7 GB/s — 84.7%** of theoretical 192 GB/s peak; overall
decode efficiency is lower because `TQ1_0` base-3 unpack is ALU-bound on 10 Pascal SMs and 256-expert
routing scatters DRAM reads.)*

### Prefill throughput (`ubatch = 512`)

| prompt | time | prefill speed |
|---|---:|---:|
| `pp512` | 423.2 ms | **1,210 tok/s** |
| `pp2048` | 1,786.1 ms | **1,147 tok/s** |

## Architecture

- **Execution (`src/model.cpp`):** Direct async CUDA stream launches (no CUDA Graphs — avoids MoE
  graph regression), 7 fused kernels per decode layer. `token_embd` (`F16`, 593.5 MiB) stays in CPU
  RAM (~3 µs/tok PCIe copy) so weights + 64k hybrid `Q4_0` KV cache + scratch fit in **4.62 GiB VRAM**.
- **`sm_61` CUDA kernels (`kernels/`):**
  - `TQ1_0` decode & prefill: LUT-free inline-PTX `IADD3` SWAR base-3 unpack, aligned 108 B 2-block
    `__ldg` + `__funnelshift_r`, `__dp4a`, zero register spills.
  - LM head: direct-load coalesced `uint4` `__dp4a` (`Q4_K` or native `TQ1_0` for distilled heads).
  - Router: single-launch fused decode router (FP32 or `--router-f16`) with `__threadfence()` top-8.
- **Attention & Hybrid KV (`fa_bridge/`):**
  - 6 full-attention layers × 65,536 slots + 18 SWA-512 layers × 1,024-slot ring (**226.1 MiB** total).
  - Custom `sm_61` Split-K GQA-2 `__dp4a` decode FA (`n_kv > 1024`, **2.5×–3.9× faster** than
    upstream `ggml_cuda_flash_attn_ext`), subwarp-16 SWA-512 FA (`n_kv <= 1024`), and vendored
    `llama.cpp` `fattn-tile` for prefill.
- **Prompt caching & server (`src/engine.cpp`, `src/http_server.cpp`, `src/tui.cpp`):**
  - SWA-safe longest-prefix KV reuse + **2-slot Host-RAM KV snapshots** (~4 ms PCIe restore so
    background title/classifier calls don't evict long conversations).
  - Zero-dep OpenAI HTTP/SSE API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`),
    `<think>` → `reasoning_content` + `<tool_call>` → `tool_calls`, first-run wizard, and live TUI.

## Build

Requires CUDA toolkit (tested with CUDA 12.9 + `g++-14` host compiler), CMake ≥ 3.24, Ninja.

```bash
git clone --recursive <repo-url> maple-engine
cd maple-engine

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$(which nvcc)" \
  -DMAPLE_BUILD_TESTS=OFF

ninja -C build maple_engine
ln -sf "$PWD/build/maple_engine" ~/.local/bin/maple-engine
```

Download the model (`deepgrove/maple-preview-GGUF`, `maple-preview-TQ1_0-head-Q4_K.gguf`, 4.64 GiB)
and put it on an SSD (e.g., `~/models/maple-preview-TQ1_0-head-Q4_K.gguf`).

## Usage

### Interactive TUI server (first-run setup wizard)

```bash
maple-engine
```

On first run, `maple-engine` walks through model path, host/port, router precision, context length,
and sampling defaults, saves `~/.config/maple-engine/config.ini`, and opens the live TUI.
Hotkeys: `r` reset KV · `c` re-run setup · `q` quit.

### Headless server / CLI

```bash
# Plain stderr logs (no TUI)
maple-engine --serve --no-tui

# Explicit flags
maple-engine --model ~/models/maple-preview-TQ1_0-head-Q4_K.gguf \
  --router-f16 --serve --host 127.0.0.1 --port 8080

# One-shot ChatML CLI
maple-engine --model ~/models/maple-preview-TQ1_0-head-Q4_K.gguf \
  --router-f16 --chat --prompt "Write a fast C++ radix sort." --max-tokens 512

# Benchmark + VRAM report
maple-engine --model ~/models/maple-preview-TQ1_0-head-Q4_K.gguf \
  --router-f16 --print-memory --bench --max-tokens 128 --prompt "The capital of France is"
```

Works out of the box with **Aider**, **pi**, **omp**, **OpenCode**, and any OpenAI-compatible
client pointed at `http://127.0.0.1:8080/v1`.

## Vocab pruning & head-only QAT (`tools/head_qat/`)

See [tools/head_qat/README.md](tools/head_qat/README.md) for scripts to prune the 151,936 Qwen2
vocab (preserving English + Code + Japanese/CJK) and optionally distill the LM head to `TQ1_0` on
a single GPU.

## Caveats

- **Single-model, batch-1 engine:** Built specifically for Maple-Preview's architecture (24 layers,
  256 experts top-8, 3:1 SWA-512, partial NeoX RoPE, clamped SwiGLU-7).
- **Target architecture:** Tuned and measured on Pascal `sm_61` (GTX 1060 6 GB). Newer GPUs
  (`sm_75+`) should compile if `CMAKE_CUDA_ARCHITECTURES` is changed, but have not been tuned or
  benchmarked.
- **SWA boundary:** Matches `llama.cpp` standard SWA-512 (512 positions including current) rather
  than HF `fa3.py`'s 513-position boundary.

## License

MIT. Reuses vendored `ggml-cuda` FlashAttention tile kernels from
[deepgrove-ai/llama.cpp](https://github.com/deepgrove-ai/llama.cpp) (also MIT).
