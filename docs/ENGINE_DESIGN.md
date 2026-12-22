# maple-engine — Architectural Design

Custom C++/CUDA inference engine for **Maple-Preview 20B-A1B** on
**NVIDIA GTX 1060 6 GB (Pascal sm_61, 10 SMs, 192 GB/s, 6144 MiB total,
≈5276 MiB free)**, targeting **64k tokens of context with a Q4_0 KV cache**.

Status: design specification only. No engine source exists yet.
Authoritative inputs used for this document:

- `models/config.json`, `docs/ref/modeling_maple.py`
- `third_party/llama.cpp` at `7e30f3adb34b444c3527f94c3343612d71b47d0d`
  (`src/models/maple.cpp`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`,
  `ggml/src/ggml-cuda/fattn*.{cu,cuh}`, `ggml/src/ggml-cuda/CMakeLists.txt`)
- `models/maple-preview-TQ1_0-head-Q4_K.gguf` (GGUF v3, 291 tensors, 4.64 GiB)

---

## 1. Executive summary and non-negotiable decisions

| Decision | Specification |
|---|---|
| Execution model | Batch 1, one CUDA stream, direct asynchronous kernel launches. **No CUDA Graphs** (`GGML_CUDA_GRAPHS=OFF`, no capture in the engine). |
| Decode launches | 7 logical engine launches per layer, plus 2 mask launches per token and the embedding H2D copy. FA-bridge-internal stages are counted separately. |
| Prefill | Chunked prefill with `ubatch <= 512`, FA tile kernel for `n_tokens >= 3`, batched TQ1_0 dense GEMM, grouped-by-expert MoE. |
| Body weights | GGUF TQ1_0 (**type id 34 in this fork**, 54 bytes / 256 weights), read directly in GGUF layout; no repacking. |
| LM head | Q4_K, 151,936 × 2048, 166.922 MiB, custom sm_61 `__dp4a` GEMV. |
| Router | 256 × 2048 × 24 layers, FP32 by default (48.0 MiB). Optional FP16-storage / FP32-accumulation (24.0 MiB; −24 MiB VRAM and −24 MiB/token traffic at short context = −6.20 % traffic, up to +6.61 % speed if bandwidth-bound). Format fixed at load time. |
| Activations | F32 residual stream, RMSNorm and attention. GEMV/GEMM inputs are quantized per 32 values to `ActQ8` (`float d; int32 sum; int8 x[32]`, 40 B) for `__dp4a`. |
| KV cache | Q4_0 binary-compatible with llama.cpp (`block_q4_0`, 18 B / 32 values). **Hybrid**: 6 full-attention layers × 65,536 slots + 18 sliding layers × 1,024-slot ring. Total **226.125 MiB** (naive all-layer 64k = 864 MiB). |
| Attention | Reused llama.cpp sm_61 kernels via a thin bridge (`fa_bridge/`) compiled into the vendored `ggml-cuda` target; no upstream edits. FA vec for decode (`n_tokens <= 2`), FA tile for prefill. |
| Embedding | `token_embd` (F16, 593.5 MiB) stays on CPU RAM; one 4,096-byte row is copied per token through a pinned staging buffer. |
| VRAM | Engine-owned static budget **4644.66 MiB** at 64k (incl. 4 MiB attn_out + 128 MiB FA F16 K/V scratch), ≈475 MiB under 5.0 GiB before context/allocator slack, ≈631 MiB under 5276 MiB free. |
| Model semantics | 24 layers, hidden 2048, 16 Q heads / 4 KV heads / head_dim 128, vocab 151,936, 256 experts top-8, expert FFN 512. Full attention (no RoPE) on layers 3, 7, 11, 15, 19, 23 (0-based); sliding-window 512 with partial RoPE (64/128 dims) elsewhere. Q/K RMSNorm (weight 128, eps 1e-6) before RoPE, scale 1/sqrt(128), SwiGLU clamp 7, softmax+top-8+renormalize. |
| Correctness bar | Token-identical greedy output and logits within documented tolerances vs the vendored llama.cpp build on the same GGUF for prompts up to 64k. |

### 1.1 Why the hybrid KV cache is mandatory

At 64k context the naive design (all 24 layers cached as Q4_0 at 65,536
slots) needs `24 × 36 MiB = 864 MiB` of KV. Adding weights (4153.95 MiB)
and the prefill scratch (264.58 MiB) gives **5282.53 MiB**, which already
exceeds the ≈5276 MiB free VRAM before the CUDA context, allocator slack
and FA scratch reservation. It cannot fit, and it breaks the 5.0 GiB cap
by more than 158 MiB even before context overhead.

The model alternates 3 sliding-window layers with 1 full layer. Sliding
layers (window = 512) never attend further than 511 positions back, so
they need only a ring of `512 (window) + 512 (max prefill chunk) = 1024`
slots → 0.5625 MiB per layer. Only the 6 full layers need 65,536 slots →
36 MiB per layer. Hybrid KV = `6 × 36 + 18 × 0.5625 = 226.125 MiB`,
saving **637.875 MiB** and bringing the engine-owned total to
**4644.66 MiB** — inside both the 5.0 GiB target and physical VRAM with
≈475 MiB (5.0 GiB) / ≈631 MiB (free) headroom before context slack.
The ring is exact, not approximate: a 1024-slot ring holds all 511
history keys plus a full 512-token chunk simultaneously without aliasing
(proof in §4.2).

### 1.2 Traffic picture (decode, short context)

Measured bytes that must cross HBM per generated token (weights only, no
activations):

| Component | MiB/token | Share |
|---|---:|---:|
| LM head Q4_K (151,936 × 2048) | 166.922 | **43.1 %** |
| Dense attention TQ1_0, 24 layers (Q+K+V+O = 2.109 MiB/layer) | 50.625 | 13.1 % |
| Active experts, 24 layers × top-8 × 3 matrices (0.6328 MiB/expert) | 121.500 | 31.4 % |
| Router, 24 layers × 2.0 MiB (FP32) | 48.000 | 12.4 % |
| **Total short-context weight traffic** | **387.047** | 100 % |

At 64k the 6 full layers add 216 MiB of Q4_0 KV reads and sliding layers
add 10.125 MiB → **613.17 MiB/token**. With the optional FP16 router the
short-context total drops to 363.05 MiB (−6.20 % traffic, up to +6.61 % speed if
bandwidth-bound). Full roofline table in
§6.4.

At a realistic 144 GB/s effective bandwidth (75 % of 192 GB/s peak), the
bandwidth-only ceiling is ≈2.84 ms/token at context 0 (≈352 tok/s) and
≈4.47 ms/token at 64k (≈224 tok/s). These are upper bounds only: the
TQ1_0 ternary unpack is ALU-heavy on 10 SMs, and 64k FA compute adds
≈3.5 GFLOP/token. Targets for v1 are ≥120 tok/s at short context and
≥60 tok/s at 64k, with measured kernels reported against roofline.

---

## 2. Model specification and GGUF manifest

### 2.1 Hyperparameters (validated from GGUF metadata and config.json)

| Field | Value |
|---|---|
| `n_layer` / `n_embd` | 24 / 2048 |
| `n_head` / `n_head_kv` / `head_dim` | 16 / 4 / 128 (GQA ratio 4) |
| `n_ff` (dense, unused) / `n_ff_exp` | 4096 / 512 |
| `n_expert` / `n_expert_used` | 256 / 8, no shared experts |
| `vocab_size` | 151,936 |
| RMS eps | 1e-6 (all norms: attn, ffn, Q, K, final) |
| Attention scale | `1/sqrt(128)` |
| Sliding window | 512, `layer_types[i] == "sliding_attention"` except i ∈ {3,7,11,15,19,23} (`full_attention`) |
| RoPE | θ = 10000, `n_rot = 64` partial, **sliding layers only**, GPT-NeoX / `rotate_half` half-split pairing: pairs `(j, j+32)`, `j ∈ [0,32)`, angle `pos · 10000^(-2j/64)`; dims `[64,128)` pass through. Full layers have no RoPE (`nope_on_global_attention = true`) |
| Clamp | SwiGLU clamp c = 7.0 for every layer (GGUF `maple.swiglu_clamp_exp[24]`, all 7.0) |
| Router | softmax over 256 FP32 logits → top-8 (descending, ties → lower expert id) → renormalize selected weights to sum 1 (`norm_topk_prob = true`) |
| Context | `max_position_embeddings = 131072`; engine target 65,536 |
| Tokenizer | GPT-2 BPE (`tokenizer.ggml.model = gpt2`, `pre = qwen2`), 151,936 tokens, 151,387 merges, BOS=EOS handling per metadata (`add_bos_token = false`, bos 151643, eos 151645) |

Exact per-layer semantics (matches `third_party/llama.cpp/src/models/maple.cpp`):

```
x0 = x
h  = rmsnorm(x, attn_norm[l], eps)                  # F32
qkv = [Q(h) | K(h) | V(h)]                          # TQ1_0 GEMV, no bias
q = rmsnorm_per_head(Q, q_norm[l])                  # over 128 dims, shared weight
k = rmsnorm_per_head(K, k_norm[l])
if sliding(l):  q, k = rope_partial_rotate_half(q, k, pos, 64, theta=10000)  # pairs (j, j+32)
else:           no rope
attn = flash_attn(q, k_cache, v_cache, mask[l], scale=1/sqrt(128))
x1 = x0 + O(attn)                                   # TQ1_0 GEMV
u  = rmsnorm(x1, ffn_norm[l], eps)
w  = softmax_top8_renorm(u @ router[l]^T)           # FP32 (or FP16-stored/FP32-accum)
act_e = actq8( w_e * ( clamp(silu(gate_e(u)), max=7) * clamp(up_e(u), -7, 7) ) )
x2 = x1 + sum_{e in top8} down_e(act_e)             # TQ1_0 expert GEMV
x  = x2
logits = rmsnorm(x, output_norm, eps) @ head^T      # Q4_K GEMV, final token only
```

Full-attention layers keep `v` unchanged and skip Q/K RoPE entirely;
sliding layers apply RoPE only to dims `[0, 64)` and leave `[64, 128)` as
the unrotated pass-through.

### 2.2 GGUF tensor manifest (exact, from the file)

GGUF v3, 291 tensors, 40 KV pairs, data aligned to 32 B. Shapes are
`ne` as stored (ne0 fastest, i.e. **row-major `[out][in]` weight matrices**
with `in` contiguous). Quant types present: 168 TQ1_0, 121 F32, 1 Q4_K,
1 F16.

| Tensor (per layer unless noted) | ne | Type | Bytes (each) | MiB each | Total MiB |
|---|---|---|---:|---:|---:|
| `token_embd.weight` | [2048, 151936] | F16 | 622,329,856 | 593.500 | 593.500 (CPU) |
| `output.weight` | [2048, 151936] | Q4_K | 175,030,272 | 166.922 | 166.922 |
| `output_norm.weight` | [2048] | F32 | 8,192 | 0.008 | 0.008 |
| `blk.l.attn_norm.weight` | [2048] | F32 | 8,192 | 0.0078 | 0.188 |
| `blk.l.ffn_norm.weight` | [2048] | F32 | 8,192 | 0.0078 | 0.188 |
| `blk.l.attn_q_norm.weight` | [128] | F32 | 512 | 0.0005 | 0.012 |
| `blk.l.attn_k_norm.weight` | [128] | F32 | 512 | 0.0005 | 0.012 |
| `blk.l.attn_q.weight` | [2048, 2048] | TQ1_0 | 884,736 | 0.84375 | 20.250 |
| `blk.l.attn_k.weight` | [2048, 512] | TQ1_0 | 221,184 | 0.21094 | 5.0625 |
| `blk.l.attn_v.weight` | [2048, 512] | TQ1_0 | 221,184 | 0.21094 | 5.0625 |
| `blk.l.attn_output.weight` | [2048, 2048] | TQ1_0 | 884,736 | 0.84375 | 20.250 |
| `blk.l.ffn_gate_inp.weight` | [2048, 256] | F32 | 2,097,152 | 2.000 | 48.000 |
| `blk.l.ffn_gate_exps.weight` | [2048, 512, 256] | TQ1_0 | 56,623,104 | 54.000 | 1296.000 |
| `blk.l.ffn_up_exps.weight` | [2048, 512, 256] | TQ1_0 | 56,623,104 | 54.000 | 1296.000 |
| `blk.l.ffn_down_exps.weight` | [512, 2048, 256] | TQ1_0 | 56,623,104 | 54.000 | 1296.000 |

Derived totals:

- Per layer weights: `2.109375 (attn) + 0.016602 (norms) + 2.0 (router) + 162.0 (experts) = 166.125977 MiB`.
- 24 layers: `3987.023438 MiB`; GPU weights incl. head and final norm:
  **4153.953125 MiB = 4,355,735,552 bytes**.
- Expert layout in memory: expert `e` of `ffn_gate_exps` / `ffn_up_exps`
  is `[512][2048]` TQ1_0 (row = 2048 weights = 8 blocks = 432 B); expert
  `e` of `ffn_down_exps` is `[2048][512]` (row = 2 blocks = 108 B). Each
  expert slice is contiguous, so per-expert pointers are just
  `base + e * 56,623,104`.

> Note: `scripts/inspect_gguf.py` has a stale type table that labels type
> id 34 as MXFP4. In this llama.cpp fork `GGML_TYPE_TQ1_0 = 34`, and the
> 54-byte block size confirms it. Fix the script or ignore its type name.

### 2.3 Quant block layouts used by the engine

```cpp
// Q4_0 (KV cache), 18 bytes / 32 values
struct block_q4_0 { uint16_t d; uint8_t qs[16]; };   // d = fp16; qs[j] low nibble = x[j], high nibble = x[j+16]
// Exact llama.cpp quantize_row_q4_0_ref convention (engine must match):
//   find v with max |v|;  if that v < 0 -> max = v (signed);  d = max / -8.0f;  id = 1/d
//   q_i = min(15, (int8_t)(x_i * id + 8.5f))   (0..15, stored as nibble)
//   dequant: value_i = d * (q_i - 8)            (matches ggml-cuda dequantize_q4_0: (q - 8) * d)

// TQ1_0, 54 bytes / 256 values, ternary {-d, 0, +d}, 1.6875 bpw
struct block_tq1_0 { uint8_t qs[48]; uint8_t qh[4]; uint16_t d; };
// d = fp16 (max abs of the 256 values)
// qs[0..31]:  byte m holds 5 base-3 digits for elements m + 32*n, n=0..4 (MSB = n=0)
// qs[32..47]: byte m holds 5 base-3 digits for elements 160 + m + 16*n, n=0..4 (MSB = n=0)
// qh[0..3]:   byte j holds 4 base-3 digits for elements 240 + j + 4*m, m=0..3, MSB = m=0
// digit xi in {0,1,2} maps to trit (xi - 1) * d;  stored byte q = ceil(code * 256 / 243)

// Q4_K, 144 bytes / 256 values (LM head only)
struct block_q4_K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
// 8 groups of 32 values.  For group j: sc = get_scale_min_k4(j).d (6-bit), m = .m (6-bit)
// w[32j + i] = d * sc_j * q_i - dmin * m_j, q_i in 0..15
// qs layout: for each 64-weight pair (32 bytes), low nibble = first 32 weights, high nibble = next 32.
// get_scale_min_k4(j):
//   j<4: sc = scales[j] & 63;             m = scales[j+4] & 63
//   j>=4: sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)
//         m  = (scales[j+4] >> 4)  | ((scales[j]   >> 6) << 4)
```

Both the engine and llama.cpp must produce identical Q4_0 KV blocks so the
FA kernels can read engine-written cache directly and reference dumps can
be compared.

---

## 3. Memory analysis and static VRAM budget

All numbers are binary MiB (1 MiB = 1,048,576 B). GPU: 6144 MiB total,
≈5276 MiB reported free by the user (already after the desktop/driver
baseline, before the engine's own CUDA context). Target cap: **5120 MiB
(5.0 GiB)** engine-owned.

### 3.1 Weight residency (GPU)

Everything except `token_embd.weight` is uploaded once into a single
device arena at load:

| Item | MiB |
|---|---:|
| LM head `output.weight` (Q4_K, 151,936 × 2048) | 166.921875 |
| 24 layers × 166.125977 | 3987.023438 |
| `output_norm.weight` | 0.007813 |
| **GPU weights total** | **4153.953125** |

- `token_embd.weight` (F16, 151,936 × 2048 = 622,329,856 B = **593.5 MiB**)
  stays in host RAM (mmap of the GGUF file, or an anonymous copy on systems
  where the page cache must not be evicted). A 4 KiB pinned staging buffer
  holds one row; `cudaMemcpyAsync` (pinned→device) copies 4,096 B per token.
  The GGUF mmap is dropped/replaced by nothing after upload so the model file
  pages for GPU tensors are not pinned in host memory (only the embedding
  pages are faulted in, on demand).
- Load order: mmap GGUF → allocate arena → for each tensor (head first, then
  layers) `cudaMemcpy` from the mmap into VRAM (optionally a small async
  pipeline with 4 staging chunks). Peak host overhead ≈ page cache only.
- Norm weights (F32) and the router are kept in the arena in their native
  dtypes. Router FP16-storage variant: upload kernel converts F32 → F16
  (round-to-nearest) while accumulating in FP32 in the GEMV; saves 24 MiB
  when selected (`RouterFormat::F16_F32Accum`).

### 3.2 Hybrid KV cache

| Cache | Layers | Slots/layer | Bytes/slot (K+V) | Size/layer | Total |
|---|---:|---:|---:|---:|---:|
| Full attention | 6 (3,7,11,15,19,23) | 65,536 | 576 B (2 × 4 heads × 4 blocks × 18 B) | 36.000 MiB | **216.000 MiB** |
| Sliding ring | 18 | 1,024 | 576 B | 0.5625 MiB | **10.125 MiB** |
| **Hybrid KV total** | 24 | — | — | — | **226.125 MiB** |

Naive comparison: all 24 layers at 65,536 slots = 864 MiB. Hybrid saves
637.875 MiB and is the reason 64k fits (§1.1, §4).

### 3.3 Scratch arena (sized for `ubatch = 512`, 64k context)

Every buffer is allocated once at engine creation; decode and prefill only
reuse them, so there is no allocator fragmentation or dynamic growth.

| Buffer | Shape / dtype | MiB | Used by |
|---|---|---:|---|
| `hidden_a`, `hidden_b` | 2 × 512 × 2048 F32 | 8.000 | residual stream ping-pong (decode uses row 0 only) |
| `x_norm` | 512 × 2048 F32 | 4.000 | RMSNorm output fed to QKV / router |
| `qkv` | 512 × 3072 F32 | 6.000 | fused Q+K+V projection output |
| `q_f32` | 512 × 2048 F32 | 4.000 | Q after Q-RMSNorm+RoPE in FA layout `[T][16][128]` |
| `attn_out` | 512 × 16 × 128 F32 | 4.000 | FA output KQV; **must be immediately followed by `fa_extra`** (head of `fa_region`) |
| `x_q8` | 512 × 64 × 40 B | 1.250 | ActQ8 of normed input (attention dense GEMV and router GEMV) |
| `moe_act` | 4096 × 16 × 40 B | 2.500 | ActQ8 of 8 × 512 weighted SwiGLU activations per token |
| `expert_out` | 4096 × 2048 F32 | 32.000 | prefill grouped-down outputs (decode: 8 × 2048 F32 = 64 KiB) |
| `logits` | 151,936 F32 | 0.580 | LM head output (final token of a chunk / decode token) |
| MoE/sort metadata | counters, offsets, sorted slots, top-8 ids/weights | 0.250 | router → sort → grouped MoE |
| `mask_full` | 512 × 65,536 F16 | 64.000 | additive masks for the 6 full layers |
| `mask_sliding` | 512 × 1,024 F16 | 1.000 | additive masks for the 18 sliding layers |
| `fa_extra` | 2 × 4 × 128 × 65,536 F16 | 128.000 | FA tile F16 K/V conversion scratch; physically the continuation of `attn_out` in one 132 MiB contiguous `fa_region` (only used when `n_tokens >= 3`) |
| `fa_misc` | FA bridge pool high-water reserve | 8.000 | ggml_cuda_pool_alloc for KV_max / dst_tmp / dst_tmp_meta |
| engine state | accounting line for allocator round-up, debug counters and device glue (pinned host staging is host RAM, not VRAM) | 1.000 | engine glue |
| **Scratch total** | | **264.580** | |

Notes:

- `q_f32` doubles as FA's Q operand: memory `[T][16][128]` F32 matches the
  ggml FA Q descriptor `ne={128, T, 16, 1}`, `nb={4, 8192, 512, T*8192}`
  (see §5.4).
- `mask_full` and `mask_sliding` are each generated **once per token or
  prefill chunk** and shared by all layers of that type (same positions,
  same ring mapping).
- **FA buffer contiguity is mandatory**: upstream computes the F16 K/V
  scratch addresses as `dst->data + nbytes(dst)` padded to 128 B. The bridge
  therefore hands FA a `dst` whose `data` is `attn_out`, and requires
  `fa_extra` to follow it in the same allocation. `attn_out` + `fa_extra`
  form one 132 MiB contiguous `fa_region` (offset 0 = KQV output, then pad
  128 B, then F16 K, then F16 V; at `T=512`, K starts at +4 MiB and V at
  +68 MiB). At `T=1` (decode, vec kernel) no F16 scratch is touched.
- `expert_out` (32 MiB) and the F16 K/V part of `fa_region` are never live
  at the same time within a layer (attention and FFN are sequential on the
  stream). They are budgeted separately in v1 for clarity and debuggability;
  aliasing `expert_out` into `fa_extra` could save 32 MiB if more headroom
  is ever needed.
- `fa_misc`: the bridge's ggml pool allocates via `cudaMalloc`/`cudaFree`
  on demand (VMM pools are not used). Worst-case live pool at 512×64k is
  well under 1 MiB; 8 MiB is reserved headroom so the total stays static
  even with allocator granularity.

### 3.4 Static budget summary (64k Q4_0 context)

| Category | MiB |
|---|---:|
| GPU weights | 4153.953 |
| Hybrid KV cache | 226.125 |
| Scratch arena | 260.580 |
| **Engine-owned total** | **4644.658** |
| CUDA context, runtime, allocator slack (reserve, not allocated by engine) | ~150 |
| **Expected process total** | **~4795** |
| Cap headroom (5120 − engine-owned) | **475.342** |
| Cap headroom after 150 MiB context reserve | ~325 |
| Free-VRAM headroom (5276 − engine-owned) | **631.342** |
| Free-VRAM headroom after context reserve | ~481 |
| With router FP16-storage | **4620.658** (−24) |

Check-only reference: naive design = 4153.953 + 864 + 264.580 =
**5282.533 MiB**, which already exceeds 5276 MiB free VRAM and the 5 GiB
cap before any CUDA context.

### 3.5 Allocation policy

- One `cudaMalloc` for weights+dense KV (or three: weights, full KV,
  sliding KV) at engine init; one for the scratch arena. All sub-buffers
  are 256-byte aligned, offsets computed at init from `WorkspacePlan` and
  logged in the startup banner (`--print-memory`).
- `cudaMemGetInfo` is queried before allocation; engine refuses to start if
  free VRAM < required + 64 MiB, with an error listing the computed plan.
- No allocations, frees, maps, or stream creations occur on the decode or
  prefill path. The FA bridge context and pool live for the engine's
  lifetime.
- Host: mmap'd GGUF (read-only), pinned staging (4 KiB embedding + optional
  4 KiB logits D2H copy), tokenizer tables (~few MiB). Total host RSS
  target < 1.2 GiB excluding page cache.

---

## 4. Hybrid KV cache, ring scheme, and masking

### 4.1 Layer classification

From GGUF `maple.attention.sliding_window_pattern` (24 bools; `true` =
sliding), full layers are exactly `L_full = {3, 7, 11, 15, 19, 23}`
(0-based) and sliding layers are the other 18. The engine validates this
pattern at load and aborts otherwise. No layer uses full attention with
RoPE, and no sliding layer uses full RoPE.

### 4.2 Sliding-layer ring buffer

- Ring size `R = 1024` slots. Position `q` maps to slot `q & 1023`.
- Window is `W = 512`: query position `p` attends to keys `q ∈ [p-511, p]`
  (clamped to `q >= 0`).
- **Why 1024 is exact.** During a prefill chunk of `n <= 512` tokens at
  positions `[p0, p0+n-1]`, the whole chunk is written to the ring before
  the FA call. The live positions simultaneously required are
  `[p0-511, p0+n-1]`: `511 + n <= 1023` consecutive positions. Any set of
  ≤1024 consecutive integers maps injectively under `mod 1024`, so no live
  key is overwritten by another live key. Overwritten slots belonged to
  positions `p0-1024 .. p0-513`, all ≥512 positions older than the first
  query in the chunk, hence never attended to. With `R = 1024` and
  `n = 512` the utilizable span is 1023 of 1024 slots — no over-provision,
  no shortcut.
- **Aliasing is harmless because attention is order-invariant over keys.**
  Slots are in ring-rotated order, not chronological order; softmax over
  keys is permutation-invariant (the mask selects exactly the valid slot
  set, the other slots are masked to −inf). Numerical differences from
  summation order are within tolerance (§11).
- **Decode** at position `p`: query writes its own K/V to slot `p & 1023`
  (after the previous slot holder expired: it held position `p-1024`,
  which is outside the window), then FA reads 1024 slots with the mask
  valid iff `0 <= (p - s) mod 1024 <= 511` and `p - (p - s mod ...) >= 0`.
  Equivalently, with `d = (p - s) & 1023`: valid iff `d <= min(511, p)`.
- **Prefill chunk** `[p0, p0+n-1]`: query row `j` (position `p0+j`, 0≤j<n)
  has valid slot `s` iff `k = p0+j - d >= 0` and `d <= 511`, where `d =
  (p0+j - s) & 1023`. All `n` rows share the same ring state (written
  before FA), so one `[n][1024]` mask serves all 18 sliding layers.

Full layers use a conventional contiguous cache of 65,536 slots, position
`q` → slot `q`, causal mask `s <= p` (and `s <= 65535`).

### 4.3 KV tensor layout and descriptors

K and V are independent, slot-major buffers:

```
address(slot, head, block) = base + slot * 288 + head * 72 + block * 18      (bytes)
slot in [0, n_slots), head in [0,4), block in [0,4) of 32 values each
```

Effectively `[slot][4 heads][4 blocks × 18 B]` contiguous 288 B per slot
per K or V. This makes a token's K and V write one 288-byte contiguous
region per cache per layer (coalesced for both decode and prefill:
512 tokens → 147,456 B contiguous per layer).

ggml/FA descriptor for layer `l` (see §5.4 for why these exact `ne/nb`):

- K: `ne = {128, n_kv_runtime, 4, 1}`, `nb = {18, 288, 72, n_kv_runtime*288}`
- V: same `ne`, `nb`, `type = GGML_TYPE_Q4_0`, `data = cache layer base`
- `n_kv_runtime` is rounded up to a multiple of **256**
  (`FATTN_KQ_STRIDE = 256` in this llama.cpp fork): `n_kv_full =
  min(65536, max(256, ceil256(p+1)))`; `n_kv_sliding = min(1024,
  max(256, ceil256(p+1)))`. Unused slots in `[p+1, n_kv_runtime)` (and
  ring slots outside the window) are masked to −inf; their K/V payload can
  be stale or uninitialized as long as no NaN/Inf enters the QK dot and
  mask addition. The KV allocation is zero-initialized once at startup.

The ggml descriptor is constructed on the stack per FA call (no writes to
device memory); `nb[3]` must reflect the runtime `n_kv_runtime` (it is
unused for `ne[3] == 1`).

### 4.4 Additive masks

FA (`ggml_flash_attn_ext`) requires a **F16 mask, contiguous**, with
`mask->ne = {n_kv, n_tokens, 1, 1}`, so element `[t][s]` is at
`mask_ptr[t * n_kv + s]` (row-major rows of `n_kv` halfs; the kernel reads
`stride_mask = nb31/2 = n_kv`). Valid entries are `0.0h`; masked entries
are `−inf` (stored as `-65504.0h`, matching llama.cpp's `HALF_MAX_HALF`
convention; avoid actual IEEE −inf because the kernel initializes maxima
with `-HALF_MAX_HALF` and subtracts). Full layers dominate size: one mask
row = 65,536 × 2 B = 128 KiB; a 512-token prefill full mask = 64 MiB.

The bridge sets mask `nb = {2, n_kv*2, n_tokens*n_kv*2, same}` and
`data = mask_full (+ t*n_kv*2 per row start effectively; single base)`.
The row stride changes when `n_kv_runtime` changes, so the mask is
regenerated whenever `(p, n_tokens)` changes.

Mask generation kernels (one small launch each per token/chunk; both run
before the layer loop, since all 24 layers share the two masks):

```
fill_mask_full<<<ceil(n * n_kv / 256), 256>>>(
    mask_full, n, n_kv, p0, n_tokens)
  for each element (t, s): valid = (s <= p0 + t) && (s < p0 + n_tokens) && (s <= 65535)
  mask[t*n_kv + s] = valid ? 0 : -65504

fill_mask_sliding<<<ceil(n * 1024 / 256), 256>>>(
    mask_sliding, n, n_kv_slide, p0)
  for each (t, s): p = p0 + t; d = (p - s) & 1023;
      valid = (d <= 511) && (d <= p) && (s < n_kv_slide)
  mask[t*n_kv_slide + s] = valid ? 0 : -65504
```

- Decode (`n=1`): full mask fill writes `n_kv_full × 2 B` ≤ 128 KiB,
  sliding writes ≤ 2 KiB — negligible.
- Prefill (`n=512`): full mask fill writes ≤64 MiB once per chunk (≈0.35 ms
  at 180 GB/s), reused by all 6 full layers; sliding mask ≤1 MiB reused by
  all 18 sliding layers.
- The two fills are independent of each other and of the attention
  post-processing of the previous layer, so they can be launched at the
  start of the step (decode: before layer 0; prefill: before layer 0 of
  the chunk).
- Masks are not needed for the KV write path; they depend only on
  `p0`/`n_tokens`.

### 4.5 Position bookkeeping and limits

- The engine tracks `n_past` (next position to write). A prefill call of
  `n` tokens at `p0 = n_past` requires `n <= 512` and `n_past + n <=
  65536`; otherwise it returns an error (caller chunks automatically in
  `Engine::prefill`). After the call `n_past += n`.
- Decode at `pos = n_past` requires `n_past < 65536`; after it,
  `n_past += 1`.
- `Engine::reset()` sets `n_past = 0`; caches and masks need not be cleared
  because overwritten slots are always masked out and the writer always
  overwrites before reading.
- No KV eviction/defrag, no prefix sharing, no state rollback in v1
  (multi-turn chat re-prefills from scratch or continues the single
  stream).

---

## 5. FlashAttention bridge (`fa_bridge/`)

### 5.1 Approach and vendoring

llama.cpp's sm_61 FA path (vec kernel for decode, tile kernel for prefill,
Q4_0/Q4_0 instantiations, GQA optimization, F16 K/V conversion for tile)
is reused **verbatim** from the vendored tree at commit
`7e30f3adb34b444c3527f94c3343612d71b47d0d`. We do not copy or modify
upstream files.

Build integration (see §8.4): our top-level CMake builds `ggml` with CUDA
on, then adds one source file to the existing target:

```cmake
add_subdirectory(third_party/llama.cpp/ggml EXCLUDE_FROM_ALL)
target_sources(ggml-cuda PRIVATE ${CMAKE_SOURCE_DIR}/fa_bridge/maple_fa_bridge.cu)
target_include_directories(ggml-cuda PRIVATE ${CMAKE_SOURCE_DIR}/fa_bridge)
```

`fa_bridge/maple_fa_bridge.cu` is compiled with ggml-cuda's own compile
options/defines/arch flags and includes `common.cuh`, `fattn.cuh` from
`ggml/src/ggml-cuda/`. It implements the plain-C++ API declared in
`src/fa_bridge.h` (owned by the Attention agent, §8.1). The vendored
`ggml-cuda` build is configured with:

```
-DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF
-DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON
-DCMAKE_CUDA_ARCHITECTURES=61
```

- `GGML_CUDA_FA_ALL_QUANTS=OFF` still instantiates Q4_0/Q4_0 for both vec
  (D=64,128,256) and tile (DKQ=DV ∈ {64,128,256,...}); the extra formats
  are not needed.
- `GGML_CUDA_GRAPHS=OFF` removes graph capture code paths; the bridge
  never captures.
- `GGML_CUDA_NO_VMM=ON` makes the ggml pool use `ggml_cuda_pool_leg`
  (`cudaMalloc`/`cudaFree` with buffer reuse) instead of a large VMM
  reservation, keeping memory accounting explicit.
- `GGML_CUDA_NCCL=OFF` (not needed), `GGML_NATIVE=OFF`.

Compile-time cost: sm_61-only build of all ggml-cuda FA kernels is the
bulk of the third-party build; CI caches the `ggml-cuda` object tree.

### 5.2 Bridge runtime state

The bridge keeps one persistent `ggml_backend_cuda_context`:

```cpp
struct FaBridgeState {
    // constructed in fa_bridge/maple_fa_bridge.cu; opaque to engine code
    ggml_backend_cuda_context ctx{0};   // device 0
    cudaStream_t engine_stream = nullptr;
    bool initialized = false;
};
```

`fa_bridge_init(stream)`:

1. `ctx.device = 0; ctx.curr_stream_no = 0;`
2. `ctx.streams[0][0] = stream;` — the engine's one main stream. All FA
   work is enqueued there by `launch_fattn`, so ordering with engine
   kernels is plain stream order; no events/waits.
3. Warm up `ggml_cuda_info()` by calling `ggml_cuda_flash_attn_ext_supported(0, &probe_dst)`
   (or rely on the first call; both initialize the static device info with
   `cc = 610`, `nsm = 10`). `ggml_cuda_set_device(0)` is called by
   `ggml_cuda_flash_attn_ext` itself.
4. The bridge owns no CUDA stream. On shutdown the engine calls
   `fa_bridge_shutdown()` **before** destroying its stream: this does
   `cudaStreamSynchronize(stream)`, resets `ctx.pools[0][0].reset()` (frees
   pooled FA temporaries), and sets `ctx.streams[0][0] = nullptr` so
   `~ggml_backend_cuda_context()` does not `cudaStreamDestroy` the
   engine's stream.

Constraints: engine is single-threaded for inference; all GPU work is on
that one stream. No other ggml backend/graph/scheduler objects exist in
the process. The engine does not allocate from ggml buffers; all operands
are raw device pointers supplied by the workspace (the bridge only fills
stack-allocated `ggml_tensor` descriptors). The only hidden allocations
are the ggml pool temporaries inside `launch_fattn` (KV_max, dst_tmp,
dst_tmp_meta), bounded by the 8 MiB `fa_misc` budget line.

### 5.3 Public bridge API (`src/fa_bridge.h`)

```cpp
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace maple {

struct FaParams {
    // Q: memory [n_tokens][16][128] F32, descriptor ne={128,n_tokens,16,1}
    const float* q;                 // engine q_f32
    // K,V: layer cache base, layout [slot][4 heads][4 blocks x 18B], Q4_0
    const void*  k_cache;
    const void*  v_cache;
    int          n_kv;              // runtime KV length, multiple of 256
    // mask: F16 [n_tokens][n_kv] row-major, 0.0h valid / -65504.0h masked
    const uint16_t* mask;
    int          n_tokens;          // 1..512
    // output: attn_out F32 [n_tokens][16][128] at head of fa_region;
    // fa_region_bytes must cover nbytes(out) + padding + F16 K + F16 V
    float*       out;
    size_t       fa_region_bytes;   // 132 MiB for worst case (512 tokens, 65536 KV)
    float        scale;             // 1/sqrt(128) = 0.08838834764831845f
};

struct FaLaunchInfo {
    int  kernel_kind;      // 0 = vec, 1 = tile (for logging/tests)
    bool used_f16_scratch; // true for tile
    size_t required_region_bytes; // computed from n_tokens, n_kv
};

class FaBridge {
public:
    static FaBridge* create(cudaStream_t stream, std::string* err);
    ~FaBridge();
    bool supported() const;
    // Computes required fa_region bytes for this call (asserts <= capacity).
    FaLaunchInfo plan(int n_tokens, int n_kv) const;
    // Enqueues the FA work on the engine stream. No host synchronization.
    bool run(const FaParams& p, std::string* err);
    void shutdown();
private:
    struct Impl; Impl* impl_;
};

} // namespace maple
```

`FaBridge::plan(n_tokens, n_kv)` returns `required_region_bytes` using the
same arithmetic as upstream `ggml_cuda_flash_attn_ext_get_f16_extra_data`:
aligned `n_tokens*8192` (KQV) + 128-aligned + `n_kv*1024` (F16 K) +
128-aligned + `n_kv*1024` (F16 V) when `n_tokens >= 3`; for `n_tokens <= 2`
(vec, Q4_0 K/V) only `n_tokens*8192` is needed.

### 5.4 Descriptor construction (exact)

On every `run()`, the bridge zero-initializes five stack `ggml_tensor`
structs and fills the fields read by `ggml_cuda_flash_attn_ext` and
`launch_fattn`. No `ggml_context` is required.

```cpp
// helper: contiguous/strided descriptor
static inline void set_tensor(ggml_tensor& t, ggml_type type, void* data,
                              const int64_t ne[4], const size_t nb[4]);

// Q (F32): memory [n_tokens][16][128]
Q.type = GGML_TYPE_F32; Q.data = (void*)p.q;
Q.ne = {128, n_tokens, 16, 1};
Q.nb = {4, 16*128*4 /*8192*/, 128*4 /*512*/, (size_t)n_tokens*8192};

// K and V (Q4_0): memory [slot][4 heads][4 blocks*18B]
K.type = V.type = GGML_TYPE_Q4_0;
K.data = (void*)p.k_cache;  V.data = (void*)p.v_cache;
K.ne = V.ne = {128, (int64_t)p.n_kv, 4, 1};
K.nb = V.nb = {18, 288, 72, (size_t)p.n_kv * 288};
K.view_src = V.view_src = nullptr;

// mask (F16 contiguous, [n_tokens][n_kv])
M.type = GGML_TYPE_F16; M.data = (void*)p.mask;
M.ne = {(int64_t)p.n_kv, n_tokens, 1, 1};
M.nb = {2, (size_t)p.n_kv*2, (size_t)n_tokens*p.n_kv*2, (size_t)n_tokens*p.n_kv*2};

// dst = KQV (F32): memory [n_tokens][16][128] at p.out
dst.type = GGML_TYPE_F32; dst.data = (void*)p.out;
dst.ne = {128, 16, n_tokens, 1};
dst.nb = {4, 512, 8192, (size_t)n_tokens*8192};
dst.op = GGML_OP_FLASH_ATTN_EXT;
dst.src[0] = &Q; dst.src[1] = &K; dst.src[2] = &V; dst.src[3] = &M; dst.src[4] = nullptr;
float op[3] = {p.scale, 0.0f /*max_bias*/, 0.0f /*logit_softcap*/};
memcpy(dst.op_params, op, sizeof(op));
((int32_t*)dst.op_params)[3] = GGML_PREC_F32;   // 10, as llama.cpp sets
```

Then check `ggml_cuda_flash_attn_ext_supported(0, &dst)` and the required
region bytes:

```
size_t kqv_bytes = (size_t)n_tokens * 16 * 128 * 4;          // = dst nbytes
size_t end = kqv_bytes;                                       // + p.out offset 0
if (n_tokens > 2) {                                           // tile: F16 K/V
    end = GGML_PAD(end, 128); size_t k_off = end;
    end += (size_t)n_kv * 4 * 128 * 2;                        // n_kv * 1024
    end = GGML_PAD(end, 128); size_t v_off = end;
    end += (size_t)n_kv * 4 * 128 * 2;
    // F16 K/V are written by upstream to out + k_off / out + v_off,
    // because dst->data == p.out and ggml_nbytes(&dst) == kqv_bytes.
}
if (end > p.fa_region_bytes) -> error;
```

and call

```cpp
ggml_cuda_flash_attn_ext(*ctx, &dst);
cudaError_t e = cudaGetLastError();   // checked (always, cheap host call)
```

Why these exact numbers:

- `launch_fattn` asserts `Q->nb[0] == ggml_element_size(Q)` (4), same for
  K/V (`ggml_element_size(Q4_0) == 18`), `KQV->type == F32`, mask type F16.
  Our `nb[0]` values satisfy those.
- `Q->ne[1] = n_tokens` drives vec/tile selection. With quantized K/V on
  Pascal (no tensor cores) `ggml_cuda_get_best_fattn_kernel` returns
  **VEC iff `n_tokens <= 2`**, else **TILE**; both require `n_kv % 256 == 0`
  (`can_use_vector_kernel` / padding invariant).
- `gqa_ratio = Q.ne[2] / K.ne[2] = 16 / 4 = 4`; mask is present and
  `max_bias == 0`, K/V `ne[1] % 256 == 0`, and Q/mask strides are multiples
  of 16 → `use_gqa_opt` is true (ncols2 = 4 for tile, and the vec kernel
  handles the 4× GQA ratio).
- `K.ne = {128, n_kv, 4, 1}`, `nb = {18, 288, 72, n_kv*288}` describes
  the cache physically as `[slot][head][block]`. It is not "contiguous"
  in ggml's sense (`nb[2] < nb[1]`), which is fine: vec reads through
  `nb11/nb12`; tile calls `ggml_get_to_fp16_nc_cuda(GGML_TYPE_Q4_0)` with
  strides `s01 = nb11/18 = 16`, `s02 = nb12/18 = 4`, `s03 = nb13/18 =
  n_kv*16` (all in 18-byte blocks). Both are supported by this fork
  (`convert.cu` instantiates Q4_0 for both `to_fp16` and `to_fp16_nc`).
- `dst.data = attn_out = fa_region + 0`; F16 scratch offsets are derived
  by upstream from `dst->data + ggml_nbytes(dst)`; hence the mandatory
  adjacency of `attn_out` and `fa_extra` (§3.3).
- `mask.ne[0] = n_kv` lets the kernel index mask as
  `mask[t * nb31/2 + s]` with `nb31 = n_kv*2`.

### 5.5 What executes inside `run()`

| Case | Internal launches (by upstream) | Scratch touched |
|---|---|---|
| Decode `n_tokens=1` | vec kernel (D=128, Q4_0/Q4_0) over `n_kv/128` KV blocks × 16 head-tiles; if `parallel_blocks > 1` (long KV or wave efficiency) one combine kernel writing final output from `dst_tmp`/`dst_tmp_meta` | none of `fa_extra`; pool temporaries only |
| Decode `n_tokens=2` | vec kernel, `cols_per_block=2` (+ optional combine) | none |
| Prefill `n_tokens>=3` | (1) `to_fp16_nc` for K, (2) `to_fp16_nc` for V (each one launch over all heads/slots into `fa_extra`), (3) tile kernel (`ncols1=16, ncols2=4`, stream-k across SMs), (4) optional fixup/combine kernel | F16 K/V in `fa_extra` (≤128 MiB) |

The engine counts only `FaBridge::run` as the "FA launch" in the 7-launch
schedule; profiling (`--profile`) reports the internal launches separately.
`dst_tmp`/`dst_tmp_meta` sizes are bounded by `parallel_blocks *
ggml_nelements(KQV)` = at most 8 × 64 KiB for decode, and for tile by
`blocks_num.x * ncols * (2 + 64)` floats — far below the 8 MiB `fa_misc`
reservation.

### 5.6 Numerical semantics

- FA computes softmax in FP32 with `scale = 1/sqrt(128)`, mask additive,
  `max_bias = 0`, no softcap, no sinks. Output is F32.
- For decode, Q is quantized internally to q8_1-style blocks by the vec
  kernel and K is read as Q4_0 blocks — identical arithmetic to
  llama.cpp decode, so engine outputs should track llama.cpp per-layer
  within ~1e-3 relative, and logits within the tolerances in §11.
- For prefill, Q4_0 K/V are first dequantized to F16 (rounding identical
  to llama.cpp's `to_fp16`), so prefill vs decode attention can differ
  slightly (as in llama.cpp itself). The engine's prefill and decode paths
  must both be validated against llama.cpp, and switching from prefill to
  decode at a chunk boundary must not cause a perplexity/token jump
  (test in §11).
- The FA bridge is deliberately **not** used for the reference tests; the
  test harness compares against a scalar FP32 attention reference and
  against llama.cpp logs.

---

## 6. Execution flow, launch schedules, and roofline

Notation: `n = n_tokens` (1 for decode, 1..512 for prefill), `p0 = n_past`,
`T_q = n`. All buffers/pointers from §3.3. All launches are on the single
engine stream; kernel names refer to §7.

### 6.1 Decode step (batch 1, position p = n_past)

Host:
1. Embedding: read F16 row `token_embd[token]` (4,096 B) from the host
   mmap and convert it to F32 into the pinned staging buffer (2,048
   half→float); `cudaMemcpyAsync(hidden_a, pinned, 8192, H2D, stream)`.
2. Two mask launches (before layer loop):
   - `fill_mask_full(mask_full, n=1, n_kv_full, p, ...)`
   - `fill_mask_sliding(mask_sliding, n=1, n_kv_slide, p, ...)`
   with `n_kv_full = min(65536, max(256, ceil256(p+1)))`,
   `n_kv_slide = min(1024, max(256, ceil256(p+1)))`.

Per layer `l = 0..23` (7 engine launches):

| # | Kernel | Grid × block | Reads | Writes |
|---|---|---|---|---|
| 1 | `k_rmsnorm_qkv_gemv_tq1` | 192 blocks × 128 (128 Q tiles, 32 K, 32 V; 16 rows each) | hidden row (4 KiB), attn_norm, W_q/W_k/W_v (2.109 MiB/layer) | `qkv` [3072] F32 |
| 2 | `k_attn_post` (n=1) | 1 block × 256 | `qkv`, q_norm, k_norm, `inv_freq`, pos p | `q_f32` [16][128]; K/V Q4_0 → cache slot `p` (full) or `p & 1023` (sliding) |
| 3 | `FaBridge::run` (vec) | upstream | `q_f32`, layer K/V cache, mask | `attn_out` [16][128] F32 |
| 4 | `k_o_gemv_residual` | 128 blocks × 128 | `attn_out` (8 KiB, via redundant smem ActQ8), W_o (0.844 MiB), `hidden_a` | `hidden_b` [2048] F32 |
| 5 | `k_router_fused` | 8 blocks × 256 | `hidden_b`, ffn_norm, router W (2.0 MiB or 1.0 MiB) | `x_q8` [64] ActQ8, `meta.router_logits[256]`, `meta.top8_ids[8]`, `meta.top8_w[8]` |
| 6 | `k_moe_gate_up_swiglu` | (16, 8) blocks × 256 | `x_q8`, top-8 ids/weights, gate/up weights for 8 experts (0.421875 MiB each) | `moe_act` [8][16] ActQ8 (5 KiB) |
| 7 | `k_moe_down_residual` | 128 blocks × 128 | `moe_act`, top-8 ids/weights, down weights (0.2109375 MiB each), `hidden_b` | `hidden_a` [2048] F32 (next residual) |

Details of the per-layer fusion boundaries:

- Kernel 1 recomputes RMSNorm + ActQ8 of the hidden row inside each block
  (in shared memory, 2,560 B `ActQ8[64]`), avoiding a separate norm launch
  and any grid-wide dependency. The hidden row is 8 KiB and stays in L2.
- Kernel 4 recomputes ActQ8 of `attn_out` (2,048 floats) inside each block
  (shared memory, 2,560 B) for the same reason.
- Kernel 5 is a single kernel with a **last-block-completion** pattern:
  blocks 0..7 each compute 32 router logits (dot over K=2048 with FP32 or
  FP16-stored/FP32-accum weights) and store them to
  `meta.router_logits[0..255]`, increment a device counter, and the block
  that observes count == 7
  (with `__threadfence()`) performs top-8 + softmax + renormalize + writes
  top-8 ids/weights, and resets the counter to 0 for the next layer/token.
  Block 0 also writes `x_q8` (normed input ActQ8) to workspace. No extra
  launch, no host sync.
- Kernel 6 uses top-8 ids/weights written by kernel 5 (stream order gives
  visibility). It fuses Gate+Up GEMV, clamp, SiLU, weight multiply, and
  per-32-group ActQ8 quantization → `moe_act`.
- Kernel 7 loops over the 8 experts per output row in registers, adds
  `hidden_b`, writes `hidden_a`.

After layer 23 (2 launches):

3. `k_output_norm_actq8` (1 block × 256 threads) computes
   `x_q8 = ActQ8(RMSNorm(hidden_a, output_norm))` (2,560 B). Then
   `k_lm_head_gemv_q4k` (9,496 blocks × 128 threads; §7.4) computes
   `logits[151936]`. The norm is deliberately a separate 1-block launch:
   fusing it into all 9,496 head blocks would add 76 MiB of L2 traffic and
   redundant norm work for no launch benefit at this scale.
4. Sampling on CPU: copy `logits` D2H (607,744 B) into pinned buffer
   (async copy + stream sync), then greedy/top-p/min-p/temperature sampler
   selects the next token on host. (v1 keeps sampling simple and exact:
   F32 logits on host; optional GPU argmax is a later optimization.)

Decode launch count per token: 1 H2D copy + 2 mask launches + 24×7 = 168
engine launches + 1 FA call per layer (24 FA calls, each 1-2 internal
launches) + 2 final launches. Total ≈ 172 host launches + FA internals,
which is ≈ 1–2 ms of CPU launch overhead worst case at ~5 µs/launch;
the design keeps all validation out of the hot path. (A future v2 can
trim mask fills or merge final norm; explicitly out of scope.)

### 6.2 Prefill chunk (n = T ≤ 512 tokens at p0 = n_past)

Host:
- Tokenize/accumulate tokens; gather `T` embedding rows on CPU (read T ×
  4,096 B F16 from the mmap, convert to F32) into the 4 MiB pinned staging
  buffer (T × 8,192 B) and enqueue one `cudaMemcpyAsync` into `hidden_a`
  (row-major [T][2048] F32).
- Launch `fill_mask_full(mask_full, T, n_kv_full, p0)` and
  `fill_mask_sliding(mask_sliding, T, n_kv_slide, p0)` with
  `n_kv_full = min(65536, max(256, ceil256(p0+T)))`, `n_kv_slide =
  min(1024, max(256, ceil256(p0+T)))`.

Per layer (12 engine launches + 1 FA call):

| # | Kernel | Grid × block | Notes |
|---|---|---|---|
| 1 | `k_rmsnorm_actq8` | T blocks × 256 | `hidden_a` → `x_norm` [T][2048] F32 and `x_q8` [T][64] ActQ8 |
| 2 | `k_tq1_gemm_qkv` | (ceil(3072/32)=96, ceil(T/16)) blocks × 256 | C[T][3072] = x_q8 × [W_q;W_k;W_v] → `qkv` |
| 3 | `k_attn_post` | T blocks × 256 | Q norm/partial RoPE → `q_f32`; K norm/partial RoPE + Q4_0 quant → KV slots `p0..p0+T-1` (or `&1023`); V → Q4_0 → KV slots |
| 4 | `FaBridge::run` (tile) | upstream: 2 × to_fp16_nc + tile (+ fixup) | `q_f32`, KV cache, masks → `attn_out` [T][16][128] |
| 5 | `k_actq8` | T blocks × 256 | `attn_out` → `x_q8` (reused buffer) |
| 6 | `k_tq1_gemm_o_residual` | (64, ceil(T/16)) blocks × 256 | C[T][2048] = x_q8 × W_o^T + `hidden_a` → `hidden_b` |
| 7 | `k_rmsnorm_actq8` | T blocks × 256 | `hidden_b` → `x_norm` + `x_q8` (reused) |
| 8 | `k_router_gemm_prefill` | (ceil(T/8), 8) blocks × 256 | router logits C[T][256] F32 written temporarily into dead `qkv` buffer (0.5 MiB); weights FP32 or FP16-stored/FP32-accum |
| 9 | `k_moe_plan_prefill` | 1 block × 256 | reads logits from `qkv`: per token top-8 + softmax + renorm → `meta.top8_ids/top8_w`; then histogram counts[256], prefix offsets, scatter 8T (≤4096) assignments (`assign_token`, `tok_slot_to_assign`), build M-tile descriptors `tiles[]`, `num_tiles` |
| 10 | `k_moe_gate_up_prefill` | (16 N-tiles, `moe_max_tiles(T)` ≤ 768) blocks × 256, early-exit via `num_tiles` | grouped Gate+Up GEMM (BM=8) + clamp/SwiGLU/weight → ActQ8 `moe_act[assign][16]` |
| 11 | `k_moe_down_prefill` | (64 N-tiles, `moe_max_tiles(T)` ≤ 768) blocks × 256, early-exit via `num_tiles` | grouped Down GEMM (BM=8) → `expert_out[assign][2048]` F32 |
| 12 | `k_moe_reduce_residual` | T blocks × 256 | `hidden_a[t] = hidden_b[t] + Σ_{s=0..7} expert_out[tok_slot_to_assign[t*8+s]]` |

Launch overhead (~15 µs/layer) is negligible next to the multi-millisecond
GEMMs. Note `qkv` (6 MiB) is dead after `k_attn_post` until the next
layer's QKV GEMM, so it doubles as router-logit scratch in prefill; in
decode, router logits (256 floats) go directly into the 0.25 MiB metadata
buffer.

After the last layer: if the chunk ends a user-visible prefill (the caller
wants logits, e.g. for the last prompt token), run `k_output_norm_actq8`
on the **last token only** (row T-1) and `k_lm_head_gemv_q4k` for that
row; copy logits to host for sampling. Intermediate chunks skip the head
entirely. Then `n_past += T`.

Chunk size policy: feed up to 512 tokens per chunk; if a prompt is longer,
loop chunks; after the final chunk, if a token was sampled during
prefill (logits of the last prompt token) it becomes the first decode
input at `pos = n_past` (or is appended by the caller as the next token).

### 6.3 Stream and synchronization rules

- One stream for everything (engine kernels, H2D/D2H copies, FA). Host
  never synchronizes inside a layer; only at step boundaries when logits
  are copied to host for sampling (one sync per generated token).
- Device-side dependencies: kernel order on the stream; router kernel
  uses a self-resetting completion counter; mask fill kernels must finish
  before layer 0's FA (implicit by stream order).
- Pinned memory: embedding staging buffer and logits readback buffer are
  allocated with `cudaHostAlloc(..., cudaHostAllocWriteCombined)` for the
  H2D buffer; logits buffer plain pinned.
- Error handling: every launch checks `cudaGetLastError()` (debug) and
  after each decode/prefill step the engine calls `cudaStreamQuery`; under
  `MAPLE_DEBUG_SYNC=1` it synchronizes and checks after every launch.
- No CUDA Graphs anywhere; no dynamic parallelism; no cooperative launch.

### 6.4 Traffic and roofline table (decode)

Per-token bytes = 387.047 MiB short-context weights (§1.2) + KV reads:
6 full layers × `n_kv_full` × 576 B + 18 sliding layers × `n_kv_slide` ×
576 B. (`n_kv` is rounded to 256 per `FATTN_KQ_STRIDE`; at ctx 0 the
minimum is 256 slots per layer.)

| Context (tokens filled) | `n_kv` full / slide | KV reads (MiB) | Total traffic (MiB) | GB/token | Bandwidth-only tok/s @120 GB/s | @144 GB/s | @160 GB/s | @180 GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 256 / 256 | 3.375 | 390.42 | 0.409 | 293 | 352 | 391 | 440 |
| 4,096 | 4,096 / 1,024 | 23.625 | 410.67 | 0.431 | 279 | 334 | 372 | 417 |
| 16,384 | 16,384 / 1,024 | 64.125 | 451.17 | 0.473 | 254 | 304 | 338 | 380 |
| 32,768 | 32,768 / 1,024 | 118.125 | 505.17 | 0.530 | 227 | 272 | 302 | 339 |
| 65,536 | 65,536 / 1,024 | 226.125 | 613.17 | 0.643 | 187 | 224 | 249 | 280 |

These are **bandwidth rooflines** (all bytes counted once, 1 MiB =
1.048576 MB): no compute, no launch overhead, no cache effects. They are
targets, not guarantees. Known compute ceilings that lower them:

- **TQ1_0 unpack ALU**: 4153.95 − 166.92 = 3987.02 MiB of TQ1_0 weights
  must be decoded on 10 SMs. Active TQ1 bytes per short-context token =
  50.625 + 121.5 = 172.125 MiB; at 180 GB/s that is ≈1.0 ms, while the
  dp4a count is 172.125 MiB / 0.2109375 MiB per GMAC-weight-block...
  precisely: 1.6875 bits/weight → 172.125 MiB = 855.6M weights = 214M
  dp4a thread-ops ≈ 6.7M warp-dp4a; at 2 warp-dp4a/cycle/SM × 10 SM ×
  1.8 GHz = 36G warp-dp4a/s → 0.19 ms pure dp4a, but digit extraction
  adds ≈3–6 ALU ops per dp4a (see §7.3), moving the ALU floor to
  ≈0.6–1.1 ms. The kernel benchmark (§11.4) decides whether the design
  meets the 144 GB/s roofline or the ALU limit binds.
- **FA compute at 64k**: full layers perform 6 × 16 heads × 65,536 keys ×
  128 dims × 2 (QK+PV) ≈ 1.61 GMAC = 3.2 GFLOP per token (plus 0.3 GFLOP
  for the 18 sliding layers). At the GTX 1060's ~4.4 TFLOPS FP32 peak
  (realistically 30–50 % for a Q4_0 vec kernel) this is ≈1.5–2.5 ms per
  token, compared with ≈4.5 ms of pure bandwidth time at 64k. This is the
  main reason the 64k bandwidth roofline is optimistic.
- **Prefill** is compute-bound: per 512-token chunk the dense projections
  are ≈258 GFLOP, active-expert MoE ≈619 GFLOP, router ≈13 GFLOP
  (≈890 GFLOP total); grouped expert weights read once per chunk
  (24 × 162 MiB = 3.89 GiB ≈ 21 ms at 192 GB/s) if assignment counts are
  large enough. Expect ~0.2–1.0 s per 512-token chunk (≈500–2500 tok/s)
  before tuning; measured in §11.4.

### 6.5 Router format toggle (FP32 vs FP16-stored/FP32-accum)

- `RouterFormat::FP32` (default): router weights F32, 2.0 MiB/layer, 48 MiB
  total, exact match to GGUF.
- `RouterFormat::F16_F32Accum`: at load time each router weight is rounded
  to FP16 in the arena (1.0 MiB/layer), GEMV converts `half → float` and
  accumulates in FP32. Saves 24 MiB VRAM and 24 MiB/token traffic at short
  context (387.05 → 363.05 MiB: −24 MiB = −6.20 % traffic, i.e. up to ≈+6.6 %
  speed if bandwidth-bound) at the cost of router logit differences (~1e-4
  relative) that can occasionally flip a near-tied top-8 choice. Both
  formats are validated; the toggle is an engine option
  (`EngineOptions::router_format`) fixed before load.

---

## 7. sm_61 kernel designs

All kernels are in `kernels/`, target sm_61 only (no `__syncwarp`-free
volatile tricks, no tensor cores, no cooperative groups). Common rules:

- 32-thread warps, 128 or 256 threads per block; `__launch_bounds__` set
  per kernel to keep register counts ≤ 64 (target 2+ blocks/SM where
  memory-bound).
- `__dp4a(int a, int b, int c)` only (no `__dp2a` unless validated faster
  for FP16 not used here). Accumulate in int32 per 4 weights, scale in F32.
- All shared-memory weight staging uses **padded row strides** chosen so
  that 8-lane row groups in the same warp hit distinct shared banks
  (conflict-free): TQ1_0 row `[K/256 blocks] × 64 B slot` with row stride
  `blocks×64 + 32` bytes (K=2048: 8×64+32 = 544 B; K=512: 2×64+32 =
  160 B); Q4_K rows with stride 1160 B (vs 1152 B raw). Every block is
  staged into a 64-byte slot in shared so `qs`/`qh`/`d` are 4-byte aligned
  regardless of the 54-byte global block stride.
- Global loads are coalesced: weight rows of a block are contiguous in
  memory; staging threads copy the whole span with 16-byte loads where
  alignment allows (TQ1_0 rows 432 B/108 B are 16/4-byte aligned at row
  starts; 54 B blocks are copied as 2-byte units into padded shared slots),
  Q4_K rows with `uint4` (1152 B = 72 × 16 B).
- No kernel does dynamic allocation, printf, or host sync. Device helper
  device-side asserts are compiled out in release.

### 7.1 `ActQ8` format and quantization

```cpp
struct ActQ8 { float d; int32_t sum; int8_t x[32]; };   // 40 bytes, 8-byte aligned
```

- `x[i] = clamp(rint(v[i] / d), -127, 127)` with `d = max_i |v[i]| / 127`
  (`d = 0`, `x = 0` if all zero); `sum = Σ_i x[i]` (int32).
- Groups are **32 consecutive k values**: K=2048 → 64 groups = 2,560 B;
  K=512 → 16 groups = 640 B.
- `k_quantize_actq8(v, n_groups, out)` (used standalone with T tokens in
  prefill and in `k_actq8`): one block of 256 threads per token (for
  K=2048: 64 groups × 4 lanes; for K=512: 16 groups × 4 lanes, remaining
  threads idle); 4 lanes per 32-group, each lane owns 8 consecutive floats:
  local amax → `shfl_xor` over 4 lanes → `d` → quantize 8 values →
  `sum` via `shfl_xor` → lanes write 8 bytes each (`x[8*lane_in_group..]`,
  8-byte aligned store) and lane 0 writes `{d, sum}`. Rounding uses
  `__float2int_rn`; clamp via `max/min`.
- Consumer formulas (exact, used in all `__dp4a` kernels below):
  - TQ1_0 trits `w_i = (u_i - 1) d_w`, `u_i ∈ {0,1,2}`:
    `Σ_i w_i x_i = d_w · d_x · ( Σ_i u_i q_i − sum )` per 32-group.
  - Q4_K: `w_i = d_w sc_g q_i − dmin_w m_g`, `q_i ∈ 0..15`:
    `Σ w_i x_i = d_w d_x sc_g · Σ q_i q_i^x − dmin_w d_x m_g · sum_g`.
  - Q4_0 (for reference/tests): `w_i = d_w (q_i − 8)`:
    `d_w d_x · Σ q_i q_i^x − 8 d_w d_x · sum_g`.

### 7.2 TQ1_0 digit extraction

Given a byte `q` holding 5 base-3 digits (MSB = first, element index
corresponding to band 0), digit `d ∈ {0..4}` (0 = most significant) is

```
code = (q * 243) >> 8                 // exact inverse of ceil(code0*256/243)
digit = (code / 3^(4-d)) % 3          // in {0,1,2}
```

Instead of arithmetic per digit, each block builds a 512-byte table in
shared memory at start (`__shared__ uint16_t trit_lut[256]`, filled from a
compile-time `__constant__` table by the first 256 threads, then
`__syncthreads()`): `trit_lut[q]` packs the five digits of byte `q` as
2-bit fields: digit `d` at bits `2d..2d+1`. Cost: 1 shared 16-bit load per
byte, reused for all 5 digits.

For a 32-bit word `w = bytes[4l..4l+3]` and digit `d`, the dp4a operand
`W` is the four digits as int8 bytes `{digit(q0), digit(q1), digit(q2),
digit(q3)}`:

```cpp
__device__ __forceinline__ uint16_t lut4(uint32_t w, const uint16_t* lut, uint16_t t[4]) {
    t[0] = lut[(w      ) & 0xFF]; t[1] = lut[(w >>  8) & 0xFF];
    t[2] = lut[(w >> 16) & 0xFF]; t[3] = lut[(w >> 24) & 0xFF];
}
// compile-time digit d (first region):
//   ((t[0] >> 2d) & 3) | (((t[1] >> 2d) & 3) << 8) | (((t[2] >> 2d) & 3) << 16) | (((t[3] >> 2d) & 3) << 24)
// runtime digit d (second region): same with shift = 2*d taken from the task table.
```

~9–11 integer ops + 1 dp4a per 4 weights. Each 4-byte word costs 4
shared 16-bit LUT lookups (first region: 4 lookups per lane per block,
amortized over its 5 dp4a; second region: 12 lookups per lane per block
for its 3 tasks). The arithmetic
SWAR alternative (`(w & 0x00FF00FF) * pow3[d]`, ...) is kept in
`common.cuh` for unit cross-checks and as a fallback if LUT bank conflicts
dominate on real hardware; benchmark decides (§11.4).

### 7.3 TQ1_0 decode GEMV (`k_tq1_gemv_rowblk` in `tq1_gemv.cu`)

Primitive used by dense QKV/O, decode MoE and as reference for GEMM.

Mapping:

- Block: 128 threads = 4 warps; **16 output rows per block**, 4 rows per
  warp, **8 lanes per row** (lanes `8r..8r+7` own row `r` of the warp).
  Grid.x = `ceil(N/16)`.
- K = 2048 (`NB = 8` TQ1 blocks) or K = 512 (`NB = 2`).
- Stage 1: all threads load the block's 16 weight rows (contiguous in
  global memory) into shared at padded row stride (544 B for K=2048,
  160 B for K=512), each 54 B block written to a 64 B slot at slot offset
  `52` for `d`, `48..51` for `qh`, `0..47` for `qs`.
- Stage 2: stage the activation `ActQ8` for the K values into shared
  (2,560 B or 640 B) by all 128 threads (from global/L2). `__syncthreads()`.
- Each 8-lane row group has `float acc = 0`. Loop over weight blocks
  `b = 0..NB-1` (256 weights each; block slot base `S`):
  - `W_b = d_w` (fp16 at `S+52` → float).
  - **First region** `qs[0..31]` = 5 bands of 32 elements. Lane `l` loads
    its word `w = qs[4l..4l+3]` (4-byte aligned in the 64 B slot), looks
    up `t[4]`, and for `n = 0..4` (compile-time):
    - `Wn = pack_digits(t, n)` (bytes are digits of the 4 bytes' band `n`
      = weights `32n + 4l .. 32n + 4l + 3`);
    - `Xn = *(int*)(act.x + 32n + 4l)` (4-byte aligned);
    - `p = __dp4a(Wn, Xn, 0)` → `acc += (float)p * dx[n]`, where
      `dx[n]` is the activation scale of group `g = b*8 + n`.
  - **Second region** (24 chunks over 8 lanes × 3 tasks, fully balanced →
    exactly 8 dp4a issue slots per lane per block):
    - Region words: 4 words of `qs[32..47]` (bands `n=0..4` of 16 elements
      at k = `160+16n+[0..15]`) and the qh word `qh[0..3]` (digits `p=0..3`
      → k = `240+4p..240+4p+3`).
    - Static 24-entry task table (constant memory, indexed by
      `lane*3 + task`): `{uint8 word_sel; uint8 digit; uint8 act_off4;
      uint8 group_minus_5; uint8 flags}`; `word_sel < 4` selects
      `qs[32 + 4*word_sel]`, `word_sel == 4` selects `qh`; `act_off4` is
      the 4-byte-aligned activation offset (160..252); flags mark the
      per-group correction owner.
    - Schedule: lane 0: qh(p=0)+s2(c=0,1); lane 1: qh(p=1)+s2(c=2,3);
      lane 2: qh(p=2)+s2(c=4,5); lane 3: qh(p=3)+s2(c=6,7); lane 4:
      s2(c=8,9,10); lane 5: s2(c=11,12,13); lane 6: s2(c=14,15,16);
      lane 7: s2(c=17,18,19); where s2 chunk `c = n*4 + w` has digit `n`,
      word `w`, act offset `160+16n+4w`, group `5 + (n>>1)` (n≤3) or 7
      (n=4).
    - Per task: load word `w` (shared), 4 LUT lookups, runtime-shift pack,
      `__dp4a`, `acc += (float)p * dx[group]`.
  - **Zero-point correction** (once per 32-group): for groups `n=0..4`,
    lane 0 of the 8-lane group does `acc -= (float)act.sum[g] * dx[n]`;
    for groups 5, 6, 7 the owner lane flagged in the task table does the
    same with that group's `sum`. (Distributing the correction across
    lanes is exact because the final row sum is linear in the float
    partials.)
  - `acc *= W_b` (multiply the block's partial by `d_w`), or accumulate
    into a per-block register and multiply once before adding to the row
    accumulator (same result, fewer deps).
- Row reduction: 3 butterfly shuffles (`xor 1, 2, 4`) within each 8-lane
  segment; lane 0 of each segment writes `out[row] = acc` (or applies an
  epilogue, §7.5, §7.8, §7.9).

Instruction budget per 256-weight block per lane: first region 5 dp4a +
~55 ALU + 4 LUT loads; second region 3 dp4a + ~33 ALU + 12 LUT loads;
corrections/scale ~8; total ≈ 8 dp4a + ~96 ALU + ~16 shared loads for
216 B of staged weights per warp-iteration (4 rows). Roofline impact is
discussed in §6.4; the kernel benchmark reports GB/s per variant (LUT vs
SWAR, 128 vs 256 threads, rows per block).

Other TQ1_0 GEMV shapes use the same math: `N=3072` fused QKV (§7.5)
and `N=2048` O (§7.5) instantiate the `Tq1RowBlock` template in
`tq1_gemv.cu`; expert gate/up (§7.8) and expert down K=512 (§7.9) in
`moe_decode.cu` reuse `tq1_pack_digits`/`stage_rows_tq1` with their own
block shapes (32 and 16 rows per block).

### 7.4 Q4_K LM-head GEMV (`k_lm_head_gemv_q4k` in `q4k_gemv.cu`)

- Grid: `ceil(151936/16) = 9,496` blocks × 128 threads (4 warps, 16 rows,
  4 rows/warp, 8 lanes/row). Each block reads `x_q8` (2,560 B, from L2) +
  its 16 weight rows.
- Staging: 16 rows × 1,152 B = 18,432 B contiguous → shared with row
  stride 1,160 B (word stride ≡ 2 mod 32, conflict-free for 4 row-groups
  reading 4 distinct chunks each, §7 top). All 128 threads copy with
  `uint4` loads (9 per thread, fully coalesced).
- Compute: for each super-block `sb = 0..7` (256 weights, 144 B in shared:
  `d,dmin` at +0, `scales[12]` at +4, `qs[128]` at +16):
  - Lane `l` owns group `g = 8*sb + l` (32 weights). Chunk `c = l >> 1`
    (0..3), half `h = l & 1` (0 = low nibbles = first 32 weights, 1 =
    high nibbles = next 32). Lane reads 8 words `qs[32c + 4j]`:
    `Wj = h ? ((word >> 4) & 0x0F0F0F0F) : (word & 0x0F0F0F0F)` (four 4-bit
    weights packed as int8x4), and does
    `p = Σ_{j=0..7} __dp4a(Wj, *(int*)(act.x(g) + 4j))`.
  - Scale decode: `sc, m = get_scale_min_k4(l, scales)` (bit ops on the 12
    shared scale bytes; for `l<4`: `sc=scales[l]&63, m=scales[l+4]&63`;
    for `l≥4`: `sc=(scales[l+4]&15)|((scales[l-4]>>6)<<4)`,
    `m=(scales[l+4]>>4)|((scales[l]>>6)<<4)`), then
    `contrib = (d_w*sc*dx[g]) * (float)p - (dmin_w*m*dx[g]) * (float)act.sum[g]`
    with `d_w,dmin_w` fp16→float from shared. `acc += contrib`.
- 8-lane butterfly reduce → `out[row] = acc` (row-level logits).
- Per lane per super-block: 8 shared loads + 8 dp4a + 2 mask/shift + ~10
  scale FMA ops ≈ 30 instructions for 8 dp4a; arithmetic intensity is
  comfortable and this kernel is expected to run at 80–90 % of HBM
  bandwidth (it alone is 43 % of short-context traffic).
- `fused RMSNorm`: a separate 1-block `k_output_norm_actq8` produces
  `x_q8` (2,560 B) from `hidden_a` and `output_norm` before this kernel
  (§6.1).

### 7.5 Fused decode kernels: QKV and O projections

**`k_rmsnorm_qkv_gemv_tq1`** (kernel 1) computes RMSNorm + TQ1_0 QKV GEMV
in one launch:

- Grid: `192` blocks × `128` threads. Linear block id `bid`: `0..127` →
  Q rows `16*bid..+15` in `attn_q`; `128..159` → K rows
  `16*(bid-128)..+15`; `160..191` → V rows. Each block writes 16
  consecutive floats of `qkv` at the matching offset (`0..2047` Q,
  `2048..2559` K, `2560..3071` V).
- Every block first computes `RMSNorm(hidden_a[pos], attn_norm)` and its
  `ActQ8[64]` in shared memory (2,560 B). 128 threads each load 16 floats
  (4 at a time as `float4`), accumulate sum of squares, reduce through
  warp shuffles + 4-float shared array, then normalize using
  `rsqrtf(mean + 1e-6f) * w`, and 4-lane groups quantize the 64 32-groups
  exactly as `k_quantize_actq8`, 32 groups at a time in two rounds (each
  lane owns 8 consecutive floats of its group). The hidden row and norm weights are read from L2, so the
  redundancy across 192 blocks is negligible (≈3 MiB of L2 traffic).
- The row-block GEMV body is the primitive of §7.3: 128 threads = 4 warps,
  4 rows/warp, 8 lanes/row, 16 rows/block, K = 2048 (`NB = 8`), weight
  blocks staged into shared at 64-byte padded slots (rows at 544 B
  stride), output `qkv[row] = acc`.
- TQ1_0 Q/K/V pointers and `K = 2048`, `N = 2048/512/512` are passed as
  three tensor pointers; no weight is duplicated.

**`k_o_gemv_residual`** (kernel 4) is the same GEMV template with
`N = 2048`, `K = 2048`, activation = `attn_out[row]` (2,048 F32)
quantized redundantly to `ActQ8[64]` in shared by every block, and the
epilogue `hidden_b[pos*2048 + row] = acc + hidden_a[pos*2048 + row]`
(FP32 residual add). Grid: `128` blocks × `128` threads.

For both kernels the sequence in the row loop is the §7.3 algorithm:
stage weights and activations → for each of 8 TQ1 blocks: 5 first-region
dp4a (bands 0..4) + 3 second-region tasks per lane + zero-point
correction → multiply by `d_w` → accumulate → 8-lane butterfly reduce →
lane 0 writes the output. Lanes that are not group owners still
accumulate their share of trits; corrections are distributed as in §7.3.

### 7.6 `k_attn_post` (Q/K norm, RoPE, Q4_0 quantization, KV write)

One kernel handles decode (`n = 1`) and prefill (`n = T`); grid = `T`
blocks × `256` threads, block `t` processes token at position `p = p0 + t`
with `qkv` row `t`:

1. **Q path (16 heads).** 8 warps loop two rounds over heads `h = warp_id`
   and `h = warp_id + 8`. For head `h`, lane `l` loads `float4` from
   `qkv[t*3072 + h*128 + 4l]`, computes the sum of squares over the head
   (warp `shfl_xor` reduction), scales by `rsqrt(mean + 1e-6f) *
   attn_q_norm[dim]`. If the layer is sliding, apply partial RoPE to dims
   `[0, 64)` with **half-split pairs** `(j, j+32)`, `j = 0..31` (matching
   `rotate_half` in `docs/ref/modeling_maple.py`):
   `a_j = p * inv_freq[j]`, `inv_freq[j] = 10000^(-2j/64)` stored in
   `__constant__ float maple_inv_freq[32]`; then
   `out[j] = x[j]·cos a_j − x[j+32]·sin a_j` and
   `out[j+32] = x[j+32]·cos a_j + x[j]·sin a_j` (using `__sincosf`).
   Lane `l < 8` holds `x[4l..4l+3]`; its partner `x[4l+32..4l+35]` is held
   by lane `l+8`. All 32 lanes execute four
   `__shfl_sync(0xffffffff, v, l ^ 8)` ops (only lanes `l < 16` use the
   results, but every lane must participate for a full-mask shuffle).
   Lanes `0..7` compute
   `own·cos − partner·sin`; lanes `8..15` compute
   `own·cos + partner·sin` with pair indices `j = 4*(l & 7) + e`,
   `e = 0..3`. Lanes `16..31` (dims `64..127`) are unchanged. Full layers
   skip RoPE entirely. The normalized (and rotated) `float4` is stored to
   `q_f32[(t*16 + h)*128 + 4l]`. All 16 heads are done independently.
2. **K path (4 heads).** Warps 0..3 compute per-head RMSNorm + (sliding
   only) RoPE exactly as for Q, and write 128 floats per head to shared
   `k_tmp[4][128]` (2 KiB). `__syncthreads()`. Then threads `0..15` each
   own one Q4_0 block `(head = tid/4, blk = tid%4)`: scan the 32 floats
   serially in index order to find the signed `max` (strict
   `amax < |v|` so the first maximum wins, matching
   `quantize_row_q4_0_ref`), compute `d = max / -8.0f`, `id = d ? 1/d :
   0`, pack the 16 bytes with `q = min(15, (int8_t)(v*id + 8.5f))`,
   convert `d` to F16, and write the 18-byte `block_q4_0` to
   `k_cache + slot*288 + head*72 + blk*18`.
3. **V path (4 heads).** In parallel with step 2, threads `32..47` each
   own one V block `(head = (tid-32)/4, blk = (tid-32)%4)`, read 32
   floats from `qkv[t*3072 + 2560 + head*128 + 32*blk ...]`, run the same
   serial Q4_0 quantizer, and write to `v_cache` at the same address
   formula.

`slot = p` for full layers, `p & 1023` for sliding layers. The serial
32-element quantizers cost ≈64 dependent iterations for 32 active
threads and guarantee bit-identical Q4_0 blocks to llama.cpp without
tricky order-preserving warp reductions. Each head's write is
`slot*288 + head*72 + [0..71]` (72 B of 4 blocks); K writes and V writes
each cover a contiguous 288 B region per slot. Prefill
(`T ≤ 512` blocks) scales linearly.

RoPE angles are computed on the fly (no 16 MiB cos/sin table is stored):
each warp evaluates 4 `__sincosf` calls in each lane `< 16` per head (32
unique angles, duplicated across partner lanes) — negligible next to the
projections. `attn_q_norm`/`attn_k_norm` are 128-float vectors in the
arena.

### 7.7 Fused router decode (`k_router_fused`, kernel 5)

Single launch that produces RMSNorm, router logits, top-8 ids/weights,
and the MoE input quantization:

- Grid: `8` blocks × `256` threads. Block `b` computes logits
  `32*b .. 32*b+31` (each thread group = 8 lanes per row, 4 rows per
  warp, 32 rows per block).
- **Norm:** every block computes `x_norm[row] = RMSNorm(hidden_b[pos],
  ffn_norm)[row]` into shared `float sx[2048]` (8 KiB) using the same
  block-reduction code as §7.5. This is the exact input to the router
  (F32 activation, not ActQ8).
- **Router GEMV, FP32 format:** each warp handles 4 rows; each 8-lane
  row group accumulates over 2048 inputs with 8 lanes reading consecutive
  `float4` chunks per iteration (8 × 16 B = 128 B coalesced per row
  group per iteration, 64 iterations ✓). Weight row = 8,192 B, 32 rows =
  256 KiB per block, 2 MiB per layer.
- **Router GEMV, FP16-stored/FP32-accum format:** identical indexing,
  each lane loads eight `half` values (`uint4` = 16 B), converts to
  float, and FMA-accumulates against `sx` in FP32. One format is compiled
  as a template parameter; only the resident variant is launched.
- Each 8-lane group reduces its row dot with `shfl_xor(1,2,4)`; lane 0
  writes `logits[row]` into the metadata buffer (256 F32, 1 KiB).
- **Completion protocol:** after its stores, each block executes
  `__threadfence(); __syncthreads();` and thread 0 does
  `old = atomicAdd(&counter, 1)` into the metadata counter (initialized
  to 0 at engine init). A block with `old == 7` is the **last block** and
  continues; all other blocks return. The counter is reset to 0 by the
  last block after it has finished reading `logits` (single writer, next
  launch sees the reset through stream ordering).
- **Last block — top-8 / softmax / renorm:** 256 threads load
  `l_i = logits[i]` into registers. (a) block max over all 256 via warp
  reduce + shared[8]; (b) `e_i = expf(l_i - max)`, block sum; (c) select
  top-8 with 8 passes of block-wide argmax: thread `i` competes with key
  `(l_i, -i)` only if not already chosen; block argmax via warp shuffle
  and shared[8] with tie rule `(v > bv) || (v == bv && id < bid)`;
  chosen id gets `e_i = 0` for subsequent passes. Selected weights are
  `w_k = e_{id_k} / Σ_{j∈top8} e_{id_j}` — algebraically identical to
  `norm_topk_prob` renorm after a full 256-way softmax, and computed from
  the same `e_i` values to minimize drift. (d) Thread 0 writes
  `top8_ids[8]` (int32, descending logit, ties lower id) and
  `top8_w[8]` (F32, sum 1.0).
- **MoE input quantization:** block 0 (any non-last block is fine;
  designate `blockIdx.x == 0`) additionally quantizes `sx[0..2047]` into
  `x_q8[0..63]` using 4-lane groups (64 groups × 4 lanes = 256 threads),
  writing 40-byte ActQ8 entries. This is independent of the router result
  and of the top-8 block.
- Memory ordering: `top8_ids/w`, `logits`, and `x_q8` are all written
  before the kernel completes; kernel 6 is stream-ordered after it.
- Both blocks-0's `x_q8` writes and the last block's top-8 writes happen
  in the same kernel; there is no race because they touch disjoint
  buffers and the completion counter orders only the logits producers.

### 7.8 Fused 8-expert Gate+Up + clamped SwiGLU (`k_moe_gate_up`, kernel 6)

- Grid: `16 × 8` = 128 blocks × `256` threads (8 warps).
  `blockIdx.y = e` selects top-8 slot `e` (`expert = top8_ids[e]`,
  `w_e = top8_w[e]`); `blockIdx.x = g ∈ [0,16)` selects the 32 output
  rows `32g .. 32g+31` of that expert. Each block produces **one ActQ8
  group** (32 values) per expert slot → `moe_act[e][g]`.
- **Shared:** `ActQ8 sx[64]` (2,560 B) copied once from `x_q8` (same for
  all experts; global reads hit L2); TQ1_0 weight block buffer for 32
  rows of one matrix and one K-block with padded row stride 96 B (64 B
  slot + 32 B pad, conflict-free across the four 8-lane groups of a
  warp): `32 × 96 B = 3,072 B`; gate/up scalar staging `float sg[32],
  su[32]`; LUT 512 B; reduction scratch. ≈9 KiB total.
- **Row mapping:** 8 warps × 4 rows/warp × 8 lanes/row = 32 rows. Within
  a warp, lane group `r = warp*4 + lane/8` owns output row
  `row = 32g + r`; its 8 lanes share that row's dot.
- **K loop (`b = 0..7` TQ1 blocks):**
  1. All 256 threads stage the 32 rows' 54-byte block `b` of
     `gate_exps[expert]` into the 96-byte-stride padded shared rows via
     `stage_rows_tq1(dst, gate_expert + b*54, 32, 1, 432)`;
     `__syncthreads()`. Each 8-lane group runs the
     §7.3 block-dot against `sx` (8 dp4a slots per lane + correction),
     producing `gate_acc += d_w * block_partial`; lane 0 keeps the
     running per-row sum (or all lanes keep identical partials and
     reduce at the end). `__syncthreads()`.
  2. Repeat for `up_exps[expert]` into `up_acc` (same weight buffer
     reused; could alternatively stage both matrices' block in 4 KiB and
     do both in one pass — an implementation variant, same math).
- **Epilogue:** lane 0 of each 8-lane group writes `sg[row]` and
  `su[row]`; `__syncthreads()`. Warp 0's 32 lanes each take one row
  `i = lane`: `a_i = w_e * silu(fminf(sg[i], 7.0f)) *
  fminf(fmaxf(su[i], -7.0f), 7.0f)` with `silu(x) = x / (1 + expf(-x))`.
  The warp quantizes these 32 values to one ActQ8 using warp reductions:
  `amax = warp_max(|a_i|)`, `d = amax / 127.0f` (`d = 0` if amax = 0),
  `q_i = clamp(__float2int_rn(a_i / d), -127, 127)`, `sum = warp_sum(q_i)`,
  and writes `d`/`sum` (lane 0, 8 bytes) and `q_i` as one byte per lane
  at `x[i]`.
- **Output:** `moe_act[e*16 + g]` (40 B). With `w_e` already folded in,
  the down kernel computes a plain weighted sum.
- Traffic per layer: 8 experts × 2 matrices × 0.2109375 MiB = 3.375 MiB;
  output 5 KiB. `top8_ids`/`top8_w` reads: 64 B.
- Note the clamp order is the reference semantics: gate is only upper
  clamped (`min(gate, 7)`), up is clamped to `[-7, 7]`, then multiply
  `silu(gate_clamped) * up_clamped`, then scale by `w_e`.

### 7.9 Fused 8-expert Down + weighted sum + residual (`k_moe_down`, kernel 7)

- Grid: `128` blocks × `128` threads (4 warps, 16 rows/block, 4 rows/warp,
  8 lanes/row). Block `bid` owns output rows `16*bid .. 16*bid+15`
  (2,048 rows total).
- **Shared:** `ActQ8 sa[8][16]` = 5,120 B, staged once at block start by
  all 128 threads from `moe_act` (5 KiB, L2-resident, identical for all
  128 blocks); TQ1 weight buffer for 16 rows × 2 blocks with padded row
  stride 160 B = 2,560 B (both blocks staged together via
  `stage_rows_tq1(dst, down_expert, 16, 2, 108)`); LUT 512 B.
- **Expert loop `e = 0..7`:** stage the 16 rows' 2 TQ1 blocks of
  `down_exps[top8_ids[e]]` (row = 108 B = 2 blocks) into the padded slots
  (K = 512, `NB = 2`); `__syncthreads()`; each 8-lane group runs the
  §7.3 GEMV body for its row against `sa[e]` (16 groups) → `dot_e`;
  `acc += top8_w[e] * dot_e`; `__syncthreads()`.
- **Epilogue:** after all 8 experts, lane 0 of each 8-lane group writes
  `hidden_a[pos*2048 + row] = acc + hidden_b[pos*2048 + row]` (FP32
  residual). No atomics, no intermediate buffer, deterministic sum order
  `e = 0..7`.
- Traffic per layer: 8 × 0.2109375 MiB = 1.6875 MiB weights; reads 5 KiB
  activations + 8 KiB residual per block (L2).

### 7.10 Prefill kernels (chunk `T ≤ 512`)

**`k_rmsnorm_actq8`** (prefill kernel 1 and 7): grid `T` blocks × 256
threads. Pass 1: each thread reads 8 consecutive floats of `hidden[row]`
(2 × `float4`), accumulates sum of squares; block reduction gives
`inv_rms = rsqrtf(mean + 1e-6f)`. Pass 2: thread `tid` belongs to group
`g = tid/4`, lane-in-group `u = tid%4`, owns elements `32g + 8u .. +7`;
reads them again, computes `x_norm = v * inv_rms * w`, stores 8 floats to
`x_norm[row]`, computes group `amax` with `shfl_xor(1,2)` within the
4-lane group, `d = amax/127`, quantizes 8 values, computes partial sum
(`shfl_xor(1,2)`), and writes `x_q8[row*64 + g] = {d, sum, x[0..31]}`
(4 lanes write 8 bytes each; group field writes by `u == 0`).

**`k_tq1_gemm` — dense batched TQ1_0 GEMM** (used for QKV with
`N = 3072, K = 2048` and O with `N = 2048, K = 2048`, templated on
epilogue add-residual):

- Tile: `BM = 16` tokens × `BN = 32` output rows; block = 256 threads
  (8 warps). Grid: `(N/32, ceil(T/16))` → QKV `(96, ceil(T/16))`, O
  `(64, ceil(T/16))`; `T = 512` gives 3,072 and 2,048 blocks.
- Shared layout: TQ1 weights for the block's 32 rows, all 8 K-blocks,
  padded stride 544 B/row (8 × 64 B slots + 32 B pad) → **17,408 B**;
  activation staging for 16 tokens × 8 groups (one K-block) `16 × 8 ×
  40 B = 5,120 B`; LUT 512 B; total ≈23 KiB.
- **Weight staging (once per block):** 32 rows × 432 B = 13,824 B. The
  helper `stage_rows_tq1` copies with 16-bit global loads (row starts are
  16-byte aligned, the 54-byte block boundaries are only 2-byte aligned)
  into 64-byte shared slots at `row*544 + blk*64`; threads are mapped
  linearly over `(row, uint16 index)` so each 432 B row is read with
  coalesced transactions. 6,912 `uint16` loads per block across 256
  threads = 27 per thread, negligible next to compute.
- **Thread mapping:** each warp owns 4 rows (`r = warp*4 + lane/8`, row
  `n0 + r`); each 8-lane segment handles its row for **all 16 tokens**.
  A thread keeps `float acc[16]`.
- **K loop `b = 0..7`:** stage the 16 tokens × 8 groups of `x_q8` for
  groups `8b..8b+7` into shared (5 KiB; 128 ActQ8 entries × 40 B copied
  by 256 threads, 20 B each, mapping consecutive threads to consecutive
  entries for coalescing); `__syncthreads()`. Each lane loads its words
  for TQ1 block `b` from the padded slot, extracts the **8 int8x4 weight
  operands once** (5 first-region + 3 second-region tasks, §7.3), and
  then for `t = 0..15` executes 8 `__dp4a` against token `t`'s
  activation words and accumulates the F32 partial (with the per-group
  `dx`, zero-point correction and `d_w`). Per token this is exactly the
  decode GEMV arithmetic; per block it amortizes digit extraction over 16
  tokens. `__syncthreads()` before the next K-block overwrites the
  activation staging.
- **Epilogue:** reduce `acc[t]` over the 8 lanes (`shfl_xor(1,2,4)`) for
  all 16 tokens; lane 0 of each segment writes
  `out[(t0+t)*N + n0 + r] = acc[t]` (+ residual input row for the O
  variant). QKV output `qkv[t][3072]`: blocks with `n0 < 2048` write Q,
  `2048 ≤ n0 < 2560` K, `n0 ≥ 2560` V — because Q/K/V are logically one
  `[3072][2048]` matrix at the layout level, the kernel takes three
  weight pointers and selects by `n0` (tile boundaries 2048/2560 are
  multiples of 32, so no tile mixes matrices).
- Arithmetic: per block 512 outputs × 2048 K = 1.05M MACs; 8 dp4a × 16
  tokens × 8 K-blocks = 1,024 dp4a per thread. Weight traffic per layer
  at `T = 512` is `2.109 MiB × (512/16) = 67.5 MiB` (QKV) and
  `0.844 MiB × 32 = 27 MiB` (O) before cache reuse, comfortably
  bandwidth-light relative to the GEMM's compute.

**`k_router_gemm_prefill`**: grid `(ceil(T/8), 8)` blocks × 256 threads;
tile `BM = 8` tokens × `BN = 32` logit rows, `BK = 128`, 16 K-chunks.
256 threads = 8 warps × 4 rows, 8 lanes/row; each lane keeps `float
acc[8]` (one per token). Per K-chunk: stage 32 weight rows × 128 values
(FP32: 16 KiB, FP16-stored: 8 KiB) and 8 tokens × 128 `x_norm` floats
(4 KiB) in shared; for each token `t` each lane does 16 FMA over its
1/8 share of the row (consecutive 8-lane `float4`/`half8` loads), then
8-lane reduction at the end of all 16 chunks. Output:
`logits[t*256 + row]` written to the dead `qkv` buffer (`T × 256` floats
≤ 0.5 MiB; `qkv` is 6 MiB and is not read again until the next layer's
QKV GEMM).

**`k_moe_plan_prefill`** (1 block × 256 threads): reads `logits[T][256]`
from `qkv`. Phase 1 — per token (thread `t` loops `t = tid; t < T; t +=
256`): hold top-8 entries `(val, id)` maintained in descending order
(strict insertion: candidate replaces slot when `val > slot.val`, ties
keep the smaller id ahead); compute full softmax `max_all`, `Z = Σ
exp(l_i - max_all)`, then `w_k = exp(v_k - max_all) / Σ_{j top8}
exp(v_j - max_all)`; write `top8_ids[t*8+k]` (int32) and `top8_w[t*8+k]`
(F32). Phase 2 (after `__syncthreads()`): zero `count[256]` in shared;
threads iterate all `8T` (token, slot) pairs, `atomicAdd(&count[id], 1)`;
exclusive prefix sum in shared by thread 0 (256 adds) → `offset[257]`
written to global metadata; zero a second shared `cursor[256] = offset`;
threads iterate all `8T` pairs again, `pos = offset[id] +
atomicAdd(&cursor[id], 1)`, write `assign_token[pos] = t` (uint16), and
`tok_slot_to_assign[t*8+k] = pos` (uint16); the router weight is not
stored per assignment because it is folded into `moe_act`. Finally
thread 0 builds the M-tile table for `MT = 8`: for each expert `e` with
`c = offset[e+1]-offset[e] > 0`, emit `ceil(c/8)` tiles
`{expert, assign_start, count}` sequentially into `tiles[]` and write
`num_tiles`. The host-launched upper bound is `moe_max_tiles(T) = min(8T,
T + 256)` (≤ 768 at `T = 512`, ≤ 264 at `T = 8`).
`MoEMeta` layout (C-owned, fixed in `kernels/router.h`): the
`router_logits[512*256]` input is not stored in the metadata — it lives
temporarily in `qkv` (0.5 MiB). The metadata holds
`router_logits[256]` + `router_counter` (decode only, unused here),
`top8_ids[512*8]`, `top8_w[512*8]`, `expert_offset[257]`,
`assign_token[4096]`, `tok_slot_to_assign[512*8]`, `tiles[768]`,
`num_tiles` (57,360 B) plus reserved padding — `sizeof(MoEMeta) ==
262,144` B, exactly the 0.25 MiB budget line. Router weights are folded
into `moe_act` and are not stored per assignment.

**`k_moe_gate_up_prefill`** (grouped GEMM, kernel 10): grid `(16,
moe_max_tiles(T))` blocks × 256 threads; early exit if `blockIdx.y >=
num_tiles`. Block reads tile `{e, a0, c}`; tokens are assignments
`a0 .. a0+c-1` (c ≤ 8, MT = 8). Tile computes 32 gate rows and 32 up
rows for these ≤8 tokens: same warp/row/lane/8-token mapping, shared
weight staging (17,408 B, reused for gate then up), activation staging
(≤8 tokens × 8 groups × 40 B = 2,560 B per K block), gate value scratch
`float g[32][8]` (1 KiB). After gate+up, activation values
`a[row][t] = w * silu(min(gate,7)) * clamp(up,-7,7)` (with `w =
top8_w[t*8+e]`) are staged in `float act[32][8]` (1 KiB). Warp `j`
(`j < c`, at most 8 warps) handles token `j`: lanes `0..31` each hold
`act[lane][j]`, warp-reduce amax and sum, quantize to 32 int8, and write
`moe_act[assign][n_tile]` where `n_tile = blockIdx.x` selects output
rows `32*n_tile..`. (512 rows / 32 = 16 groups = 16 N tiles; group index
of rows `32n..32n+31` is exactly `n` of the 16 32-element groups of the
512-wide expert intermediate.) Padding tokens `j >= c` compute nothing
meaningful and write nothing. Weight traffic: for each nonempty expert,
its gate+up matrices are read `ceil(c/8)` times; for `T = 512` with
average `c = 16` this is 2 tiles per expert → 2× per-chunk weight read,
with rounding waste bounded by `256 × 8` phantom token slots (≤ 3 % of
4,096 assignments).

**`k_moe_down_prefill`**: grid `(64, moe_max_tiles(T))` × 256 threads; tile
`{e, a0, c}` as above; computes 32 of the 2,048 down rows for the ≤8
assignments. Weights: 32 rows × 2 TQ1 blocks staged into 32 × 160 B
padded slots (5,120 B; K = 512, blocks at +0 and +64). Activations:
`moe_act[a0..a0+7]` is 8 × 16 × 40 B = 5,120 B in shared. Thread
mapping: same 8 warps × 4 rows × 8 lanes/row, 8 token accumulators per
lane (only 2 K-blocks → 8 dp4a × 8 tokens × 2 = 128 dp4a/lane/block).
Lane 0 of each row segment writes `expert_out[assign][row]` for
`t < c` and rows `32*blockIdx.x + r` (coalesced 128 B per token).
Output layout is `[A][2048]` F32 (32 MiB at `T = 512`), indexed by
assignment.

**`k_moe_reduce_residual`** (kernel 12): grid `T` blocks × 256 threads;
block `t` loads `hidden_b[t][0..2047]` (8 KiB), adds
`expert_out[tok_slot_to_assign[t*8+k]][row]` for `k = 0..7` in fixed
order (each thread owns 8 consecutive rows; 8 × 8 KiB reads per token),
and writes `hidden_a[t][row]` F32. 32 MiB read + 4 MiB read + 4 MiB write
per layer at `T = 512`; deterministic order independent of scheduling.

### 7.11 Other kernels and host-side helpers

- **`fill_mask_full` / `fill_mask_sliding`** (§4.4): two launches per
  step, grid `ceil(total_elems/256)` × 256 threads, one output element
  per thread; writes F16 0 / `-65504`. Prefill full mask at 512×64k
  writes 64 MiB once and is reused by 6 layers.
- **`k_output_norm_actq8`**: 1 block × 256 threads, reads
  `hidden_a[(T-1)*2048]` + `output_norm`, writes `x_q8[0..63]` (and
  optionally `x_norm[0]` for debugging) with the same code as §7.10's
  norm kernel; 1 block is enough since the LM head reads only `x_q8`.
- **`k_lm_head_gemv_q4k`**: §7.4, 9,496 blocks × 128 threads, launched
  only for the final token of a prefill or a decode step.
- **Sampling** is on host after the single per-token D2H copy of
  `logits[151936]` (607,744 B). Greedy argmax is always available; the
  first correctness milestone uses greedy only. Temperature/top-p/min-p
  sampler is host C++ in `src/sampler.cpp`.
- **Host embedding gather:** `HostEmbedding::row(token)` returns
  `token_embd + token*2048` in the mmap'd GGUF (F16, 4,096 B); the
  engine copies one row (decode) or T rows (prefill) into the pinned
  staging buffer on the host, then enqueues `cudaMemcpyAsync` into
  `hidden_a` (F32 requires a conversion!). **Clarification:** the source
  row is F16, but `hidden_a` is F32. The gather step converts F16→F32 on
  the host into pinned memory (2,048 `half→float` per token, vectorized
  with F16C intrinsics if available, fallback table) and then does a
  8,192-byte-per-token H2D copy (prefill: up to 4 MiB staged in two
  pinned double-buffers or one 4 MiB pinned buffer, reused each chunk).
  The 4,096 B row read from CPU RAM and 8 KiB H2D are negligible per
  token; no embedding kernel touches the GPU copy of `token_embd`
  (which does not exist on GPU).

---

## 8. Repository layout and ownership for 5 parallel implementation agents

### 8.1 Directory and file layout

Every deliverable source file is listed below. Directories `third_party/`,
`models/`, `docs/ref/`, `scripts/`, and `docs/ENGINE_DESIGN.md` are
read-only inputs for all agents. Files are grouped by the **single owner**
allowed to modify them; there is no shared-write file.

```
maple-engine/
├── CMakeLists.txt                         [A]  top-level build (engine, kernels, bridge, tests)
├── cmake/
│   └── MapleCudaFlags.cmake               [A]  nvcc flags, sm_61, shared compile helper
├── docs/
│   └── ENGINE_DESIGN.md                   (this document; read-only during implementation)
├── models/                                (GGUF, config.json; read-only)
├── third_party/llama.cpp/                 (pinned fork; read-only, never patched)
├── scripts/                               (existing manifest script; read-only)
│
├── src/
│   ├── main.cpp                           [A]  CLI: prompt tokens, generate, --print-memory, --bench, dump logits
│   ├── engine.h
│   ├── engine.cpp                         [A]  Engine::Impl: init, prefill/decode orchestration, pinned buffers, logits D2H
│   ├── model.h
│   ├── model.cpp                          [A]  layer loop + launch schedule exactly as §6.1/§6.2
│   ├── config.h
│   ├── config.cpp                         [A]  ModelConfig validation against GGUF metadata
│   ├── gguf.h
│   ├── gguf.cpp                           [A]  GGUF v3 mmap reader, metadata accessors, tensor manifest
│   ├── weights.h
│   ├── weights.cpp                        [A]  WeightPlan, arena mapping, upload + router FP16 conversion
│   ├── workspace.h
│   ├── workspace.cpp                      [A]  MemoryPlan, one cudaMalloc for scratch, sub-allocations, zero-init
│   ├── kv_cache.h
│   ├── kv_cache.cpp                       [A]  HybridKvCache allocation and per-layer K/V pointers/descriptors
│   ├── host_embed.h
│   ├── host_embed.cpp                     [A]  mmap token_embd access, F16→F32 row/batch gather to pinned buffer
│   ├── tokenizer.h
│   ├── tokenizer.cpp                      [A]  GPT-2 BPE vocab/merges from GGUF; encode/decode
│   ├── sampler.h
│   ├── sampler.cpp                        [A]  greedy, temperature, top-k, top-p, min-p
│   └── fa_bridge.h                        [D]  plain C++ FA bridge interface (included by A's engine/model)
│
├── kernels/
│   ├── api.h                              [A]  umbrella: includes the 7 module headers below; no logic
│   ├── common.cuh                         [B]  __dp4a helpers, LUT build, ActQ8 quant device fns, stage_rows_tq1
│   ├── actq8.h
│   ├── norm.h
│   ├── norm.cu                            [B]  k_rmsnorm_actq8, k_actq8, k_output_norm_actq8, k_quantize_actq8
│   ├── tq1.h
│   ├── tq1_gemv.cu                        [B]  Tq1RowBlock primitive; decode QKV+norm, O+residual
│   ├── tq1_gemm.cu                        [B]  dense batched QKV GEMM, O GEMM+residual (BM=16, BN=32)
│   ├── q4k.h
│   ├── q4k_gemv.cu                        [B]  k_lm_head_gemv_q4k, Q4_K block helpers
│   ├── router.h                           [C]  RouterFormat, MoEMeta, MoETile, router launch APIs
│   ├── router.cu                          [C]  k_router_fused_decode, k_router_gemm_prefill
│   ├── moe.h                              [C]  MoE launch APIs + constants (moe_max_tiles, kMoeTopK, ...)
│   ├── moe_decode.cu                      [C]  k_moe_gate_up_decode, k_moe_down_decode
│   ├── moe_prefill.cu                     [C]  k_moe_plan_prefill, k_moe_gate_up_prefill, k_moe_down_prefill, k_moe_reduce_residual
│   ├── attn_post.h
│   ├── attn_post.cu                       [D]  k_attn_post (Q/K norm, RoPE, Q4_0 quant + KV write)
│   ├── mask.h
│   └── mask.cu                            [D]  fill_mask_full, fill_mask_sliding
│
├── fa_bridge/
│   └── maple_fa_bridge.cu                 [D]  impl of src/fa_bridge.h; compiled into ggml-cuda target
│
└── tests/
    ├── CMakeLists.txt                     [E]  CTest targets, dependencies on engine + ggml-cuda
    ├── test_util.h                        [E]  CHECK macros, RNG input generators, logit readers
    ├── ref_cpu.h
    ├── ref_cpu.cpp                        [E]  scalar reference: TQ1/Q4_0/Q4_K dequant+dot, ActQ8, RMSNorm, RoPE, attention, MoE
    ├── test_manifest.cpp                  [E]  GGUF header/tensor sizes vs §2.2, manifest bytes, type ids
    ├── test_quant.cpp                     [E]  block-format bit-exactness vs ggml reference functions
    ├── test_dense_kernels.cu              [E]  ActQ8, norm, TQ1 GEMV/GEMM, Q4_K head vs ref_cpu (random + adversarial)
    ├── test_router_moe.cu                 [E]  router top-8/ties/FP16 toggle, decode MoE, grouped prefill MoE, plan kernel
    ├── test_attention.cu                  [E]  attn_post, mask fills, ring wraparound, FA vec/tile vs ref_cpu
    ├── test_model_integration.cpp         [E]  Engine end-to-end: chunk boundaries, reset, prefill→decode equivalence
    ├── bench_kernels.cu                   [E]  per-kernel CUDA-event microbenchmarks (GB/s, roofline, variants)
    ├── bench_model.cpp                    [E]  context sweep harness (engine side)
    ├── llama_ref/
    │   ├── CMakeLists.txt                 [E]  standalone build against third_party/llama.cpp (not linked into engine)
    │   └── llama_ref_dump.cpp             [E]  loads same GGUF, runs prompts, dumps logits + greedy tokens
    └── scripts/
        ├── compare_logits.py              [E]  engine vs llama_ref dumps: diffs, greedy agreement, tolerance report
        ├── bench_contexts.py              [E]  runs ctx 0/4k/16k/32k/64k sweep, computes tok/s + effective GB/s
        └── check_vram.py                  [E]  parses --print-memory and cudaMemGetInfo; checks 5.0 GiB cap
```

Notes:

- `src/kernels/` is deliberately **not** used; `kernels/` and `src/` are
  siblings. Include roots are `src/`, `kernels/`, `fa_bridge/`, and
  `third_party/llama.cpp/ggml/include` + `ggml/src`.
- `src/kernels/api.h` only aggregates module headers; A includes it in
  `model.cpp`. Kernel headers never include `src/*.h`; the only shared
  type between core and `kernels/` is `ActQ8` from `kernels/actq8.h`
  and `RouterFormat`/`MoEMeta` from `kernels/router.h`.
- The interface headers in §9 are frozen at the start of implementation
  (commit "interfaces"); body changes are allowed only if the header
  contract is unchanged. Any contract change needs the affected owners'
  agreement, and A updates `model.cpp` in the same integration step.

### 8.2 Ownership and boundaries

| Agent | Scope | Owned files | Does **not** touch |
|---|---|---|---|
| **A — Core & Runtime** | GGUF/config, memory plan, hybrid KV allocation, host embedding, tokenizer/sampler, engine API, layer orchestration, build system | `CMakeLists.txt`, `cmake/*`, all files in `src/` except `fa_bridge.h`, `kernels/api.h` | `kernels/*.cuh/*.cu/*.h` (other than `api.h`), `fa_bridge/*`, `tests/*`, `third_party/*` |
| **B — Dense kernels** | ActQ8 format, RMSNorm/quant, TQ1_0 decode GEMV (QKV, O), TQ1_0 dense GEMM, Q4_K LM-head GEMV; all sm_61 `__dp4a`/digit-extraction machinery | `kernels/common.cuh`, `actq8.h`, `norm.{h,cu}`, `tq1.h`, `tq1_gemv.cu`, `tq1_gemm.cu`, `q4k.h`, `q4k_gemv.cu` | `src/*`, `router*`, `moe*`, `attn_post*`, `mask*`, `fa_bridge/*`, `tests/*`, `CMakeLists.txt` |
| **C — MoE kernels** | Fused decode router, prefill router GEMM, top-8/softmax/renorm, sort/tile planning, decode gate+up & down, grouped prefill gate+up/down/reduce, `MoEMeta` layout | `kernels/router.h`, `router.cu`, `moe.h`, `moe_decode.cu`, `moe_prefill.cu` | `src/*`, `common.cuh`/`tq1*`/`q4k*`/`norm*`/`actq8.h` (B's), `attn_post*`/`mask*`/`fa_bridge/*` (D's), `tests/*`, `CMakeLists.txt` |
| **D — Attention** | FA bridge (descriptor construction, ggml context/pool lifetime, plan), `attn_post` kernel, mask kernels | `src/fa_bridge.h`, `fa_bridge/maple_fa_bridge.cu`, `kernels/attn_post.{h,cu}`, `kernels/mask.{h,cu}` | every other file, including `third_party/*` (never patch upstream) |
| **E — Verification** | CPU reference, kernel/model unit tests, llama.cpp reference harness, comparison and benchmark scripts, tolerance/benchmark reports | everything under `tests/` | `src/*`, `kernels/*`, `fa_bridge/*`, `third_party/*`, root `CMakeLists.txt` (requests changes to A) |

### 8.3 Dependency and integration rules

```
            (read-only GGUF + llama.cpp sm_61 FA)
                              │
   ┌───────────────┬──────────┴─────────┬────────────────┐
   ▼               ▼                    ▼                ▼
 [B] actq8,     [C] router/moe     [D] fa_bridge,    [A] gguf, config, weights,
 norm, tq1,     (uses ActQ8;        attn_post, mask   workspace, kv, engine shell
 q4k            needs top8 types)                     (calls B/C/D APIs)
   └───────────────┴────────────────────┴────────────────┘
                              │
                              ▼
                    [E] tests, refs, benches
```

- **Header-first start:** on day 1 each owner creates their §9 headers
  exactly as specified (declarations + structs + constants; empty or
  minimal bodies where needed for compilation). E writes tests against
  those headers and a standalone scalar reference, so test expectations
  exist before kernels.
- **B before C/A for shared primitives:** C's MoE kernels reuse B's
  `common.cuh` helpers only after B publishes a tested revision of
  `common.cuh` (first integration point). Until then C may carry a local
  copy guarded by a TODO; the local copy is deleted at integration.
  `common.cuh` APIs used by C are limited to the §9.2 contract:
  `build_trit_lut`, `tq1_pack_digits`, `stage_rows_tq1`, `warp_sum`,
  `warp_max`, and `quantize_group_to_actq8`. (`Tq1RowBlock`, the
  128-thread/16-row GEMV body in `tq1_gemv.cu`, is B-private; C's MoE
  kernels use 256-thread blocks with 32 rows for gate/up and 128-thread
  blocks with 16 rows for down, calling `tq1_pack_digits` and
  `stage_rows_tq1` directly.)
- **A integrates the schedule:** `model.cpp` is the only place that
  assembles per-layer launch sequences; kernel files expose only the
  launch functions in §9. A owns all n_kv computation, chunking, and
  `Engine` state.
- **D's bridge is special:** `fa_bridge/maple_fa_bridge.cu` is added to
  the upstream `ggml-cuda` target via `CMakeLists.txt` (A's file, D's
  source). D must not edit upstream. If upstream symbols are missing,
  D and A change only `fa_bridge/*` and CMake.
- **E's llama reference is never linked into the engine.** It builds as a
  separate executable in `tests/llama_ref/` from the already-vendored
  tree, so engine binaries do not link `llama`/`ggml` graph code.
- **Integration cadence:** each agent must keep its owned translation
  units compiling against the frozen headers; A runs the first full link
  once B's dense decode kernels and D's bridge are callable (C can return
  stub router/MoE outputs until then, test-only, never committed). No
  agent edits another's file: failures are sent as a contract/bug report
  to the owner or fixed in one's own code.

### 8.4 Boundary between engine code and vendored ggml-cuda

- `CMakeLists.txt` adds `third_party/llama.cpp/ggml` and adds
  `fa_bridge/maple_fa_bridge.cu` + include dir `fa_bridge/` to the
  `ggml-cuda` target. `maple_core`/`maple_kernels` link `ggml-cuda` and
  `ggml` (plus CUDA runtime) and include `src/fa_bridge.h`.
- No file in `third_party/` is modified; the pinned commit is part of the
  build's reproducibility contract (`tests/test_manifest.cpp` records the
  expected commit and `ggml` tensor/type behavior tests catch drift).
- `kernels/*` and `src/*` never include `ggml.h` or `ggml-cuda` headers
  (only `fa_bridge/maple_fa_bridge.cu` and `src/fa_bridge.h`'s
  implementation do), keeping all sm_61 engine kernels independent of
  upstream changes.

---

## 9. C++ header interfaces (frozen contracts)

All engine code lives in `namespace maple`. Headers are C++17, self-contained
(`#pragma once` + their includes), and use exceptions nowhere: fallible
operations take `std::string* err` and return `bool` / `nullptr` / a
pointer. CUDA launches return `void`; `model.cpp` calls
`cudaGetLastError()` after each engine launch in debug mode. The
declarations below are the exact contract each owner implements; comments
carry layout/precondition semantics that callers may rely on.

### 9.1 Core headers (`src/`, owner A except `fa_bridge.h` owner D)

**`src/config.h`**

```cpp
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace maple {

using TokenId = int32_t;

constexpr int kNumLayers       = 24;
constexpr int kHiddenSize      = 2048;
constexpr int kNumHeads        = 16;
constexpr int kNumKvHeads      = 4;
constexpr int kHeadDim         = 128;
constexpr int kExpertFfn       = 512;
constexpr int kNumExperts      = 256;
constexpr int kNumExpertsUsed  = 8;
constexpr int kVocabSize       = 151936;
constexpr int kRopeRotDims     = 64;
constexpr int kSlidingWindow   = 512;
constexpr int kSlidingRing     = 1024;
constexpr int kKvHalfSlotBytes = 288;   // one K (or V) slot: 4 heads x 128 vals at 0.5625 B
constexpr int kKvSlotBytes     = 576;   // K + V per position per layer
constexpr int kDefaultMaxCtx   = 65536;
constexpr int kMaxPrefillChunk = 512;

struct LayerConfig {
    bool  sliding;         // true = sliding_attention (partial RoPE); false = full_attention (no RoPE)
    float swiglu_clamp;    // 7.0f
};

struct ModelConfig {
    int n_layer = 0;
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_ff_exp = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_vocab = 0;
    int rope_n_rot = 0;
    int sliding_window = 0;
    int max_context = kDefaultMaxCtx;   // set by EngineOptions before planning
    int bos_id = -1;
    int eos_id = -1;
    bool add_bos_token = false;
    bool norm_topk_prob = true;
    float rope_theta = 0.0f;
    float rms_eps = 1e-6f;
    float attn_scale = 0.08838834764831845f;
    std::vector<LayerConfig> layers;    // size == n_layer

    // Reads metadata (maple.*, general.*, tokenizer.ggml.* ids) from the GGUF.
    // Validates all fixed dimensions above and the sliding pattern
    // {3,7,11,15,19,23} = full; returns false with a message otherwise.
    static bool load(const std::string& gguf_path, ModelConfig* out, std::string* err);
    bool validate(std::string* err) const;
};

} // namespace maple
```

**`src/gguf.h`**

```cpp
#pragma once
#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace maple {

class GgufFile {
public:
    struct Tensor {
        std::string name;
        uint32_t type = 0;          // ggml_type id as stored (34 = TQ1_0 in this fork, 12 = Q4_K, 1 = F16, 0 = F32)
        uint32_t n_dims = 0;
        int64_t  ne[4] = {1, 1, 1, 1};
        uint64_t offset = 0;        // relative to data_start()
        uint64_t nbytes = 0;
    };

    ~GgufFile();
    GgufFile(GgufFile&&) noexcept;
    GgufFile& operator=(GgufFile&&) noexcept;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    // Opens and mmaps the file read-only, validates magic/version, parses all
    // metadata and tensor infos; computes data_start() aligned to general.alignment.
    static std::unique_ptr<GgufFile> open(const std::string& path, std::string* err);

    const std::string& path() const;
    const uint8_t* map() const;                 // whole mapping
    size_t size() const;
    uint64_t data_start() const;
    const Tensor* find(const char* name) const; // nullptr if absent
    const std::vector<Tensor>& tensors() const;
    const uint8_t* tensor_data(const Tensor& t) const; // map() + data_start() + t.offset

    // Metadata accessors. Return false if the key is absent or the stored type
    // cannot be represented. Arrays accept scalar-element arrays (for
    // get_bool_array: GGUF BOOL, UINT8, INT8, UINT32, INT32).
    bool get_u32(const char* key, uint32_t* out) const;
    bool get_i32(const char* key, int32_t* out) const;
    bool get_f32(const char* key, float* out) const;
    bool get_bool(const char* key, bool* out) const;
    bool get_string(const char* key, std::string* out) const;
    bool get_u32_array(const char* key, std::vector<uint32_t>* out) const;
    bool get_f32_array(const char* key, std::vector<float>* out) const;
    bool get_bool_array(const char* key, std::vector<uint8_t>* out) const; // 0/1 per element
    bool get_string_array(const char* key, std::vector<std::string>* out) const;

private:
    GgufFile();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maple
```

**`src/weights.h`**

```cpp
#pragma once
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "config.h"
#include "gguf.h"
#include "router.h"      // RouterFormat

namespace maple {

constexpr uint64_t kExpertSliceBytes = 56623104ull; // 54 MiB: one [512,2048] or [2048,512] TQ1_0 matrix slice

struct LayerWeights {
    const float* attn_norm;     // [2048] F32
    const float* ffn_norm;      // [2048] F32
    const float* attn_q_norm;   // [128]  F32
    const float* attn_k_norm;   // [128]  F32
    const void*  attn_q;        // TQ1_0 [2048][2048], row-major [out][in]
    const void*  attn_k;        // TQ1_0 [512][2048]
    const void*  attn_v;        // TQ1_0 [512][2048]
    const void*  attn_output;   // TQ1_0 [2048][2048]
    const void*  router;        // F32 [256][2048] or F16 [256][2048] (per ModelWeights::router_format)
    const void*  gate_exps;     // TQ1_0 [256][512][2048]; expert e at + e*kExpertSliceBytes
    const void*  up_exps;       // TQ1_0 [256][512][2048]
    const void*  down_exps;     // TQ1_0 [256][2048][512]
};

struct ModelWeights {
    const uint16_t* token_embd_host; // host mmap, F16 [151936][2048] (never uploaded to GPU)
    const void*     lm_head;         // Q4_K [151936][2048], GPU
    const float*    output_norm;     // [2048] F32, GPU
    LayerWeights    layers[kNumLayers];
    RouterFormat    router_format = RouterFormat::FP32;
};

struct WeightPlan {
    uint64_t total_bytes = 0;        // GPU bytes for all uploaded tensors
    uint64_t lm_head_bytes = 0;
    uint64_t layers_bytes = 0;
};

WeightPlan plan_weights(const ModelConfig& cfg, RouterFormat fmt);

// cudaMalloc's the weight arena, uploads every tensor except token_embd
// (router FP16 variant is converted on the host from the mmap in chunks),
// fills `out`, and synchronizes the copy. On failure frees the arena.
bool upload_weights(const GgufFile& gguf, const ModelConfig& cfg, RouterFormat fmt,
                    uint8_t** device_arena, ModelWeights* out, std::string* err);
void free_weights(uint8_t* device_arena);

} // namespace maple
```

**`src/kv_cache.h`**

```cpp
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "config.h"

namespace maple {

struct KvCachePlan {
    int full_slots = 65536;
    int sliding_slots = 1024;
    int slot_bytes = kKvSlotBytes;       // 576 (K: 288, V: 288)
    uint64_t full_layer_bytes = 0;       // 65536 * 576 = 36 MiB
    uint64_t sliding_layer_bytes = 0;    // 1024 * 576 = 0.5625 MiB
    uint64_t full_bytes = 0;             // 6 layers
    uint64_t sliding_bytes = 0;          // 18 layers
    uint64_t total_bytes = 0;            // 226.125 MiB for this model
};

KvCachePlan plan_kv_cache(const ModelConfig& cfg);

struct KvLayerView {
    void* k = nullptr;   // [n_slots][4 heads][4 blocks] block_q4_0, slot stride 288 B
    void* v = nullptr;   // same layout
    int   n_slots = 0;   // 65536 (full) or 1024 (sliding ring)
    int   layer = 0;
    bool  sliding = false;
};

class HybridKvCache {
public:
    static HybridKvCache* create(const ModelConfig& cfg, std::string* err); // cudaMemset(0) both arenas
    ~HybridKvCache();
    KvLayerView layer(int l) const;       // 0 <= l < n_layer
    const KvCachePlan& plan() const;
private:
    HybridKvCache();
    struct Impl;
    Impl* impl_;
};

// Runtime n_kv passed to FA for `n_positions` keys written so far:
// ceil256(n_positions) clamped to [256, n_slots] (n_slots = 1024 sliding / 65536 full).
int kv_runtime_len(int n_positions, bool sliding);

} // namespace maple
```

**`src/workspace.h`**

```cpp
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "config.h"
#include "weights.h"
#include "kv_cache.h"
#include "kernels/actq8.h"
#include "kernels/router.h"

namespace maple {

constexpr uint64_t kFaRegionBytes        = 132ull * 1024 * 1024; // attn_out 4 MiB + pad + F16 K 64 MiB + F16 V 64 MiB
constexpr uint64_t kFaPoolReserveBytes   = 8ull * 1024 * 1024;   // unallocated headroom for the FA bridge's ggml pool
constexpr uint64_t kHostStateReserveBytes = 1ull * 1024 * 1024;  // accounting line for engine state (host/device glue)

struct Workspace {
    float*    hidden_a = nullptr;       // [512][2048] F32
    float*    hidden_b = nullptr;       // [512][2048] F32
    float*    x_norm = nullptr;         // [512][2048] F32
    float*    qkv = nullptr;            // [512][3072] F32 (also prefill router logits scratch)
    float*    q_f32 = nullptr;          // [512][2048] F32, layout [t][16][128]
    float*    attn_out = nullptr;       // == fa_region + 0; layout [t][16][128], max 4 MiB
    uint8_t*  fa_extra = nullptr;       // == fa_region + 4 MiB (max-case K start); 128 MiB F16 K/V scratch, offsets derived by bridge
    size_t    fa_region_bytes = 0;      // kFaRegionBytes
    ActQ8*    x_q8 = nullptr;           // [512][64]
    ActQ8*    moe_act = nullptr;        // [4096][16]
    float*    expert_out = nullptr;     // [4096][2048] F32
    float*    logits = nullptr;         // [151936] F32
    MoEMeta*  moe_meta = nullptr;       // 256 KiB, zero-initialized at create (router_counter == 0)
    uint16_t* mask_full = nullptr;      // [512][65536] F16
    uint16_t* mask_sliding = nullptr;   // [512][1024] F16

    // Allocated GPU bytes of the scratch buffers above (one cudaMalloc; attn_out
    // is contiguous with fa_extra). Excludes kFaPoolReserveBytes / state line.
    static uint64_t compute_bytes(const ModelConfig& cfg);
    static bool create(const ModelConfig& cfg, Workspace* out, std::string* err);
    void destroy();
};

struct MemoryPlan {
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_alloc_bytes = 0;   // Workspace::compute_bytes
    uint64_t fa_pool_reserve_bytes = kFaPoolReserveBytes;
    uint64_t state_bytes = kHostStateReserveBytes;
    uint64_t total_bytes = 0;           // sum of the five lines above
};

// Total for the default model: 4644.658 MiB FP32 router / 4620.658 MiB FP16 router.
MemoryPlan plan_memory(const ModelConfig& cfg, RouterFormat fmt);

} // namespace maple
```

**`src/host_embed.h`**

```cpp
#pragma once
#include <cstdint>
#include <string>
#include "config.h"
#include "gguf.h"

namespace maple {

class HostEmbedding {
public:
    // Locates blk-independent token_embd.weight in the mmap; validates F16,
    // ne = {2048, 151936}; stores base pointer and strides.
    static bool create(const GgufFile& gguf, const ModelConfig& cfg, HostEmbedding* out, std::string* err);

    const uint16_t* row_f16(TokenId id) const;  // id in [0, n_vocab)
    // Converts n rows F16 -> F32 into dst_host (row-major [n][2048], 8 KiB/row).
    // dst_host is host memory (the caller's pinned staging buffer).
    void gather_f32(const TokenId* ids, int n_tokens, float* dst_host) const;

    uint64_t bytes() const;  // visible host mapping bytes of the embedding table (593.5 MiB)
private:
    const uint16_t* base_ = nullptr;
    int n_vocab_ = 0;
    int n_embd_ = 0;
};

} // namespace maple
```

**`src/tokenizer.h`**

```cpp
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "config.h"
#include "gguf.h"

namespace maple {

class Tokenizer {
public:
    // Reads tokenizer.ggml.model/tokens/token_type/merges/bos/eos metadata.
    static bool load(const GgufFile& gguf, int n_vocab, Tokenizer* out, std::string* err);
    // GPT-2 BPE with Qwen2-style pre-tokenization. No BOS is added unless the
    // caller prepends config.bos_id manually (add_bos_token == false for Maple).
    bool encode(const std::string& text, std::vector<TokenId>* ids, std::string* err) const;
    std::string decode(const TokenId* ids, int n) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maple
```

**`src/sampler.h`**

```cpp
#pragma once
#include <cstdint>
#include "config.h"

namespace maple {

struct SamplerOptions {
    float    temperature = 0.0f;   // 0 => greedy (argmax, ties lowest id)
    int      top_k = 0;            // 0 => disabled
    float    top_p = 1.0f;
    float    min_p = 0.0f;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
};

class Sampler {
public:
    static TokenId argmax(const float* logits, int n_vocab);
    // Operates on the F32 host logits buffer; updates *rng_state (xorshift64*).
    static TokenId sample(const float* logits, int n_vocab, const SamplerOptions& opt, uint64_t* rng_state);
};

} // namespace maple
```

**`src/engine.h`**

```cpp
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <cuda_runtime.h>
#include "config.h"
#include "router.h"      // RouterFormat

namespace maple {

struct EngineOptions {
    std::string  model_path;                 // GGUF file
    RouterFormat router_format = RouterFormat::FP32;
    int          max_context = kDefaultMaxCtx; // <= 65536; sizes KV, masks, and FA planning
    bool         debug_sync = false;         // synchronize + check after every launch
    bool         print_memory = false;       // print MemoryPlan to stderr
};

struct MemoryReport {
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_alloc_bytes = 0;
    uint64_t fa_pool_reserve_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t total_bytes = 0;                // must match MemoryPlan::total_bytes
    uint64_t free_vram_at_init_bytes = 0;    // cudaMemGetInfo free before allocation
    uint64_t free_vram_after_init_bytes = 0; // cudaMemGetInfo free after all init
};

class Engine {
public:
    static std::unique_ptr<Engine> create(const EngineOptions& opt, std::string* err);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void reset();                            // n_past = 0; no buffer clearing needed
    int  n_past() const;

    // Runs the prompt tokens at positions [pos0, pos0 + n_tokens), internally
    // splitting into chunks of <= 512; requires pos0 == n_past() and
    // pos0 + n_tokens <= max_context. Head is evaluated only on the final token
    // of the final chunk; host_logits() then holds its F32 logits.
    bool prefill(const TokenId* tokens, int n_tokens, int pos0, std::string* err);

    // Runs one token at position pos == n_past(); host_logits() holds its F32 logits.
    bool decode(TokenId token, int pos, std::string* err);

    const float* host_logits() const;        // [n_vocab], valid after prefill/decode
    const ModelConfig& config() const;
    const MemoryReport& memory_report() const;
    cudaStream_t stream() const;             // engine's single main stream
    bool synchronize(std::string* err) const;

private:
    Engine();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maple
```

`src/model.h` is A-private (declares `struct ModelRunner` used only by
`engine.cpp`); it is intentionally not a cross-agent contract. Its
implementation is the literal schedule of §6.1/§6.2 and is the **only**
caller of the kernel launch functions below.

**`src/fa_bridge.h`** (owner D)

```cpp
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>

namespace maple {

struct FaParams {
    const float*    q;               // q_f32: memory [n_tokens][16][128] F32
    const void*     k_cache;         // KvLayerView::k: [n_slots][4][4] block_q4_0
    const void*     v_cache;         // KvLayerView::v: same layout
    int             n_kv;            // runtime KV length; multiple of 256 (kv_runtime_len)
    const uint16_t* mask;            // row-major F16 [n_tokens][n_kv], 0 valid / 0xFBFF masked
    int             n_tokens;        // 1..512
    float*          out;             // attn_out (== fa_region + 0); F32 [n_tokens][16][128]
    size_t          fa_region_bytes; // contiguous bytes available from out (>= plan().required_region_bytes)
    float           scale;           // cfg.attn_scale = 1/sqrt(128)
};

struct FaLaunchInfo {
    int    kernel_kind = 0;              // 0 = vec (n_tokens <= 2), 1 = tile (n_tokens >= 3)
    bool   used_f16_scratch = false;     // true for tile
    size_t required_region_bytes = 0;    // n_tokens*8192 (+ pad128 + n_kv*2048 when tile)
};

class FaBridge {
public:
    static FaBridge* create(cudaStream_t stream, std::string* err); // binds ggml context to engine stream; no stream ownership
    ~FaBridge();
    FaBridge(const FaBridge&) = delete;
    FaBridge& operator=(const FaBridge&) = delete;

    bool supported() const;                          // ggml_cuda_flash_attn_ext_supported for Q4_0/Q4_0 D=128
    FaLaunchInfo plan(int n_tokens, int n_kv) const;
    // Validates p, builds stack ggml_tensor descriptors, enqueues FA on the bound
    // stream. No host synchronization; returns false (with err) on contract violation.
    bool run(const FaParams& p, std::string* err);
    // Synchronizes the stream, releases ggml pool buffers, nulls the borrowed stream
    // so ~ggml_backend_cuda_context does not destroy it. Idempotent; call before stream destroy.
    void shutdown();
private:
    FaBridge();
    struct Impl;
    Impl* impl_;
};

} // namespace maple
```

### 9.2 Kernel headers (`kernels/`)

**`kernels/actq8.h`** (owner B)

```cpp
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace maple {

constexpr int kActGroup       = 32;
constexpr int kActGroups2048  = 64;   // 2048 / 32
constexpr int kActGroups512   = 16;   // 512 / 32

// Quantized activation: 32 int8 values with FP32 scale and int32 zero-point
// sum, used as the __dp4a operand for TQ1_0 and Q4_K weights.
struct alignas(8) ActQ8 {
    float   d;       // max(|v|) / 127.0f (0 if all zero)
    int32_t sum;     // sum of x[0..31]
    int8_t  x[32];   // round(v / d), clamped to [-127, 127]
};
static_assert(sizeof(ActQ8) == 40, "ActQ8 layout is a kernel ABI");

} // namespace maple
```

**`kernels/common.cuh`** (owner B; device-only header included by B/C
`.cu` files, not by A's C++ translation units)

```cpp
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include "actq8.h"

namespace maple::dev {

// Writes the 256-entry shared LUT mapping a TQ1_0 base-3 byte q to its five
// 2-bit trits (digit d at bits 2d..2d+1, d=0 most significant). Cooperative:
// call with the whole block, tid < 256, followed by __syncthreads().
__device__ __forceinline__ void build_trit_lut(uint16_t* lut);

// Packs the four int8 trits (values 0,1,2, byte 0 = lowest) for digit
// `digit` in 0..4 from the 4 consecutive qs bytes in w, using `lut`.
__device__ __forceinline__ uint32_t tq1_pack_digits(uint32_t w, int digit, const uint16_t* lut);

// Stages `rows` weight rows, each `blocks` TQ1_0 blocks starting at `src`
// with global row stride `src_row_stride_bytes` (e.g. 432 for K=2048, 108
// for K=512, or 432 with blocks=1 + src=b*54 for a gate/up K-block slab),
// into padded shared slots at
//   dst[row*(blocks*64 + 32) + b*64 + 0..53].
// Uses 16-bit global loads (54-byte blocks are only 2-byte aligned).
// All threads of the block participate; no sync is performed inside.
__device__ __forceinline__ void stage_rows_tq1(uint8_t* dst, const uint8_t* src,
                                               int rows, int blocks,
                                               int src_row_stride_bytes);

__device__ __forceinline__ float warp_sum(float v);   // full-warp shfl_xor butterfly
__device__ __forceinline__ float warp_max(float v);

// One 32-value group, one value per lane (lane i holds v_i). Computes
// d = warp_max(|v|)/127, q_i = clamp(__float2int_rn(v_i/d), -127, 127),
// sum = warp_sum(q_i), and lane 0 writes d/sum; all lanes write their q byte.
__device__ __forceinline__ void quantize_group_to_actq8(float v, ActQ8* dst);

} // namespace maple::dev
```

**`kernels/norm.h`** (owner B)

```cpp
#pragma once
#include <cuda_runtime.h>
#include "actq8.h"

namespace maple {

// RMSNorm over rows of x [n_tokens][2048] with weight w [2048], eps = 1e-6f,
// writing x_norm [n_tokens][2048] F32 (may be nullptr) and x_q8 [n_tokens][64].
void launch_rmsnorm_actq8(const float* x, const float* w, float* x_norm, ActQ8* out_q8,
                          int n_tokens, cudaStream_t stream);

// Quantizes x [n_tokens][2048] to out_q8 [n_tokens][64] (no norm).
void launch_actq8(const float* x, ActQ8* out_q8, int n_tokens, cudaStream_t stream);

// Final norm for the LM head: hidden_last [2048] + output_norm [2048] ->
// out_q8 [64] (workspace x_q8 row 0).
void launch_output_norm_actq8(const float* hidden_last, const float* output_norm,
                              ActQ8* out_q8, cudaStream_t stream);

} // namespace maple
```

**`kernels/tq1.h`** (owner B)

```cpp
#pragma once
#include <cuda_runtime.h>
#include "actq8.h"

namespace maple {

// ---- decode (batch 1) ----------------------------------------------------

// RMSNorm(hidden) + TQ1_0 QKV GEMV -> qkv[3072] = [Q(2048) | K(512) | V(512)].
struct QkvDecodeParams {
    const float* hidden;     // [2048] (hidden_a row)
    const float* attn_norm;  // [2048]
    const void*  w_q;        // TQ1_0 [2048][2048]
    const void*  w_k;        // TQ1_0 [512][2048]
    const void*  w_v;        // TQ1_0 [512][2048]
    float*       qkv;        // [3072]
};
void launch_rmsnorm_qkv_decode(const QkvDecodeParams& p, cudaStream_t stream);

// ActQ8(attn_out) recomputed per block + TQ1_0 O GEMV + residual add.
struct ODecodeParams {
    const float* attn_out;   // [2048] F32 (attn_out row)
    const void*  w_o;        // TQ1_0 [2048][2048]
    const float* residual;   // [2048] (hidden_a row)
    float*       out;        // [2048] (hidden_b row)
};
void launch_o_gemv_residual_decode(const ODecodeParams& p, cudaStream_t stream);

// ---- prefill (n_tokens <= 512) -----------------------------------------

// Batched TQ1_0 QKV GEMM: qkv[t][3072] from x_q8[t][64].
void launch_qkv_gemm(const ActQ8* x_q8, int n_tokens,
                     const void* w_q, const void* w_k, const void* w_v,
                     float* qkv, cudaStream_t stream);

// Batched TQ1_0 O GEMM + residual: out[t][2048] = x_q8[t] * w_o^T + residual[t][2048].
void launch_o_gemm_residual(const ActQ8* x_q8, int n_tokens,
                            const void* w_o, const float* residual, float* out,
                            cudaStream_t stream);

} // namespace maple
```

**`kernels/q4k.h`** (owner B)

```cpp
#pragma once
#include <cuda_runtime.h>
#include "actq8.h"

namespace maple {

constexpr int kLmHeadRows = 151936;
constexpr int kLmHeadK    = 2048;

// logits[row] = dot(Q4_K head[row][2048], ActQ8 x_q8[64]).
void launch_lm_head_q4k(const ActQ8* x_q8, const void* lm_head, float* logits,
                        cudaStream_t stream);

} // namespace maple
```

**`kernels/attn_post.h`** (owner D)

```cpp
#pragma once
#include <cuda_runtime.h>

namespace maple {

// One block per token. Applies per-head Q/K RMSNorm (weights [128]), partial
// RoPE on dims [0, rope_n_rot) when apply_rope, writes Q F32 [n_tokens][16][128]
// to q_f32, and quantizes K/V to block_q4_0 into the layer cache at slot
// `pos` (full) or `pos & 1023` (sliding). No bias.
struct AttnPostParams {
    const float* qkv;         // [n_tokens][3072] = Q(2048)|K(512)|V(512)
    const float* q_norm;      // [128] attn_q_norm
    const float* k_norm;      // [128] attn_k_norm
    float*       q_f32;       // [n_tokens][16][128] F32 (FA Q layout)
    void*        k_cache;     // layer K base [n_slots][4][4] block_q4_0
    void*        v_cache;     // layer V base
    int          n_tokens;    // 1..512
    int          p0;          // position of token 0 of this call
    int          n_slots;     // 65536 (full) or 1024 (sliding ring)
    bool         sliding;     // true: ring slot = pos & 1023
    bool         apply_rope;  // == sliding for Maple
    int          rope_n_rot;  // 64 (rotated dims; rotate_half pairs (j, j+32), j < 32)
    float        rope_theta;  // 10000.0f
    float        eps;         // 1e-6f
};
void launch_attn_post(const AttnPostParams& p, cudaStream_t stream);

} // namespace maple
```

**`kernels/mask.h`** (owner D)

```cpp
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace maple {

constexpr uint16_t kMaskValidF16 = 0x0000u; // +0.0
constexpr uint16_t kMaskNegF16   = 0xFBFFu; // -65504.0 (HALF_MAX_HALF), added to masked logits

// mask is F16 row-major [n_tokens][n_kv]; element [t][s] at mask[t*n_kv + s].
// Full layers (contiguous cache): valid iff s <= p0 + t && s < max_context && s < n_kv.
void launch_fill_mask_full(uint16_t* mask, int n_tokens, int n_kv, int p0, int max_context,
                           cudaStream_t stream);

// Sliding layers (ring cache): p = p0 + t; d = (p - s) & 1023;
// valid iff d <= 511 && d <= p && s < n_kv.
void launch_fill_mask_sliding(uint16_t* mask, int n_tokens, int n_kv, int p0,
                              cudaStream_t stream);

} // namespace maple
```

**`kernels/router.h`** (owner C)

```cpp
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "actq8.h"

namespace maple {

enum class RouterFormat : int {
    FP32 = 0,         // GGUF-native F32 weights, F32 accumulation
    F16_F32Accum = 1, // weights rounded to F16 at load, converted to F32 and accumulated in F32
};

constexpr int kMoeTopK       = 8;
constexpr int kMoeNumExperts = 256;
constexpr int kMoeMaxTokens  = 512;
constexpr int kMoeMaxAssign  = kMoeMaxTokens * kMoeTopK; // 4096
constexpr int kMoeTileM      = 8;
constexpr int kMoeMaxTiles   = 768; // 512 + 256

struct MoETile {
    uint16_t expert;        // 0..255
    uint16_t assign_start;  // first assignment index (0..4095)
    uint16_t count;         // 1..8
    uint16_t pad;
};

// Shared device metadata for router (decode) and MoE prefill/decode kernels.
// Allocated zero-initialized inside Workspace; router_counter returns to 0
// after every decode router launch.
struct alignas(256) MoEMeta {
    float    router_logits[kMoeNumExperts];      // decode router logits
    int32_t  router_counter;                     // decode completion counter (reset by last block)
    int32_t  pad0;
    int32_t  top8_ids[kMoeMaxAssign];            // [t*8 + k]: expert ids, descending logit, ties lower id first
    float    top8_w[kMoeMaxAssign];              // [t*8 + k]: softmax weights renormalized over the top-8
    int32_t  expert_offset[kMoeNumExperts + 1];  // prefix sums of assignment counts
    uint16_t assign_token[kMoeMaxAssign];        // assignment index -> token t
    uint16_t tok_slot_to_assign[kMoeMaxAssign];  // [t*8 + k] -> assignment index
    MoETile  tiles[kMoeMaxTiles];                // [0, num_tiles)
    int32_t  num_tiles;
    uint8_t  reserved[262144 - 57360];           // pads to exactly 0.25 MiB (scratch budget line)
};
static_assert(sizeof(MoEMeta) == 262144, "MoEMeta is the 0.25 MiB metadata budget line");

struct RouterDecodeParams {
    const float* hidden;     // [2048] (hidden_b row)
    const float* ffn_norm;   // [2048]
    const void*  router_w;   // [256][2048] F32 or F16 (format)
    ActQ8*       x_q8_out;   // [64] quantized RMSNorm(hidden)
    MoEMeta*     meta;       // writes router_logits, top8_ids[0..7], top8_w[0..7]; resets router_counter
    RouterFormat format;
};
void launch_router_fused_decode(const RouterDecodeParams& p, cudaStream_t stream);

// Prefill router GEMM: logits_out[t][256] = x_norm[t][2048] * router_w^T.
// x_norm is [n_tokens][2048] F32; logits_out is the qkv scratch buffer.
void launch_router_gemm_prefill(const float* x_norm, int n_tokens,
                                const void* router_w, RouterFormat format,
                                float* logits_out, cudaStream_t stream);

} // namespace maple
```

**`kernels/moe.h`** (owner C)

```cpp
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "actq8.h"
#include "router.h"

namespace maple {

// Host-computable upper bound on tiles emitted by k_moe_plan_prefill:
// min(8*T, T + 256); 768 at T = 512.
inline int moe_max_tiles(int T) {
    if (T <= 0) return 0;
    const int a = kMoeTopK * T;
    const int b = T + kMoeNumExperts;
    return a < b ? a : b;
}

// ---- decode (batch 1, top-8 in meta->top8_ids[0..7] / top8_w[0..7]) -------

struct MoeGateUpDecodeParams {
    const ActQ8*   x_q8;       // [64] (RMSNorm(hidden_b) ActQ8)
    const void*    gate_exps;  // TQ1_0 [256][512][2048]
    const void*    up_exps;    // TQ1_0 [256][512][2048]
    const MoEMeta* meta;       // top8_ids[0..7], top8_w[0..7]
    ActQ8*         moe_act;    // [8][16] weighted SwiGLU activation per selected expert
    float          clamp;      // 7.0f
};
void launch_moe_gate_up_decode(const MoeGateUpDecodeParams& p, cudaStream_t stream);

struct MoeDownDecodeParams {
    const ActQ8*   moe_act;    // [8][16]
    const void*    down_exps;  // TQ1_0 [256][2048][512]
    const MoEMeta* meta;       // top8_ids[0..7], top8_w[0..7]
    const float*   residual;   // [2048] (hidden_b row)
    float*         out;        // [2048] (hidden_a row)
};
void launch_moe_down_decode(const MoeDownDecodeParams& p, cudaStream_t stream);

// ---- prefill (n_tokens <= 512) -------------------------------------------

// Reads router_logits [T][256]; fills top8_ids/w, expert_offset, assign_token,
// tok_slot_to_assign, tiles[], num_tiles in meta (router_counter untouched).
void launch_moe_plan_prefill(const float* router_logits, int T, MoEMeta* meta,
                             cudaStream_t stream);

// Grid: (16, moe_max_tiles(T)); blocks with blockIdx.y >= meta->num_tiles exit.
void launch_moe_gate_up_prefill(const void* gate_exps, const void* up_exps,
                                const ActQ8* x_q8, const MoEMeta* meta, ActQ8* moe_act,
                                int T, float clamp, cudaStream_t stream);

// Grid: (64, moe_max_tiles(T)); writes expert_out[assignment][2048].
void launch_moe_down_prefill(const void* down_exps, const ActQ8* moe_act,
                             const MoEMeta* meta, float* expert_out, int T,
                             cudaStream_t stream);

// Grid: (T); out[t][2048] = residual[t][2048] + sum_{k=0..7} expert_out[tok_slot_to_assign[t*8+k]][2048].
void launch_moe_reduce_residual(const float* expert_out, const MoEMeta* meta,
                                const float* residual, float* out, int T,
                                cudaStream_t stream);

} // namespace maple
```

**`kernels/api.h`** (owner A; includes only). `common.cuh` is device-only
and uses CUDA intrinsics, so it is included only under `__CUDACC__`;
`model.cpp` (plain C++) gets only the launcher headers.

```cpp
#pragma once
#if defined(__CUDACC__)
#include "common.cuh"
#endif
#include "actq8.h"
#include "norm.h"
#include "tq1.h"
#include "q4k.h"
#include "attn_post.h"
#include "mask.h"
#include "router.h"
#include "moe.h"
```

### 9.3 Workspace-to-kernel parameter mapping (single source of truth)

| Kernel | Pointer fields | Comes from |
|---|---|---|
| `launch_rmsnorm_qkv_decode` | `hidden = hidden_a + pos*2048`, `qkv = qkv`, weights | `Workspace`, `ModelWeights` |
| `launch_attn_post` | `qkv`, `q_f32`, `KvLayerView{l}.k/v`, `n_slots`, `p0 = pos`, `n_tokens = 1` | `Workspace`, `HybridKvCache` |
| `FaBridge::run` | `q = q_f32`, `k/v = KvLayerView{l}`, `n_kv = kv_runtime_len(pos+1, sliding)`, `mask = mask_full/sliding`, `out = attn_out`, `fa_region_bytes = kFaRegionBytes` | `HybridKvCache`, `Workspace` |
| `launch_o_gemv_residual_decode` | `attn_out`, `hidden_a + pos*2048`, `hidden_b + pos*2048` | `Workspace` |
| `launch_router_fused_decode` | `hidden_b + pos*2048`, `x_q8`, `moe_meta` | `Workspace` |
| `launch_moe_gate_up_decode` | `x_q8`, `moe_meta`, `moe_act` | `Workspace` |
| `launch_moe_down_decode` | `moe_act`, `moe_meta`, `hidden_b + pos*2048`, `hidden_a + pos*2048` | `Workspace` |
| prefill dense | `x_norm`, `x_q8`, `qkv`, `q_f32`, `attn_out`, `hidden_a`, `hidden_b` rows `0..T-1` | `Workspace` |
| `launch_moe_plan_prefill` | `router_logits = qkv` (after O GEMM and norms, before next layer QKV), `moe_meta` | `Workspace` |
| grouped MoE prefill | `x_q8` (normed FFN input), `moe_act`, `expert_out`, `moe_meta`, `hidden_b`, `hidden_a` | `Workspace` |
| `launch_output_norm_actq8` | `hidden_a + (T-1)*2048` (decode: `hidden_a`), `x_q8` | `Workspace` |
| `launch_lm_head_q4k` | `x_q8`, `logits` | `Workspace`, `ModelWeights` |

---

## 10. Build system and compile configuration

### 10.1 Top-level `CMakeLists.txt` (owned by A)

```cmake
cmake_minimum_required(VERSION 3.24)
project(maple_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# CMake discovers nvcc via CUDACXX/PATH; override with -DCMAKE_CUDA_COMPILER if needed.
set(CMAKE_CUDA_ARCHITECTURES 61 CACHE STRING "GTX 1060 sm_61 only")
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(CUDAToolkit REQUIRED)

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
target_sources(ggml-cuda PRIVATE ${CMAKE_SOURCE_DIR}/fa_bridge/maple_fa_bridge.cu)
target_include_directories(ggml-cuda PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/fa_bridge
    ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/src/ggml-cuda)

# ---- maple kernels (CUDA, sm_61 SASS/PTX) ----
add_library(maple_kernels STATIC
    kernels/norm.cu
    kernels/tq1_gemv.cu
    kernels/tq1_gemm.cu
    kernels/q4k_gemv.cu
    kernels/router.cu
    kernels/moe_decode.cu
    kernels/moe_prefill.cu
    kernels/attn_post.cu
    kernels/mask.cu)
target_include_directories(maple_kernels PUBLIC
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/kernels)
target_compile_options(maple_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --generate-line-info -Xptxas=-warn-spills>)
target_link_libraries(maple_kernels PUBLIC CUDA::cudart)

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
    src/engine.cpp)
target_include_directories(maple_core PUBLIC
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
    add_subdirectory(tests)   # tests/CMakeLists.txt is owned by E
endif()
```

`cmake/MapleCudaFlags.cmake` can hold the repeated nvcc option list once
if the kernel/test targets grow; the effective flags are the same.

### 10.2 Compiler and link flags

| Setting | Value | Reason |
|---|---|---|
| CUDA compiler | `nvcc` (CUDA 12.9) | installed toolchain |
| GPU arch (engine + ggml-cuda) | `CMAKE_CUDA_ARCHITECTURES=61` → `-gencode arch=compute_61,code=[compute_61,sm_61]` (use `61-real` for SASS-only builds) | GTX 1060 is sm_61; no newer-arch code is emitted. `GGML_CUDA_FA_ALL_QUANTS=OFF` still instantiates Q4_0/Q4_0 for D=128 vec and tile. |
| Engine kernels | `-O3 --generate-line-info` (+ `-Xptxas=-v` when tuning registers/shared memory) | no `--use_fast_math` globally; use explicit `__expf` / `__frsqrt_rn` / `__sincosf` only where unit tests show tolerance holds. `rsqrtf` in RMSNorm is the default precision intrinsic; validation gates it. |
| Register pressure | `__launch_bounds__(threads, min_blocks)` per kernel; no global `--maxrregcount` | TQ1 GEMV needs 2+ blocks/SM; GEMM holds 16 accumulators plus 8 weight words. |
| C++ (core) | `-O3 -Wall -Wextra -Wpedantic`, C++17 | engine core is host-only C++ except CUDA runtime API calls |
| Link | static `maple_core`, `maple_kernels`, `ggml-cuda`, `ggml`, `CUDA::cudart` | single executable, no shared objects; bridge object lives inside `ggml-cuda` |
| CUDA Graphs | disabled at compile time (`GGML_CUDA_GRAPHS=OFF`) and absent from engine code | explicit requirement; all execution is direct async launches |
| No cuBLAS / no FP16 tensor cores | engine kernels are raw CUDA; no `wmma`/`mma` on sm_61 | Pascal has no usable tensor cores for this path; FA uses its sm_61 vec/tile kernels |

### 10.3 Build and test commands

```bash
cd maple-engine
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=nvcc \
      -DCMAKE_CUDA_ARCHITECTURES=61 -DMAPLE_BUILD_TESTS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# llama.cpp reference harness (standalone; adds third_party/llama.cpp as a subdir)
cmake -S tests/llama_ref -B build/llama-ref -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=nvcc \
      -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build/llama-ref -j"$(nproc)"
```

Notes:

- `tests/llama_ref/CMakeLists.txt` configures its own copy of ggml/llama
  with CUDA for the same sm_61 target; it never shares targets with the
  engine build, so `llama`/`ggml` graph code is not linked into
  `maple_engine`.
- `ggml-cuda` compile definitions from upstream (`GGML_CUDA_FA`,
  `GGML_CUDA_NO_VMM`, etc.) apply to `maple_fa_bridge.cu` automatically
  because it is a source of that target.
- Incremental rebuilds of `ggml-cuda` are the slowest step; CI caches
  `build/third_party` and `build/llama-ref`.

---

## 11. Verification, benchmarking, milestones, and risks

### 11.1 Correctness levels and test matrix

All tests are deterministic (fixed seeds for generated inputs). Expected
values come from `tests/ref_cpu.cpp` (independent scalar implementation of
§2.3 / §7 formulas) and, for level 3, from the vendored llama.cpp build.
Tolerances below are acceptance gates; any looser value must be
documented with a failing-case analysis.

**L0 — format and manifest tests**

| Test | What it checks |
|---|---|
| `test_manifest` | GGUF v3, 291 tensors, exact `ne`/type/byte counts of §2.2 (head 166.921875 MiB, 24 × 166.126 MiB, totals 4153.953 MiB), `data_start == 5951008`, type ids (Q4_K=12, F16=1, F32=0, TQ1_0=34), `token_embd` offset 175038464. Metadata vs `ModelConfig`: layers, heads, 256/8 experts, 512 expert FFN, θ=10000, n_rot=64, window 512, clamp 7.0, sliding pattern (full = {3,7,11,15,19,23}), `add_bos_token=false`, vocab 151936. `plan_weights()/plan_kv_cache()/plan_memory()/compute_bytes()` equal §3 numbers to the byte. |
| `test_quant` | TQ1_0: digit extraction for all 243 valid codes × 5 positions and all 256 stored bytes, stored-byte reconstruction `q = ceil(code*256/243)` and `(q*243)>>8 == code`, dequant vs ggml `dequantize_row_tq1_0`. The test may link the vendored `ggml` and include `ggml-quants.h` (adding `third_party/llama.cpp/ggml/src` to the test target's include path) purely as an independent oracle; engine targets never do. Q4_0: `quantize_row_q4_0_ref` bit-exact (including signed-max convention and tie order) for random and adversarial vectors; dequant matches `(q-8)*d`. Q4_K: `get_scale_min_k4` all 8 groups, nibble order, dot vs dequantized F32 within 1e-5 relative. ActQ8: zeros, ±range, rounding, sum. |
| `test_attention` (part 1) | `fill_mask_full`/`fill_mask_sliding` element-wise vs CPU for `(n=1, T=8, T=512) × (p0=0, 100, 1023, 1024, 4096, 65024)`; ring wrap, window boundary `d=511/512`, `s<n_kv` padding slots. |

**L1 — kernel tests vs scalar reference**

| Kernel | Cases | Gate |
|---|---|---|
| `attn_post` | n=1/T=512, sliding and full layers, positions crossing ring wrap (p=1023→1024), RoPE angles; compare Q F32, K/V Q4_0 bytes bit-exact vs `quantize_row_q4_0_ref` and CPU RMSNorm+RoPE | Q max rel ≤ 1e-5; KV bytes identical |
| TQ1 row-block GEMV (`launch_rmsnorm_qkv_decode`, `launch_o_gemv_residual_decode`) | random hidden; all-0/all-2 trit blocks, random 2048; K=2048/512 | max abs ≤ 2e-3 × max abs output; no NaN |
| TQ1 dense GEMM | T ∈ {1,2,3,7,8,15,16,17,33,512}; QKV and O+residual | max abs ≤ 2e-3 × max abs; T=1 identical to decode kernel within 1e-5 |
| `launch_lm_head_q4k` | random x_q8; subset of rows; full 151,936-row timing-only run | max rel ≤ 1e-4 vs F32 dequant dot (accumulation order only) |
| Router decode | random hidden, both formats, FP32 exact; tie logits (all equal → ids 0..7, weights 0.125); completion counter returns to 0 after 100 calls | argmax set/order identical; weights ≤1e-5 abs; counter 0 |
| Router prefill + plan | T ∈ {1,7,8,17,64,512}; tie cases; all tokens select same 8 experts; 256 experts uniform | top8 identical; assignment histograms/tiles/offsets match CPU; `num_tiles ≤ moe_max_tiles(T)`; no assignment lost/duplicated |
| MoE decode gate/up/down | clamp boundaries (gate 6.99/7.0/7.5, up −7.0/−7.5/+7.0/+7.5), zero activations, one-hot routing | hidden_a max abs ≤ 3e-3 × max abs vs scalar reference |
| MoE prefill grouped | T=8/17/64/512, expert counts {0,1,7,8,9,16}, compare token hidden_a vs decode-equivalent scalar loop | same gate ≤ 3e-3 × max abs; output row independent of tile order/block scheduling |
| `run_tile` FA bridge | n_kv ∈ {256, 1024, 4096, 16384, 65536 padded}, T ∈ {1,2,3,16,512}; vs scalar FP32 attention with dequantized Q4_0 K/V; `plan()` byte counts match §5.4 | mean abs ≤ 1e-3, max abs ≤ 2e-2 relative to output scale; vec vs tile ≤ 2e-2 (format rounding differs) |
| Bridge lifetime | create → run → shutdown → destroy; create/run without explicit shutdown; 1000 alternating create/destroy with engine stream alive | no crash, no CUDA error, engine stream remains valid after bridge destroy, no leaked device memory > pool high-water |

**L2 — model integration**

| Test | Gate |
|---|---|
| `Engine::decode` short prompt with forced token IDs, greedy 64 tokens | runs; logits vs llama.cpp below; reset() then repeat gives bit-identical logits |
| `Engine::prefill` chunking: length 1, 7, 511, 512, 513, 1024, 4096, 16384, 65536 tokens | all succeed; logit of last token at each chunk boundary is finite; `n_past` correct; context overflow returns false with message |
| Prefill vs decode equivalence | logits from chunked prefill vs feeding each token with `decode()` at the same positions: mean abs diff ≤ 1e-2, greedy token equal for 32 generated steps; switching prefill→decode at 1024/4096 boundary shows no discontinuity |
| Router FP16 toggle | engine loads and runs with `F16_F32Accum`; VRAM report 24 MiB lower; documented divergence stats vs FP32 |
| Error paths | missing tensor, wrong arch/quant, `n_tokens > 512` to internal API, VRAM below requirement + 64 MiB, stream error injection in debug mode → clean error, no partial GPU state leak |

### 11.2 Logit and token verification against deepgrove-ai/llama.cpp

Reference build: standalone `tests/llama_ref/llama_ref_dump` built from the
pinned `third_party/llama.cpp` (`7e30f3adb34b444c3527f94c3343612d71b47d0d`)
with CUDA, sm_61, the same GGUF, all layers on GPU, FlashAttention
enabled, Q4_0 K and V cache (`-ctk q4_0 -ctv q4_0` equivalents via
`llama_context_params`: `type_k = GGML_TYPE_Q4_0`, `type_v =
GGML_TYPE_Q4_0`, `flash_attn_type = ENABLED`, `n_ctx = 65536`,
`n_ubatch = 512`, `n_batch = 512`).

- **Inputs are token IDs, not text**, for the comparison harness: prompts
  are stored as `int32` arrays (`tests/scripts/prompts/*.json`) and passed
  identically to both engines (the engine CLI supports `--tokens`), so
  tokenizer differences cannot mask model differences.
- `llama_ref_dump --tokens in.json --steps 64 --out ref.bin` decodes the
  prompt in one batch (llama.cpp internally chunks at ubatch), then forces
  each previously generated token in turn and records: final prompt
  logits, logits at every generated step (top-5 ids + all-logit binary),
  and the greedy argmax sequence. The engine's test driver
  `tests/bench_model.cpp --tokens ... --dump-engine out.bin` records the
  same fields (greedy argmax on host) for direct diffing.
- `tests/scripts/compare_logits.py` reports per-step: top-1 match, top-5
  overlap, greedy token match, max |Δ|, mean |Δ|, cosine similarity, and
  the top-1 margin. Teacher-forcing both models on the same prefix
  isolates numeric drift from divergence cascades.

**Acceptance tolerances (final prompt logits and 64 generated steps):**

| Context | Prompts | Greedy agreement | mean abs Δ | max abs Δ | Notes |
|---:|---|---:|---:|---:|---|
| 0–512 | 6 prompts (English, code, JSON, repeated-token stress) | 100 % | ≤ 0.05 | ≤ 0.50 | FP32 router; FP16 router: 100 % on these prompts, mean ≤ 0.10, max ≤ 1.0, near-tie flips logged |
| 4,096 | 2 prompts | 100 % | ≤ 0.05 | ≤ 0.60 | prefill 512×8 chunks |
| 16,384 | 1 prompt | ≥ 99 % | ≤ 0.06 | ≤ 0.75 | |
| 32,768 | 1 prompt | ≥ 99 % | ≤ 0.08 | ≤ 1.00 | 64k prefill is memory-heavy; run where time allows |
| 65,536 | 1 prompt | report only (expected ≥ 98 %) | ≤ 0.10 | ≤ 1.25 | acceptance = completes within 5.0 GiB, outputs finite, no NaN; token drift report vs llama |

In addition, perplexity on a fixed 32 × 512-token token-ID corpus (teacher
forced) must match llama.cpp within **0.2 % relative** (FP32 router). Any
prompt with a top-1 margin < 0.2 that flips is listed explicitly rather
than hidden in averages. The FP32-router path is the reference
configuration for all gates; the FP16 router is an optional speed/VRAM
mode with its own documented numbers.

### 11.3 Benchmark plan

**Harness** (`tests/bench_model.cpp` + `tests/scripts/bench_contexts.py`):

- GPU preparation: run with the desktop/compositor idle; record
  `nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,
  temperature.gpu,power.draw,memory.used --format=csv`, lock nothing
  (clocks are not overclocked), warm up 10 decode steps, then run 3
  timed trials. Report median and min/max.
- Context sweep: `ctx ∈ {0, 4096, 16384, 32768, 65536}`. For each:
  1. `reset()`; prefill exactly `ctx` fixed token IDs (for `ctx=0`,
     prefill 1 token); record prefill time (CUDA events) → prefill tok/s.
  2. Decode 64 tokens greedily (teacher-forced fixed tokens; argmax/tie
     check is separate). Time with CUDA events around the full step
     (embedding H2D, masks, 24 layers, FA, head, D2H logits) **and**
     measure wall-clock including host sampling sync; both reported.
  3. `tok/s = 64 / elapsed_s`; `ms/token = 1000 × elapsed_s / 64`;
     `bytes/token` from the §6.4 formula using each step's actual
     `n_kv_full`/`n_kv_slide` (average over the 64 steps); `effective
     GB/s = bytes/token / (ms/token × 1e-3) / 1e9` (1 MiB = 1.048576 MB
     decimal for GB/s). For `ctx=0`, steps are at positions 0..63 so
     `n_kv = 256` throughout.
  4. Record `cudaMemGetInfo()` before init, after init, after prefill,
     after decode; peak used = total − min free. Must satisfy
     `engine_total ≤ 5120 MiB` and `peak_used ≤ 5276 MiB` (target),
     with `MemoryReport::total_bytes` equal to `plan_memory()`.
  5. Repeat the whole sweep with `--router f16` (2× runtime format
     variant) and record the delta.
- **Roofline table output** (`bench/results_<date>.md`): context, n_kv
  pair, bytes/token, measured tok/s, bandwidth-only ceiling at 144 and
  192 GB/s, effective GB/s, % of measured copy bandwidth, FA time per
  token, router format, peak VRAM. The final report includes the exact
  command lines and GPU state.

**Kernel microbenchmark harness** (`tests/bench_kernels.cu`, CUDA events,
warmup 10, timed 50 iterations, median of 5 runs):

| Kernel | Shapes | Report |
|---|---|---|
| Stream copy / read baseline | 256 MiB read-only reduction, 128 MiB copy | achievable GB/s ceiling on this card (expected ~160–170 GB/s; used instead of 192 GB/s as the practical 100 % line) |
| TQ1 decode GEMV | QKV (192 blocks), O (128 blocks), single row-block | GB/s, dp4a/s, variants: LUT vs SWAR, 128 vs 256 threads, 8/16/32 rows per block, LUT in shared vs constant/register |
| Q4_K LM head | full 151,936 × 2048 and 1/8 slice | GB/s, % of copy baseline (expect 80–90 %) |
| Router decode | FP32 and F16-stored, 8 blocks × 256 | ms, GB/s, atomic last-block overhead (µs) |
| MoE gate+up decode | 128 blocks, 8 experts | GB/s, ms/layer |
| MoE down decode | 128 blocks × 128, 8 experts | GB/s, ms/layer |
| FA vec (bridge) | T=1, n_kv ∈ {256, 4096, 16384, 32768, 65536}, head 16/4×128 | ms/call, effective KV read GB/s, GFLOP/s |
| FA tile (bridge) | T ∈ {16, 128, 512}, n_kv ∈ {256, 1024, 4096, 65536} | ms/call, GFLOP/s, time of the 2 `to_fp16_nc` launches vs tile kernel |
| Dense TQ1 GEMM | T=512, QKV and O | GFLOP/s, GB/s, % of FP32 peak (~4.4 TFLOPS) |
| Grouped MoE prefill | T=512 (random routing, uniform routing, all-to-8 routing) | GFLOP/s, tile utilization (nonempty tokens / padded tokens), ms/layer |
| Mask fills | T=512, n_kv=65536; T=1 | ms, GB/s |

ptxas register and shared-memory usage for every kernel is captured with
`-Xptxas=-v` in a separate log and included in the final report. All
tok/s figures in this document are **bandwidth-bound roofline ceilings
computed from the traffic table** (e.g. 351.7 tok/s at ctx 0 and 224.0
tok/s at 64k at 144 GB/s); they are not promises, and measured numbers
(including ALU-bound TQ1 and compute-bound FA at 64k) are reported next
to them.

### 11.4 Milestones and exit criteria

| Milestone | Focus | Exit criteria (all must pass) |
|---|---|---|
| **M0 — Contracts & manifest** | A builds scaffolding + CMake; all owners create §9 headers; E writes `ref_cpu` + `test_manifest` + `test_quant` | `cmake` configures sm_61 and builds stub targets; `test_manifest` passes all §2.2/§3 numbers; all headers compile standalone; `test_quant` passes bit-exactness; `fa_bridge.h` links a no-op bridge into `ggml-cuda` |
| **M1 — Dense primitives** | B implements ActQ8/norm/TQ1 GEMV+TQ1 GEMM/Q4_K head; D begins bridge + attn_post | L1 tests for B kernels pass; `bench_kernels` reports TQ1 GEMV ≥ 80 GB/s and Q4_K head ≥ 130 GB/s (tuning may continue); no NaN; ptxas register counts logged |
| **M2 — Attention** | D completes attn_post, masks, `FaBridge::run` (vec + tile) | `test_attention` passes vs CPU reference including ring wraps; bridge lifetime test passes; FA vec at 64k measured; `ggml-cuda` builds without modifying `third_party/` |
| **M3 — Decode end-to-end** | C implements router + decode MoE; A wires §6.1 full model | decode-only engine runs short prompts; L1 router/MoE tests pass; logits within short-context tolerances vs llama.cpp; greedy 64 tokens 100 % identical (FP32 router); FP16 router toggle verified; `test_model_integration` decode/reset passes |
| **M4 — Prefill & 64k** | C grouped MoE + plan; B dense GEMM; A chunking; E integration tests | L1 grouped-MoE/GEMM tests pass; prefill 512-chunk vs decode equivalence; 65,536-token prompt completes; `MemoryReport` and `cudaMemGetInfo` satisfy ≤ 5.0 GiB engine-owned; 4k/16k logit gates pass; 64k finite/logits reported |
| **M5 — Benchmarks & tuning** | E runs full sweep + kernel microbenchmarks; all owners tune | final report with ctx 0/4k/16k/32k/64k table (tok/s, effective GB/s, FA time, VRAM), router FP32 vs FP16, kernel roofline table, llama comparison report; targets: ≥ 120 tok/s at ctx 0, ≥ 60 tok/s at 64k, KV + weights inside budget; known deviations documented |

### 11.5 Risks and mitigations

| Risk | Impact | Mitigation / decision point |
|---|---|---|
| TQ1_0 unpack is ALU-bound on 10 SMs, so GEMV cannot reach the bandwidth roofline | decode slower than the 144 GB/s ceilings | Two extraction paths (LUT vs SWAR), block sizes 128/256, 8/16/32 rows per block, amortize extraction over 16 tokens in GEMM; microbenchmark first (M1) and pick per-shape winners; report ALU limit explicitly rather than promise roofline. |
| 64k FA compute (≈3.5 GFLOP/token, ≈1.6 GMAC) dominates wall time on 10 SMs | 64k tok/s below bandwidth ceiling | Reuse llama.cpp's best sm_61 vec/tile kernels; keep n_kv rounded to 256; early benchmark (M2) tells whether 64k target (≥ 60 tok/s) is achievable; the engine design does not assume FA is free in the timing budget. |
| Bridge relies on ggml-cuda internals (`ggml_tensor` fields, pool, stream ownership) at a pinned commit | silent breakage or lifetime bugs | Commit pinned and tested; all descriptor construction isolated in one 300-line file; lifetime test + `plan()` byte checks; no upstream edits; if upstream must move, only `fa_bridge/` changes. |
| VRAM headroom shrinks with driver/desktop allocations or allocator fragmentation | OOM at 64k, or cannot start | Single static allocations before inference, `cudaMemGetInfo` preflight with 64 MiB margin, plan includes 8 MiB FA pool reserve, `expert_out` can alias `fa_extra` for an extra 32 MiB if a specific driver needs it (documented fallback, not default). Engine-owned plan is 4644.66 MiB, ≈475 MiB below the 5.0 GiB cap. |
| Activation quantization (ActQ8) drift vs llama.cpp accumulates over 24 layers | failed logit gates or greedy flips | Tolerances defined per context; teacher-forced logit diff; if drift exceeds gates at short context, raise precision only where needed (e.g. head input kept F32 with Q4_K × F32 path) without changing the memory plan materially; router FP32 is the reference mode. |
| Router FP16 changes top-8 near ties | rare token divergence | Optional format, fixed at load; FP32 default; comparison report counts near-tie flips; both formats tested. |
| Grouped MoE prefill imbalance / padding | slow 512-token chunks | BM=8 tiles with `ceil(c/8)` work, early-exit virtual blocks, worst-case tile count bounded and tested; uniform and adversarial routing benchmarks; tile size is a template parameter if BM=16 proves better. |
| Q4_0 / TQ1_0 format subtlety (signed `d`, ceil-truncation, `get_scale_min_k4` bit packing) | wrong logits that are hard to localize | L0 bit-exact tests against vendored ggml functions and scalar reference before any model run; manifest test pins tensor sizes. |
| Tokenizer differences mask or mimic model differences | confusing correctness reports | Token-ID prompts for all llama comparisons; tokenizer is only for CLI convenience and has its own encode/decode tests against a small fixture. |
| Launch overhead (~172 launches/token decode) on low-end host CPU | decode latency floor | Measure host launch cost in M1; ~5 µs × 172 ≈ 0.86 ms expected, small next to 2.8–4.5 ms GPU roofline; if it binds, fuse head norm/masks in v2. CUDA Graphs intentionally not used. |

### 11.6 Out of scope for v1

Multi-sequence/continuous batching, prefix/KV reuse across requests,
speculative decoding, GPU sampling/top-p kernels, expert offload to host,
multi-GPU, CUDA Graphs, and engines other than sm_61 are not part of this
design. Buffer layouts and the `Workspace`/`HybridKvCache` boundaries
leave room for them, but no v1 interface depends on them.

---

*End of design document.*
