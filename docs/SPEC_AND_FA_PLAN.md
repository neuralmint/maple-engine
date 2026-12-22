# Maple-Preview exact specification and FlashAttention reuse plan

Status: research complete, implementation not started.
Scope: exact forward math of Maple-Preview, exact GGML block layouts used by the
GGUF, and a concrete plan to reuse llama.cpp's CUDA FlashAttention kernels
(`fattn-vec.cuh`, `fattn-tile.cuh`) on `sm_61` (GTX 1060) with a Q4_0 KV cache.

Sources of truth, in priority order:

1. `docs/ref/modeling_maple.py` + `docs/ref/config.json` (HF reference math).
2. `docs/ref/fa3.py` (HF attention wrapper / window semantics).
3. `models/maple-preview-TQ1_0-head-Q4_K.gguf` (actual file: metadata and
   tensor table verified directly).
4. `third_party/llama.cpp/src/models/maple.cpp`, `src/llama-graph.cpp`,
   `src/llama-kv-cache*.cpp`, `src/llama-hparams.*`.
5. `third_party/llama.cpp/ggml/src/ggml-common.h`, `ggml-quants.c`.
6. `third_party/llama.cpp/ggml/src/ggml-cuda/{fattn.cu,fattn-vec.cuh,fattn-tile.cuh,fattn-common.cuh,common.cuh,convert.cuh,vecdotq.cuh}`.

This document is consistent with `docs/ENGINE_DESIGN.md`; where the engine design
already fixed a choice (ring size 1024, mask drop value `-65504`, Q4_0 slot-major
KV layout) that choice is referenced rather than re-litigated.

---

## 0. Executive summary of findings

- Model: 24 layers, hidden 2048, 16 Q heads / 4 KV heads, head_dim 128,
  vocab 151936, 256 experts with top-8, expert FFN 512, RMSNorm eps 1e-6,
  RoPE theta 10000 on 50% of head_dim (64 dims) **only on sliding layers**,
  sliding window 512 with 3:1 SWA:full schedule, global layers are **NoPE**.
- The actual GGUF contains only four ggml types: `TQ1_0` (168 tensors),
  `F32` (121 tensors), `Q4_K` (1 tensor: `output.weight`), `F16` (1 tensor:
  `token_embd.weight`). Tensor data = **4,978,065,408 B = 4.6361846924 GiB**;
  file size = **4,984,016,416 B**. The file is complete.
- `scripts/inspect_gguf.py` has a **stale type table** (maps type id 34 to
  `MXFP4`, and ids 31/32 to `TQ1_0`/`TQ2_0`). Its manifest dtype/sizes for the
  TQ1_0 weights are wrong. Correct ids in current `ggml.h`: `Q4_K=12`,
  `TQ1_0=34`, `TQ2_0=35`, `MXFP4=39`, `NVFP4=40`, `Q1_0=41`, `Q2_0=42`.
- Exact block sizes: `block_tq1_0` = **54 B / 256 values** (1.6875 bpw),
  `block_tq2_0` = **66 B / 256 values** (2.0625 bpw), `block_q4_0` =
  **18 B / 32 values** (4.5 bpw), `block_q4_K` = **144 B / 256 values**
  (4.5 bpw).
- Weight quantization (`TQ1_0`, `TQ2_0`, `Q4_K`) is unrelated to attention KV
  quantization. FA KV cache is **Q4_0** (or F16 only as an internal TILE staging
  format).
- llama.cpp Maple and HF Maple agree on all math **except the SWA boundary**:
  HF `fa3.py` passes `window_size=(512, 0)` when `kv_len > 512`, and flash-attn
  keeps `col >= row - 512`, i.e. **513 positions including the current one**.
  llama.cpp's `LLAMA_SWA_TYPE_STANDARD` masks when `p_query - p_key >= 512`,
  keeping **512 positions including current**. This is the one known parity
  discrepancy and must be resolved deliberately (see §3.6).
- On `sm_61`, llama.cpp's dispatcher chooses:
  - **VEC** (`fattn-vec.cuh`, `flash_attn_ext_vec<128,1/2,Q4_0,Q4_0,false>`,
    128 threads) when `n_q <= 2` with Q4_0 K/V (no tensor cores).
  - **TILE** (`fattn-tile.cuh`) when `n_q > 2`. On sm_61 TILE always uses the
    FP32 internal path (`FAST_FP16_AVAILABLE` is false at CC 6.1) and requires
    Q4_0 K/V converted to F16 (`need_f16_K/V=true`) with a specific
    token-major interleaved layout.
- A minimal shim around the **real, unmodified** `fattn-vec.cuh`,
  `fattn-tile.cuh`, `fattn-common.cuh`, `convert.cuh`, and `ggml-common.h`
  compiled and ran successfully on the GTX 1060 with nvcc 12.9 / g++-14 and
  `-arch=sm_61 -std=c++17 --extended-lambda`, matching a CPU reference to
  `max_abs <= 1e-5` for VEC decode (`n_q=1`), VEC prefill (`n_q=8`), TILE F16
  (`n_q=8`), and TILE Q4_0→F16 (`n_q=8`) with SWA masks (§8).

---

## 1. Model configuration (validated)

From `docs/ref/config.json`, `configuration_maple.py`, and GGUF metadata:

| Field | Value | GGUF key / note |
|---|---|---|
| architecture | `maple` | `general.architecture` |
| hidden_size | 2048 | `maple.embedding_length` |
| num_hidden_layers | 24 | `maple.block_count` |
| num_attention_heads | 16 | `maple.attention.head_count` |
| num_key_value_heads | 4 | `maple.attention.head_count_kv` |
| head_dim | 128 | `maple.attention.key_length` = `value_length` = 128 |
| q_dim / kv_dim | 2048 / 512 | 16×128 / 4×128 |
| vocab_size | 151936 | `maple.vocab_size` |
| context_length | 131072 | `maple.context_length` |
| rms_norm_eps | 1e-6 | `maple.rms_epsilon` |
| rope_theta | 10000.0 | `maple.rope.freq_base` |
| rope dim (partial) | 64 | `maple.rope.dimension_count`; `partial_rotary_factor=0.5` |
| rope_scaling | none | no scaling; attention_scaling = 1 |
| sliding_window | 512 | `maple.attention.sliding_window` |
| SWA pattern | `[T,T,T,F] × 6` | `maple.attention.sliding_window_pattern` (24 bools) |
| SWA layers | 0,1,2, 4,5,6, 8,9,10, 12,13,14, 16,17,18, 20,21,22 | 18 layers |
| full layers | 3, 7, 11, 15, 19, 23 | 6 layers; NoPE |
| num_experts | 256 | `maple.expert_count` |
| num_experts_per_tok | 8 | `maple.expert_used_count` |
| moe_intermediate_size | 512 | `maple.expert_feed_forward_length` |
| dense intermediate_size | 4096 | present in config but unused (all layers are MoE) |
| expert gating | softmax, fp32, top-8, normalized | `expert_gating_func=1`, `expert_weights_norm=true`, `expert_weights_scale=1.0`, no expert bias |
| shared experts | 0 | `num_shared_experts=0`, `moe_router_enable_expert_bias=false` |
| SwiGLU clamp | 7.0 | `maple.swiglu_clamp_exp=[7.0]×24` |
| norm_topk_prob | true | router top-k weights renormalized |
| nope_on_global_attention | true | global layers apply no RoPE |
| tie_word_embeddings | false | separate `output.weight` |
| use_qk_norm | true | Q and K per-head RMSNorm, V not normalized |
| attention_dropout | 0.0 | inference dropout = 0 |
| dtype | bfloat16 in HF | GGUF stores F32 norms/router, F16 embedding, Q4_K head, TQ1_0 weights |

Derived layer schedule: for `il in 0..23`, `is_swa(il) = (il % 4) != 3`.
Full layers are exactly `il % 4 == 3`. `is_swa` selects:
- attention window: 512 for SWA, unbounded causal for full;
- RoPE: partial NeoX RoPE (64 dims) on SWA; **no RoPE at all** on full.

---

## 2. GGUF contents and quantized block formats

### 2.1 GGUF metadata / tensor inventory

Parsed directly from `models/maple-preview-TQ1_0-head-Q4_K.gguf`:

- `general.architecture = maple`, 24 layers, 40 metadata KVs, 291 tensors.
- Type counts: 168 × `TQ1_0`, 121 × `F32`, 1 × `Q4_K` (`output.weight`),
  1 × `F16` (`token_embd.weight`).
- Tensor data total: 4,978,065,408 B. File total: 4,984,016,416 B
  (≈5.95 MB of header + metadata + alignment padding).

Non-layer tensors (GGUF dims listed as ggml `ne`, i.e. fastest dim first):

| Tensor | ggml ne | type | bytes |
|---|---|---|---|
| `output.weight` | `[2048, 151936]` | Q4_K | 175,030,272 |
| `output_norm.weight` | `[2048]` | F32 | 8,192 |
| `token_embd.weight` | `[2048, 151936]` | F16 | 622,329,856 |

Per-layer tensors (identical set for all 24 layers):

| Tensor | ggml ne | type | values | bytes |
|---|---|---|---|---|
| `blk.L.attn_norm.weight` | `[2048]` | F32 | 2,048 | 8,192 |
| `blk.L.attn_q.weight` | `[2048, 2048]` | TQ1_0 | 4,194,304 | 884,736 |
| `blk.L.attn_k.weight` | `[2048, 512]` | TQ1_0 | 1,048,576 | 221,184 |
| `blk.L.attn_v.weight` | `[2048, 512]` | TQ1_0 | 1,048,576 | 221,184 |
| `blk.L.attn_output.weight` | `[2048, 2048]` | TQ1_0 | 4,194,304 | 884,736 |
| `blk.L.attn_q_norm.weight` | `[128]` | F32 | 128 | 512 |
| `blk.L.attn_k_norm.weight` | `[128]` | F32 | 128 | 512 |
| `blk.L.ffn_norm.weight` | `[2048]` | F32 | 2,048 | 8,192 |
| `blk.L.ffn_gate_inp.weight` | `[2048, 256]` | F32 | 524,288 | 2,097,152 |
| `blk.L.ffn_gate_exps.weight` | `[2048, 512, 256]` | TQ1_0 | 268,435,456 | 56,623,104 |
| `blk.L.ffn_up_exps.weight` | `[2048, 512, 256]` | TQ1_0 | 268,435,456 | 56,623,104 |
| `blk.L.ffn_down_exps.weight` | `[512, 2048, 256]` | TQ1_0 | 268,435,456 | 56,623,104 |

Byte accounting (reproduces the file exactly):

- per layer: 172,081,152 B TQ1_0 + 2,114,560 B F32 = **174,195,712 B**
- 24 layers: **4,180,697,088 B**
- embeddings + head + final norm: 622,329,856 + 175,030,272 + 8,192 =
  **797,368,320 B**
- total tensor data: **4,978,065,408 B = 4.6361846924 GiB**

Notes:
- `output.weight` is the only Q4_K tensor; `token_embd.weight` is the only F16
  tensor; all MoE expert matrices are TQ1_0.
- All matrices have `ne[0]` (input dimension) divisible by 256 (2048 or 512),
  and output dimensions are 2048, 512, 256, or 151936 (all multiples of 256),
  so every TQ1_0/Q4_K row has an integral number of 256-value super-blocks.
- There are no bias tensors. `use_bias=false`.
- `scripts/inspect_gguf.py` is stale: it maps type 34 → `MXFP4` (17 B/32) and
  31/32 → `TQ1_0`/`TQ2_0`. Do not use its dtype/size output as a reference; the
  correct mapping is the `ggml.h` enum above. (Script was left untouched.)

### 2.2 Exact C structs and byte layouts

Constants from `third_party/llama.cpp/ggml/src/ggml-common.h`:
`QK_K = 256`, `K_SCALE_SIZE = 12`, `QK4_0 = 32`, `QK8_1 = 32`,
`QI4_0 = QK4_0 / (4*2) = 4`, `QI8_1 = QK8_1 / (4*1) = 8`.
`ggml_half` is IEEE binary16 (2 B); with `GGML_COMMON_DECL_CUDA` it is the CUDA
`half` type and `ggml_half2` is `half2`.

#### `block_tq1_0` — 54 bytes, 256 values, 1.6875 bpw

```c
typedef struct {
    uint8_t  qs[48];   // offset 0..47 : 48 bytes, 5 ternary digits per byte
    uint8_t  qh[4];    // offset 48..51: 4 bytes,  4 ternary digits per byte
    ggml_half d;       // offset 52..53: fp16 scale (block amax)
} block_tq1_0;         // sizeof == 54
```

- `static_assert(sizeof == sizeof(ggml_half) + QK_K/64 + (QK_K - 4*QK_K/64)/5)`
  = `2 + 4 + (256 - 16)/5` = `2 + 4 + 48` = 54.
- No padding; alignment is 2 bytes (largest member is `ggml_half`). Consecutive
  blocks in memory are packed at 54-byte stride (not 4/8-byte aligned).
- Dequantization (`dequantize_row_tq1_0`, exact reference algorithm):
  - `d = fp16_to_fp32(x.d)`.
  - `qs[0..31]` (32 bytes) encode the first 160 values: for each byte
    `b = qs[m]` (`m = 0..31`) there are 5 trits for values at offsets
    `m + n*32`, `n = 0..4` (i.e. byte `m` carries values `m, m+32, m+64,
    m+96, m+128`).
  - `qs[32..47]` (16 bytes) encode the next 80 values: for `m = 0..15` and
    `n = 0..4`, value at offset `160 + m + n*16`.
  - `qh[0..3]` (4 bytes) encode the last 16 values: for `j = 0..3` and
    `n = 0..3`, value at offset `240 + j + 4*n`.
  - Per-value decode used by the reference implementation:
    `uint8_t q = (uint8_t)(byte * pow3[n]); int xi = ((uint16_t)q * 3) >> 8;`
    with `pow3 = {1, 3, 9, 27, 81}` (the `uint8_t` multiply intentionally wraps
    modulo 256; this extracts the n-th base-3 digit of the byte). The value is
    `(xi - 1) * d`, where `xi ∈ {0,1,2}` maps to `{-1,0,+1} * d`.
  - The encoder (`quantize_row_tq1_0_ref`) computes `d = amax`,
    `xi = round(x/d) + 1` (clamped to 0..2 by rounding of values ≤ amax), and
    packs 5 trits as `byte = ceil((sum_{n=0..4} xi_n * 3^(4-n)) * 256 / 243)`.
    For `qh`, the 4 trits are followed by an implicit 0 low trit
    (`q *= 3` before the 256/243 scaling).
- Element ordering is **not** a simple sequential byte order: `qs` groups are
  strided by 32 (or 16), and `qh` is strided by 4. Any custom dequant/GEMM must
  reproduce this exact mapping. (It matches the CUDA/reference mapping used by
  llama.cpp; easiest safe route is to reuse `ggml`'s dequant kernel or port
  `dequantize_row_tq1_0` 1:1.)

#### `block_tq2_0` — 66 bytes, 256 values, 2.0625 bpw (not present in this GGUF)

```c
typedef struct {
    uint8_t  qs[64];   // offset 0..63 : 2 bits per value
    ggml_half d;       // offset 64..65: fp16 scale
} block_tq2_0;         // sizeof == 66
```

- Dequant: `d = fp16(x.d)`; for each 32-byte chunk `qs[j..j+31]`, for
  `l = 0..3`, for `m = 0..31`: `q = (qs[j+m] >> (2*l)) & 3`,
  value = `(q - 1) * d` (output order `j`-chunk, then `l`, then `m`).
  `q ∈ {0,1,2,3}` maps to `{-1,0,1,2} * d`.
- Listed for completeness; current model uses TQ1_0 only.

#### `block_q4_0` — 18 bytes, 32 values, 4.5 bpw (KV cache format)

```c
typedef struct {
    ggml_half d;       // offset 0..1 : fp16 scale
    uint8_t   qs[16];  // offset 2..17: 32 4-bit nibbles
} block_q4_0;          // sizeof == 18
```

- No padding; 2-byte alignment; consecutive blocks are 18-byte strided.
- Dequant: `d = fp16(x.d)`; for `j = 0..15`:
  `x0 = (qs[j] & 0x0F) - 8`, `x1 = (qs[j] >> 4) - 8`;
  `y[j] = x0 * d`, `y[j+16] = x1 * d`.
- Quantize reference: `d = max_abs / 7` (stored as fp16), each value
  `q = clamp(round(x/d) + 8, 0, 15)`; nibble layout as above (low nibble =
  element `j`, high nibble = element `j+16`).
- A 128-value head = 4 blocks = **72 bytes**. A 512-value KV token
  (4 heads × 128) = 16 blocks = **288 bytes**.

#### `block_q4_K` — 144 bytes, 256 values, 4.5 bpw

```c
typedef struct {
    union {
        struct {
            ggml_half d;    // offset 0..1 : super-block scale
            ggml_half dmin; // offset 2..3 : super-block min scale
        } GGML_COMMON_AGGR_S;
        ggml_half2 dm;      // offset 0..3 : {d, dmin} as half2
    } GGML_COMMON_AGGR_U;   // offset 0..3
    uint8_t scales[12];     // offset 4..15: 6-bit scales and mins
    uint8_t qs[128];        // offset 16..143: 4-bit quants
} block_q4_K;               // sizeof == 144
```

- `static_assert(sizeof == 2*sizeof(ggml_half) + 12 + 128)` = 144.
- 8 sub-blocks of 32 values. `get_scale_min_k4(j, scales, &sc, &m)` for
  `j = 0..7`:
  - `j < 4`: `sc = scales[j] & 63`, `m = scales[j+4] & 63`;
  - `j >= 4`: `sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)`,
    `m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)`.
- Dequant (`dequantize_row_q4_K`): `d = fp16(d)`, `min = fp16(dmin)`.
  For each 64-value group (`j = 0, 64, 128, 192`), with `is = 0, 2, 4, 6`:
  - sub-block `is`: `d1 = d * sc(is)`, `m1 = min * m(is)`;
  - sub-block `is+1`: `d2 = d * sc(is+1)`, `m2 = min * m(is+1)`;
  - for `l = 0..31`: `y[l] = d1 * (q[l] & 0xF) - m1`;
  - for `l = 0..31`: `y[32+l] = d2 * (q[l] >> 4) - m2`;
  - `q += 32`.
- Used only for `output.weight` (LM head, `[2048, 151936]`).

### 2.3 Weight storage and row layout in the GGUF

For a tensor with ggml `ne = [K, M, ...]`, row `r` along `ne[1]` has `K`
values stored contiguously as `K / 256` super-blocks (TQ1_0: 54 B each;
Q4_K: 144 B each). ggml `nb[1] = row_size = K/256 * block_size`.
- `attn_q`: `[2048, 2048]` → row stride 2048/256 × 54 = **432 B**;
  total 2048 rows = 884,736 B.
- `attn_k`, `attn_v`: `[2048, 512]` → row stride 432 B; 512 rows = 221,184 B.
- `ffn_gate_exps` / `ffn_up_exps`: `[2048, 512, 256]` → `ne[2]=256` experts,
  each expert has 512 rows of 2048 values; expert stride = 512 × 432 =
  221,184 B; total 256 × 221,184 = 56,623,104 B.
- `ffn_down_exps`: `[512, 2048, 256]` → each expert has 2048 rows of 512
  values; row stride = 512/256 × 54 = **108 B**; expert stride = 2048 × 108 =
  221,184 B; total 56,623,104 B.
- `token_embd.weight` F16 `[2048, 151936]` → row stride 4096 B.
- `output.weight` Q4_K `[2048, 151936]` → row stride 2048/256 × 144 =
  **1152 B**.
- `ffn_gate_inp.weight` F32 `[2048, 256]` → row stride 8192 B (router weight
  per expert).

---

## 3. Exact forward pass math

All matrix multiplies use `y = x @ W^T` with `W` stored as ggml
`[in_features, out_features]`; there are no biases anywhere. The HF reference
runs in bfloat16 (config dtype) with fp32 RMSNorm/router math; GGUF inference
typically accumulates GEMMs in fp32 and stores activations in fp32 or f16.
Precision-sensitive orderings are called out explicitly below.

Let `B` = batch/sequence of tokens, `T` = number of tokens in the current
call, `H = 2048`, `D = 128`, `n_h = 16`, `n_kv = 4`, `V = 151936`.

### 3.1 Token embedding

```
h0[t] = token_embd.weight[token_id[t]]          # F16 row of 2048 values
```

`token_embd.weight` is F16 `[2048, 151936]`; no embedding scaling, no dropout.

### 3.2 RMSNorm (used for input norm, post-attention norm, QK-norm, final norm)

Reference (`MapleRMSNorm.forward`, exact order):

```
input_dtype = x.dtype
xf = float32(x)
var = mean(xf * xf, dim=-1, keepdim=True)       # fp32, over the full normalized width
y = xf * rsqrt(var + 1e-6)                      # fp32
y = y.to(input_dtype)                           # cast back to input dtype
return weight * y                               # weight dtype = model dtype; fp32 weights in GGUF
```

- Epsilon = **1e-6** everywhere.
- The cast to input dtype happens **before** multiplying by the weight in the
  HF reference. In practice `weight` is fp32 in the GGUF; llama.cpp's
  `ggml_rms_norm` computes in fp32 and multiplies by the fp32 weight (no
  intermediate cast). For fp32-accumulating inference, `y_f32 * weight_f32` is
  within tolerance and is the natural engine implementation; if strict HF
  bf16/f16 parity is ever needed, round `y` to the activation dtype before
  the weight multiply.
- Widths: `H = 2048` for input/post-attention/final norms; `D = 128` for
  per-head QK-norm.
- `attn_norm.weight`, `ffn_norm.weight`, `output_norm.weight`: F32 `[2048]`.
  `attn_q_norm.weight`, `attn_k_norm.weight`: F32 `[128]`; each is shared
  across all 16 Q heads / 4 KV heads (same weight per head).

### 3.3 Attention block (per layer `l`)

Input to layer: `x` of shape `[T, 2048]` (residual stream).

```
r = x
xn = RMSNorm_attn_l(x)                              # [T, 2048], weight blk.l.attn_norm.weight
Q = xn @ Wq^T                                       # [T, 16*128] = [T, 2048]
K = xn @ Wk^T                                       # [T, 4*128]  = [T, 512]
V = xn @ Wv^T                                       # [T, 4*128]  = [T, 512]
```

- `Wq = attn_q.weight` `[2048, 2048]`; `Wk = attn_k.weight` `[2048, 512]`;
  `Wv = attn_v.weight` `[2048, 512]`; all TQ1_0, no bias.
- HF concatenates `[Wq; Wk; Wv]` into one `[3072, 2048]` linear then splits
  into 16 Q heads, 4 K heads, 4 V heads; algebraically identical to separate
  projections.
- Reshape: `Q` → `[T, 16, 128]` (head-major: each head is a contiguous 128-dim
  slice of the 2048 output); `K`, `V` → `[T, 4, 128]`.

#### QK-norm (per head, before RoPE)

```
Q[t, h, :] = RMSNorm_q( Q[t, h, :] )    # width 128, weight attn_q_norm.weight, eps 1e-6
K[t, h, :] = RMSNorm_k( K[t, h, :] )    # width 128, weight attn_k_norm.weight, eps 1e-6
V is NOT normalized.
```

- Applied per token, per head, across the 128 head dimensions; identical
  RMSNorm math as §3.2.
- Applied **before** RoPE in both HF and llama.cpp.

#### RoPE (only on sliding layers; global layers are NoPE)

- Condition: `if layer_type == "sliding_attention"` in HF; in llama.cpp
  `if (hparams.is_swa(il))`. Global layers 3,7,11,15,19,23 do **not** apply
  any RoPE (neither to Q nor K).
- Partial rotary: `rotary_dim = 128 * 0.5 = 64`. Only the first 64 dims of each
  128-dim head are rotated; dims 64..127 pass through unchanged.
- `theta = 10000.0`, no scaling, `attention_scaling = 1.0`.
- For `i = 0..31`: `inv_freq[i] = 1 / 10000^(2i / 64) = 10000^(-i/32)`.
  For token position `p` (integer, 0-based): `freq[i] = p * inv_freq[i]`;
  `cos[i] = cos(freq[i])`, `sin[i] = sin(freq[i])`; cos/sin are duplicated:
  `cos_emb = [cos[0..31], cos[0..31]]` (64 values), `sin_emb` likewise.
- NeoX / `rotate_half` convention on the 64 rotated dims `x[0..63]`:

```
for i in 0..31:
    out[i]      = x[i]      * cos[i] - x[i + 32] * sin[i]
    out[i + 32] = x[i + 32] * cos[i] + x[i]      * sin[i]
out[64..127] = x[64..127]
```

  Equivalently `out = x * cos_emb + rotate_half(x) * sin_emb` with
  `rotate_half(x) = [-x[32..63], x[0..31]]`.
- Applies to both Q and K (not V). In llama.cpp this is
  `LLAMA_ROPE_TYPE_NEOX` with `n_rot = 64`; note ggml's CUDA `rope_neox`
  kernel uses the same pairing `(i, i + n_rot/2)` and the same
  `theta_scale = theta^(-2/n_rot)` recurrence. With GGUF
  `rope.freq_base = 10000` and `rope.dimension_count = 64`, llama.cpp's
  `n_rot(il)` is 64 for both SWA and full layers (full layers skip the op).
- Position ids are absolute positions in the sequence; with a KV cache, a
  new token at position `p` rotates by `p` and the cached K already holds
  the rotated key for its stored position.
- Important: keys in a NoPE (global) layer are stored unrotated; keys in an SWA
  layer are stored with the 64-dim partial RoPE already applied.

#### Attention

After RoPE, for each query token at position `p` (with KV cache containing
keys/values at positions `q`):

```
scores[h, p, q] = (Q[h, p, :] · K[kv_h, q, :]) * (1 / sqrt(128))
                  + mask[h, p, q]
```

- `scale = 1 / sqrt(128) = 0.08838834764831845` (fp32).
- `kv_h = h / 4` for `h = 0..15` (GQA: 4 Q heads share each of the 4 KV
  heads; mapping is contiguous groups: heads 0..3 → KV head 0, 4..7 → 1,
  8..11 → 2, 12..15 → 3). This matches both HF's `repeat_kv` interleave
  (`repeat_interleave(4)`) and llama.cpp's `head / gqa_ratio`.
- Mask is additive: `0.0` for allowed `(p, q)`, `-inf` for disallowed.
  - Causal: allowed only if `q <= p` (token `p` attends to itself and
    previous tokens).
  - Sliding layers: also require `p - q < 512` in llama.cpp (see §3.6 for the
    HF 513-position discrepancy). Global layers have no window restriction.
  - Causal + SWA therefore keep positions `q ∈ [max(0, p-511), p]` in
    llama.cpp: at most 512 keys including the current token.
- Softmax: numerically stable fp32 softmax over allowed keys (masked entries
  contribute exactly 0 probability). No attention bias, no ALiBi, no sinks,
  no logit softcap, dropout = 0.
- Output: `O[h, p, :] = sum_q P[h, p, q] * V[kv_h, q, :]`, shape
  `[T, 16, 128]`.
- Concat heads: `O_cat[t] = concat_{h=0..15} O[h, t, :]` → `[T, 2048]`
  (same ordering as Q head layout: head 0's 128 dims, then head 1, ...).
- Output projection: `attn_out = O_cat @ Wo^T` with
  `Wo = attn_output.weight` `[2048, 2048]` TQ1_0, no bias.
- Residual: `x = r + attn_out`.

KV cache write ordering: the new token's K and V for each layer are computed
from that layer's attention input `xn`, then written to the layer's cache
before the attention read (so the current token is included in its own
attention). Q is not cached.

### 3.4 MoE block (per layer)

After attention residual, `x` is `[T, 2048]`:

```
r2 = x
xn2 = RMSNorm_ffn_l(x)                              # weight blk.l.ffn_norm.weight
logits = xn2_fp32 @ W_router_fp32^T                 # [T, 256], W_router = ffn_gate_inp.weight [2048, 256]
probs  = softmax_fp32(logits, dim=-1)               # [T, 256]
(top_vals, top_idx) = topk(probs, k=8, dim=-1)      # largest 8 probabilities per token
weights = top_vals / (sum(top_vals, dim=-1, keepdim=True) + 1e-20)   # [T, 8]
```

- Router is computed strictly in **fp32**: cast `xn2` to fp32, weight is
  already F32 (`ffn_gate_inp.weight`), matmul in fp32, softmax in fp32,
  top-k in fp32. `norm_topk_prob=true` renormalizes the 8 selected weights by
  their sum plus `1e-20`; `expert_weights_scale=1.0` (no scaling), no expert
  bias (`moe_router_enable_expert_bias=false`), no shared experts.
- Top-k tie-breaking: `torch.topk` returns the lowest index first on ties;
  exact tie behavior is irrelevant numerically but for deterministic engine
  output prefer lower expert id on equal probabilities (matches CUDA topk
  typically, and ties are measure-zero).
- Each selected expert `e` is an independent SwiGLU MLP with intermediate
  width `FF = 512`, weights:
  - `W_gate[e] = ffn_gate_exps.weight[:, :, e]` shape `[2048, 512]` (row-major
    `[out=512, in=2048]` logically; ggml `ne = [2048, 512, 256]`),
  - `W_up[e]   = ffn_up_exps.weight[:, :, e]`   shape `[2048, 512]`,
  - `W_down[e] = ffn_down_exps.weight[:, :, e]` shape `[512, 2048]`
    (ggml `ne = [512, 2048, 256]`).
  All TQ1_0, no biases.

Clamped SwiGLU expert forward, exact order and clamp constant **7.0**:

```
gate = xn2 @ W_gate[e]^T                    # [T, 512]
up   = xn2 @ W_up[e]^T                      # [T, 512]
gate_c = min(gate, 7.0)                     # upper clamp only; NO lower clamp (-inf allowed)
up_c   = clamp(up, -7.0, 7.0)               # both lower and upper clamp
act    = silu(gate_c) * up_c                # silu(z) = z * sigmoid(z)
expert_out = act @ W_down[e]^T              # [T, 2048]
```

- Equivalently `down(silu(min(gate, 7.0)) * clamp(up, -7.0, 7.0))`.
- The clamp constant 7.0 comes from `maple.swiglu_clamp_exp` (all 24 entries
  are 7.0) and is also hardcoded in llama.cpp (`swiglu_clamp_exp.fill(7.0f)`).
- `silu(gate_c)` uses the clamped gate; there is no lower clamp on gate.
- `up_c` is clamped to `[-7, 7]` before multiplying by `silu(gate_c)`.
- llama.cpp cross-check (`llama-graph.cpp`, `LLM_FFN_SILU` with Maple clamp):
  `up = clamp(up, -7, 7)`, `gate = clamp(gate, -INFINITY, 7)`, then
  `ggml_swiglu_split(gate, up)` computes `silu(gate) * up`. Identical.

Combination of the top-8 experts per token:

```
y_moe[t] = sum_{k=0..7} weights[t, k] * expert_out[top_idx[t, k]][t]
x = r2 + y_moe
```

- HF `moe_infer`: expert outputs are computed in activation dtype; the
  weighted sum is done in `topk_weight.dtype` (fp32), then cast back to the
  activation dtype (`new_x.dtype`). Engine may accumulate in fp32 and cast
  once at the end; for strict parity round each expert output to the
  activation dtype before weighting and accumulate in fp32.
- The router weights are probabilities over all 256 experts; only the 8
  selected experts are evaluated. Each token's top-8 set can differ, so an
  implementation must group tokens per expert or iterate selected experts per
  token.

### 3.5 Layer and full-model composition

```
h = token_embd[token_ids]                      # [T, 2048]
for l in 0..23:
    r = h
    xn = RMSNorm(h, attn_norm[l])
    h = r + Attention_l(xn)                    # SWA + partial RoPE for l%4 != 3;
                                               # full causal + NoPE for l%4 == 3
    r = h
    xn = RMSNorm(h, ffn_norm[l])
    h = r + MoE_l(xn)                          # router + clamped SwiGLU top-8
h = RMSNorm(h, output_norm)                    # final RMSNorm, width 2048, eps 1e-6
logits = h @ output.weight^T                   # output.weight is Q4_K [2048, 151936], no bias
```

- Pre-norm residual structure: each sublayer reads the RMS-normalized residual
  stream and adds its output back to the unnormalized residual.
- No embedding scaling, no final bias, no logit softcap, no output dropout.
- `tie_word_embeddings = false`: LM head uses `output.weight` (Q4_K), separate
  from `token_embd.weight` (F16).
- Generation samples from `logits` (engine-specific; not part of this spec).

### 3.6 SWA boundary discrepancy: HF/flash-attn 513 vs llama.cpp 512

This is the only known mathematical divergence between the HF reference and
llama.cpp and must be decided before claiming exact parity.

- Config: `sliding_window = 512`.
- HF `fa3.py` `_flash_attention_forward`:
  ```python
  if _flash_supports_window_size and sliding_window is not None and key_states.shape[1] > sliding_window:
      flash_kwargs["window_size"] = (sliding_window, 0)
  ```
  So for `kv_len <= 512`, only `causal=True` is passed (no window restriction
  needed, since causal already limits to at most 512 positions). For
  `kv_len > 512`, it passes `window_size=(512, 0)` to flash-attn with
  `causal=True`.
- flash-attn's mask construction (`csrc/flash_attn/src/mask.h`) computes, for
  self-attention (`max_seqlen_k == max_seqlen_q`):
  `col_idx_limit_left = max(0, row_idx + max_seqlen_k - max_seqlen_q - window_size_left)`
  = `max(0, row_idx - 512)`. Together with causal `col <= row`, query row `p`
  attends to `q ∈ [max(0, p - 512), p]`, which is **513 positions including
  the current one** when `p >= 512` (e.g. at `p = 512`, keys `0..512` are all
  allowed).
- llama.cpp (`llama_hparams::is_masked_swa`, `LLAMA_SWA_TYPE_STANDARD`):
  mask when `p1 - p0 >= n_swa`, where `p0` = key position, `p1` = query
  position. Attend iff `p_q - p_k < 512`, i.e. `q ∈ [max(0, p - 511), p]`,
  which is **512 positions including the current one**. At `p = 512`, key 0
  is masked out; keys `1..512` are allowed.
- For `kv_len <= 512` (i.e. `p <= 511`), both are identical: `q >= 0`.
- Resolution options:
  1. Match llama.cpp / `docs/ENGINE_DESIGN.md` (512 incl. current): mask
     condition `p_q - p_k >= 512` → masked. Simpler, consistent with the
     already-written engine design and llama.cpp.
  2. Match HF `fa3.py` exactly: allow `p_q - p_k <= 512` (513 positions incl.
     current), i.e. change the mask condition to `p_q - p_k > 512` and the SWA
     ring must hold at least 513 live positions (`R >= 512 + n_chunk` would
     need `n_chunk + 513` consecutive slots; `R = 1024` still suffices for
     `n_chunk <= 511`, but `n_chunk = 512` needs 1025 slots → would require
     `R = 2048` or a different scheme).
  Recommendation: keep option 1 (512 incl. current) for v1, documented as an
  intentional 1-token boundary difference from `fa3.py`; if exact HF logits
  parity is required later, switch the mask predicate to `p_q - p_k > 512` and
  enlarge the SWA ring to 2048 (or process prefill chunks of ≤ 511 tokens).
  Note that the discrepancy only affects positions `p >= 512` in SWA layers.

### 3.7 llama.cpp Maple cross-check

`third_party/llama.cpp/src/models/maple.cpp` and `llama-graph.cpp` confirm:

- `swiglu_clamp_exp` filled with `7.0f`; `is_swa_impl` loaded from
  `sliding_window_pattern`; `swa_type = LLAMA_SWA_TYPE_STANDARD`.
- QK-norm applied to Q and K per head before RoPE; RoPE applied only inside
  `if (hparams.is_swa(il))`; `n_rot = 64`; `LLAMA_ROPE_TYPE_NEOX`.
- Attention: `ggml_flash_attn_ext(q, k, v, kq_mask, scale = 1/sqrt(head_dim),
  max_bias = 0, logit_softcap = 0)` with `GGML_PREC_F32` precision; Q/K/V
  permuted `(0, 2, 1, 3)` giving shapes `Q = [128, n_q, 16, batch]`,
  `K = V = [128, n_kv, 4, batch]`.
- MoE: `build_moe_ffn(..., LLM_FFN_SILU, norm_w=true, w_scale=1.0,
  gating=LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, ...)`; router weight is F32;
  softmax over 256; top-8; renormalize selected weights; clamped SwiGLU as
  above.
- Output: final `output_norm` RMSNorm then LM head (`output.weight`), no bias.
- Mask tensor: F16 contiguous, values `0` (keep) and `-INFINITY` (drop);
  llama.cpp mask fill applies causal `p0 > p1` and SWA `p1 - p0 >= 512` for
  SWA layers, and masks empty/non-sequence cells.

---

## 4. FlashAttention reuse on sm_61: kernel selection

Relevant properties of the target: NVIDIA Pascal GP104 (GTX 1060), compute
capability **6.1** (`sm_61`), 6 GB VRAM, warp size 32.
On this arch:
- `turing_mma_available(cc) = false`, `volta_mma_available(cc) = false`;
  no tensor-core MMA paths.
- `FP16_AVAILABLE` is defined (`__CUDA_ARCH__ >= 600`).
- `FAST_FP16_AVAILABLE` is **false** at `__CUDA_ARCH__ == 610` (llama.cpp
  excludes CC 6.1 because of slow `__half2` arithmetic), so TILE uses the
  **FP32 internal path** (`Q_tmp` float, `KV_tmp` float, `KQ` float, `VKQ`
  float2).
- `V_DOT2_F32_F16_AVAILABLE` is only defined for HIP, so not on sm_61.
- `ggml_cuda_get_max_cpy_bytes()` returns **8** for `__CUDA_ARCH__ < 700`.
- `ggml_cuda_dp4a` uses `__dp4a` for `__CUDA_ARCH__ >= 610` (available on
  sm_61).
- `FLASH_ATTN_AVAILABLE` is defined unless `GGML_CUDA_NO_FA`; it is not
  arch-gated. `ggml_cuda_flash_attn_ext_supported` returns true for the
  Maple shapes below.

`ggml_cuda_get_best_fattn_kernel` for `K=V=Q4_0`, `D=128`, GQA 4, mask present,
`K->ne[1] % 256 == 0`:
- `can_use_vector_kernel = true` (D ∈ {64,128,256} and quant types supported).
- Without tensor cores, it selects:
  - **VEC** if `Q->ne[1] <= 2` (`n_q <= 2`);
  - **TILE** otherwise (`n_q > 2`).
- If `K->ne[1] % 256 != 0`, VEC eligibility and TILE GQA optimization are
  disabled; llama.cpp always pads `n_kv` to a multiple of 256 (`n_pad` logic
  in §6.2).

Engine plan:
- Phase 1: use VEC for both decode (`n_q = 1`) and prefill (any `n_q > 1`
  with `ncols=2`), `parallel_blocks = 1`. This is simplest and was validated
  for `n_q=1` and `n_q=8`.
- Phase 2: add TILE for `n_q > 2` (matching llama.cpp selection and faster for
  prefill), plus split-K/combine for VEC (and TILE stream-K if desired) for
  long KV.

---

## 5. Exact source files and include graph

Use the real upstream kernel headers **unmodified**, and supply a local
`common.cuh` shim plus a custom launcher:

| File | Role | Include / notes |
|---|---|---|
| `third_party/llama.cpp/ggml/src/ggml-common.h` | real | defines `QK_K`, `QK4_0`, `block_q4_0`, `block_tq1_0`, etc., and `QR*/QI*` constants. Include with `#define GGML_COMMON_DECL_CUDA` (and `GGML_COMMON_IMPL_CUDA` if the quant tables are pulled) **before** including it; this makes `ggml_half = half`, `ggml_half2 = half2`, and makes the `static_assert`s pass. |
| `third_party/llama.cpp/ggml/src/ggml-cuda/fattn-vec.cuh` | real | includes only `"common.cuh"` and `"fattn-common.cuh"`. Defines `flash_attn_ext_vec<D,ncols,type_K,type_V,use_logit_softcap>` and host case helpers. |
| `third_party/llama.cpp/ggml/src/ggml-cuda/fattn-tile.cuh` | real | includes only `"common.cuh"` and `"fattn-common.cuh"`. Defines TILE config table, `flash_attn_tile<DKQ,DV,ncols1,ncols2,use_logit_softcap>`, host dispatch. |
| `third_party/llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh` | real | includes `"common.cuh"`, `"convert.cuh"`, `"vecdotq.cuh"`. Provides `launch_fattn<DV,ncols1,ncols2>`, `ggml_cuda_flash_attn_ext_get_f16_extra_data`, Q4_0 K-dot/V-dequant helpers, `flash_attn_combine_results`, `flash_attn_mask_to_KV_max`, `flash_attn_stream_k_fixup_*`, `FATTN_KQ_STRIDE = 256`. |
| `third_party/llama.cpp/ggml/src/ggml-cuda/convert.cuh` | real (declarations) | declares `to_fp16_cuda_t`, `ggml_get_to_fp16_cuda`, `ggml_get_to_fp16_nc_cuda`, `ggml_cuda_cast`, etc. We only need to implement the Q4_0 function (and stub the nc variant) ourselves, avoiding `convert.cu`. |
| `third_party/llama.cpp/ggml/src/ggml-cuda/vecdotq.cuh` | minimal shim (or real) | `fattn-common.cuh` includes it and references `vec_dot_q8_0_q8_1_impl` inside an unused-for-Q4_0 template; a minimal definition suffices. The real file can be used if its other includes (`common.cuh`) resolve, but the shim keeps compile time/dependencies small. |
| local `common.cuh` | shim (replaces `ggml/src/ggml-cuda/common.cuh`) | supplies macros/types/helpers listed in §7; must be on the include path ahead of any real one (we do not copy the real `common.cuh` into the shim dir). |
| local launcher `.cu` | new engine code | includes `fattn-vec.cuh` and `fattn-tile.cuh` directly, instantiates only the needed templates, and launches with plain `<<<>>>`. Do **not** include `fattn.cu` (it instantiates all quant/arch variants and pulls backend dispatch, `ggml-cuda.cu`, etc.). |

Why not link all of ggml-cuda: `fattn.cu` drags in the backend context,
device management, all quant variants, MMA/WMMA paths, and `convert.cu`
conversion tables. The two kernel headers are self-contained once `common.cuh`
and `ggml-common.h` resolve.

Note on `ggml-common.h` include guard: the file's structure is
`#ifndef GGML_COMMON_DECL ... #elif ... #endif`, then a second section for
`GGML_COMMON_IMPL`. Define `GGML_COMMON_DECL_CUDA` before first include; the
shim in `/tmp/opencode/fa_shim_test/common.cuh` also defines
`GGML_COMMON_IMPL_CUDA` (harmless; provides the quant tables if needed).

---

## 6. Kernel interfaces, layouts, and launcher design

### 6.1 Shapes and arguments

After llama.cpp's `ggml_permute(0,2,1,3)` and the FA result convention:

- `Q`: F32 (or F16 converted to F32 staging by launcher; upstream requires
  `Q->type == F32` in `launch_fattn`), logical shape `[D=128, n_q, n_h=16,
  n_seq=batch]`, contiguous: `nb[0] = 4`, `nb[1] = 128*4 = 512`,
  `nb[2] = n_q*512`, `nb[3] = n_q*16*512`. For a single sequence batch=1.
- `K`: `Q4_0` (for VEC) or F16 (for TILE), logical shape `[128, n_kv, 4,
  batch]`; see §6.2 for exact byte strides.
- `V`: same shape/type/strides as K (independent buffer in this engine; not a
  K view). V is **not** transposed (`v_trans = false`): `build_attn_mha`
  computes `v_trans = v->nb[1] > v->nb[2]`; the cache's `get_v` view has
  `ne = [128, 4, n_kv, ns]`, `nb = [18, 72, 288, 288*kv_size]`, so
  `72 > 288` is false. After `ggml_permute(0,2,1,3)`, both K and V are
  `[128, n_kv, 4, batch]` with token stride `nb[1] = 288`, head stride
  `nb[2] = 72`, stream stride `nb[3] = 288*kv_size`. The FA kernel therefore
  receives `nb11 = nb21 = 288`, `nb12 = nb22 = 72`,
  `nb13 = nb23 = 288*kv_size` (§6.2).
- `mask`: F16 contiguous, shape `[n_kv, n_q, 1, n_seq]` (see §6.4), or null
  when no mask is needed (not our case: causal always needs a mask unless
  `n_q == 1 && n_kv == 1`).
- `dst`: F32 contiguous, shape `[D=128, n_h=16, n_q, n_seq]` =
  `[128, 16, n_q, batch]`, size `128*16*n_q*batch*4` bytes.
  - Element address written by VEC when `gridDim.y == 1`:
    `dst[(((sequence*n_q + q)*16 + head)*1 + 0)*128 + d]`, i.e. the expected
    `[d][head][q][seq]` layout.
  - With `gridDim.y = parallel_blocks > 1`, VEC writes partials to a temp
    buffer of size `parallel_blocks * nelements(dst)` and metadata
    `float2(KQ_max, KQ_sum)` per `(q, head, seq, partial_block)`, then runs
    `flash_attn_combine_results<D>`.
- `scale = 1/sqrt(128)`, `max_bias = 0`, `logit_softcap = 0`, precision
  `GGML_PREC_F32` (op param int32[3] = 10). `m0`, `m1`, `n_head_log2` are
  irrelevant when `max_bias == 0` (slope = 1), but the kernel still takes
  them; pass `n_head_log2 = 16` (for 16 heads) or any consistent value and
  `m0 = m1 = 1.0f`.

### 6.2 KV cache memory layout expected by the kernels

All layers use Q4_0 KV (Phase 1 and TILE with conversion). One token of K or V
is 4 KV heads × 128 dims × Q4_0 = 4 × 4 blocks × 18 B = **288 bytes**.

Physical buffer per cache (per layer or per SWA/full group), slot-major:

```
address(slot, kv_head, block) = base + slot*288 + kv_head*72 + block*18   [bytes]
slot    in [0, n_slots)
kv_head in [0, 4)
block   in [0, 4)     (32 values per block; block*32 .. block*32+31 = dims)
```

So each token's 512 Q4_0 values (4 heads × 128) are contiguous 288 bytes:
`[slot][head 0: 4 blocks][head 1: 4 blocks][head 2: 4 blocks][head 3: 4 blocks]`.
K and V are separate buffers with identical layout.

The tensor descriptor passed to the kernel is the logical 4-D view:

- `ne = {128, n_kv, 4, batch}` (batch=1),
- `nb[0] = 18` (block size of Q4_0),
- `nb[1] = 288` (token stride),
- `nb[2] = 72` (head stride),
- `nb[3] = 288 * n_slots` (stream/sequence stride; unused when batch=1 but
  must be set to the real allocation stride if batch>1),
- `type = GGML_TYPE_Q4_0`, `data = base`.

Equivalently, ggml creates the cache as `[512, n_slots, n_stream]` and
`get_k`/`get_v` returns a view `ne=[128, 4, n_kv, ns]`,
`nb=[18, 72, 288, 288*kv_size]`; after permute `(0,2,1,3)` the kernel sees
`nb11 = 288`, `nb12 = 72`, `nb13 = 288*kv_size`. This matches the test shim
layout and `docs/ENGINE_DESIGN.md` §4.3.

Padding / `n_kv` rules:
- llama.cpp's `get_n_kv` pads `n_kv` to a multiple of `n_pad_cur = max(n_pad,
  256)`, with `n_pad = 1` default and `cparams.n_ctx` padded to 256:
  `n_kv = max(min(cells.size(), max(n_pad_cur, GGML_PAD(used_max_p1, n_pad_cur))))`.
  In practice `n_kv_runtime = ceil256(p_max + 1)` (clamped by capacity).
- `n_kv % 256 == 0` is required for:
  - VEC eligibility and TILE GQA optimization (`K->ne[1] % FATTN_KQ_STRIDE == 0`
    with `FATTN_KQ_STRIDE = 256`);
  - safe TILE ncols2=4 loop (no OOB checks; processes `nbatch_fa` = 32 or 64
    tokens per iteration, so `n_kv` must be a multiple of `nbatch_fa`; 256
    satisfies both);
  - KV_max optimization alignment (only active for `n_q >= 1024` or batch>1,
    so inactive for typical Maple single-sequence prefill chunks ≤ 512).
- VEC's inner loop processes `nthreads = 128` KV tokens per iteration with no
  per-token bounds check; `n_kv` must be a multiple of 128 at minimum, and we
  standardize on 256.
- Unused slots `[used, n_kv)` must be finite (zero-initialize KV allocations
  once at startup). Masked slots with `-inf`/`-65504` still compute
  `QK dot` before adding the mask; NaN/Inf in unused K/V payloads can poison
  softmax (`NaN` + mask, `fmaxf`, `expf`) even though the mask value is
  huge-negative. Zero-initialized Q4_0 blocks (`d=0, qs=0`) dequantize to 0
  and are safe.
- SWA cache: llama.cpp's `llama_kv_cache_iswa` uses a linear cell array for
  SWA too (no pointer ring in the kernel). It sizes the SWA cache as
  `size_swa = GGML_PAD(min(size_base, n_swa*(unified?1:n_seq_max) + n_ubatch), 256)`
  unless `swa_full` (default true → `size_swa = size_base`); slot reuse is
  masked by position, not by ring arithmetic. The engine design instead uses a
  1024-slot ring for SWA layers (`slot = pos & 1023`) with position-derived
  masks; both work with the kernels because the kernels only see a linear
  `[0, n_kv)` buffer plus an additive mask. Ring size 1024 is safe for chunk
  sizes ≤ 512 with the 512-including-current window (see
  `docs/ENGINE_DESIGN.md` §4.2 and the 513 caveat in §3.6).
- For a ring buffer, `n_kv_slide = min(1024, max(256, ceil256(p+1)))`
  (or simply always pass `n_kv = 1024` once `p >= 1023`; early on, passing
  `ceil256(p+1)` avoids work and is valid because slots beyond `p` are
  masked). Full cache: `n_kv_full = min(n_ctx_cap, max(256, ceil256(p+1)))`.
  Both are multiples of 256.

### 6.3 VEC kernel (`fattn-vec.cuh`)

- Threads: `ggml_cuda_fattn_vec_get_nthreads_host(cc) = 128`; block dim
  `(32, 4, 1)` (`warp_size=32`, `nwarps=4`).
- For `D=128`, Q4_0 K/V:
  - `nthreads_KQ = 32`, `nthreads_V = 32`;
  - `V_rows_per_thread = 4`, `V_cols_per_iter = 1` (on sm_61,
    `V_DOT2_F32_F16_AVAILABLE` is false, so V is dequantized to `float` via
    `dequantize_V_q4_0<float,4>`; VKQ accumulator is `float2`).
- Template instantiations:
  - decode `n_q == 1`: `flash_attn_ext_vec<128, 1, GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_0, false>`, launcher template `launch_fattn<128, 1, 1>`
    (`ncols1=1`, `ncols2=1`).
  - prefill `n_q > 1`: `flash_attn_ext_vec<128, 2, GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_0, false>`, `launch_fattn<128, 2, 1>`.
  - `use_logit_softcap = false` (softcap = 0).
  - Note `launch_fattn<DV, ncols1, ncols2>` takes `ncols1 = cols_per_block`
    (1 or 2) and `ncols2 = 1`; it is **not** `<128, n_q, ...>`.
- Shared memory: `nbytes_shared = 0` (static shared arrays inside the kernel).
- Grid (upstream `launch_fattn`):
  - `ntiles_x = ceil(n_q / ncols)`;
  - `ntiles_z_gqa = ceil(gqa_ratio / ncols2) = 4` (ncols2=1, gqa=4);
  - `blocks_num.x = ntiles_x`, `blocks_num.y = parallel_blocks`,
    `blocks_num.z = ntiles_z_gqa * K->ne[2] * Q->ne[3] = 4*4*batch = 16*batch`
    (one block per (head, batch) for a given q tile and KV split).
  - Kernel mapping: `sequence = blockIdx.z / ne02` (ne02 = 16 = Q heads),
    `head = blockIdx.z % 16`; `gqa_ratio = ne02 / ne12 = 4`;
    Q base `= Q + nb03*sequence + nb02*head + nb01*ic0`;
    K base `= K + nb13*sequence + nb12*(head/4)`;
    V base likewise; mask base
    `= mask + nb33*(sequence % ne33) + nb31*ic0`.
- KV loop: `k_VKQ_max = KV_max ? ... : ne11` (`ne11 = n_kv`);
  starts at `k_VKQ_0 = blockIdx.y * 128`, increments by
  `gridDim.y * 128`; each iteration advances K by `gridDim.y*128*nb11`
  (bytes), V by `gridDim.y*128*nb21`, mask by `gridDim.y*128` halfs.
  Inside, the 4 warps cover 128 tokens per iteration: with
  `nthreads_KQ = 32`, `i_KQ = threadIdx.y*32 + i_KQ_0` for
  `i_KQ_0 = 0..31`, so warp `threadIdx.y` handles the 32-token chunk
  `[32*y, 32*y+31]` and each lane `threadIdx.x` handles one 4-int chunk of
  the 128-dim dot, followed by `warp_reduce_sum<32>`.
  `K + i_KQ*nb11` steps 288 B per token, and the
  Q4_0 K-dot reads blocks at `K_q4_0[ib].qs` using `ggml_cuda_memcpy_1<4,2>`
  and `dp4a` with Q quantized to q8_1 (`QI8_1 = 8`). Formula:
  `sum += __half2float(K_q4_0[ib].d) * (sumi*Q_ds.x - (8/QI8_1)*Q_ds.y)`;
  Q scale (`1/sqrt(128)`) is baked into the q8_1 quantization.
- Mask read: `maskh = (const half*)(mask + nb33*(sequence%ne33) + nb31*ic0)`;
  within the loop `sum += slope * __half2float(maskh[j*ne11 + i_KQ])`
  (`j` = query column 0 or 1 within the block; `slope = 1` because
  `max_bias = 0`). This confirms mask layout row-major `[q][kv]` with row
  stride `ne11` halfs (i.e. `mask->nb[1] = 2*n_kv`).
- Output:
  - `gridDim.y == 1`: normalized output written directly to `dst` at
    `(((sequence*n_q + q)*16 + head)*1 + 0)*128 + d`.
  - `gridDim.y > 1`: writes unnormalized `VKQ` partials to `dst_tmp` and
    `dst_tmp_meta[((sequence*n_q + q)*16 + head)*gridDim.y + blockIdx.y] =
    float2(KQ_max, KQ_sum)`; then `flash_attn_combine_results<D>` combines.
- Split-K details in `launch_fattn`:
  - `parallel_blocks` starts at `max_blocks_per_sm` (from
    `cudaOccupancyMaxActiveBlocksPerMultiprocessor`), is clamped to
    `ntiles_KV = ceil(n_kv / nbatch_fa)` with `nbatch_fa = D = 128` for VEC,
    and may be increased in a wave-efficiency search. For long KV this is
    almost always `> 1`, so the real launcher allocates:
    `dst_tmp = parallel_blocks * nelements(dst)` floats,
    `dst_tmp_meta = parallel_blocks * nrows(dst)` `float2`s.
  - `KV_max` optimization: allocated/launched only when `mask &&
    K->ne[1] % 256 == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1)`. Kernel
    `flash_attn_mask_to_KV_max<ncols1>`, grid `(ntiles_x, Q->ne[3], 1)`,
    block `(128, 1, 1)` (`FATTN_KQ_STRIDE/2 = 128`), scans
    `half2` mask tiles for `isinf` and stores the last non-all-masked
    256-token tile bound per (q tile, sequence). For `n_q <= 512`, batch=1,
    KV_max is null.
- Phase-1 simplification: custom launcher with `blocks_num.y = 1` (grid y=1)
  avoids `dst_tmp`, `dst_tmp_meta`, combine, and KV_max entirely; the kernel
  writes the final normalized F32 output directly. For `n_q > 1` use
  `ncols=2` and `grid.x = ceil(n_q/2)`; the kernel checks
  `ic0 + j < n_q` for the odd tail. This was validated in the shim test.

### 6.4 TILE kernel (`fattn-tile.cuh`) on sm_61

- Config lookup `ggml_cuda_fattn_tile_get_config(DKQ=128, DV=128, ncols)` on
  the FP32 path (`FAST_FP16_AVAILABLE` false). Relevant entries
  `(ncols → nthreads, occupancy, nbatch_fa, nbatch_K)`:
  - 2 → (128, 3, 64, 64)
  - 4 → (128, 3, 32, 128)
  - 8 → (128, 3, 64, 128)
  - 16 → (128, 3, 32, 128)
  - 32 → (256, 2, 64, 64)
- GQA optimization in host dispatch:
  - `gqa_limit = 16` when NVIDIA, `gqa_ratio <= 4`, `DV <= 256` (true here);
  - `use_gqa_opt = mask && max_bias == 0 && Q->ne[1] <= gqa_limit &&
    K->ne[1] % 256 == 0`;
  - if `use_gqa_opt`: `ncols2 = gqa_ratio = 4`; else `ncols2 = 1`.
- Exact selection for `D=128`, `gqa_ratio=4`, sm_61:
  - `n_q == 1`: `use_gqa_opt=true`, `ncols = 4`, `ncols1=1`, `ncols2=4` →
    `flash_attn_tile<128,128,1,4,false>`, `launch_fattn<128,1,4>`,
    nthreads=128, nbatch_fa=32.
  - `n_q == 2`: `ncols=8`, `ncols1=2`, `ncols2=4` →
    `flash_attn_tile<128,128,2,4,false>`, `launch_fattn<128,2,4>`,
    nthreads=128, nbatch_fa=64.
  - `n_q == 3..4`: `ncols=16`, `ncols1=4`, `ncols2=4` →
    `flash_attn_tile<128,128,4,4,false>`, `launch_fattn<128,4,4>`,
    nthreads=128, nbatch_fa=32.
  - `n_q == 5..16`: `ncols=32`, `ncols1=8`, `ncols2=4` →
    `flash_attn_tile<128,128,8,4,false>`, `launch_fattn<128,8,4>`,
    nthreads=256, nbatch_fa=64.
  - `n_q > 16`: `use_gqa_opt=false`, `ncols2=1`, `ncols=32`, `ncols1=32` →
    `flash_attn_tile<128,128,32,1,false>`, `launch_fattn<128,32,1>`,
    nthreads=256, nbatch_fa=64.
  - (TILE is only selected by llama.cpp for `n_q > 2`; the `n_q=1,2` rows are
    shown for completeness if one ever dispatches TILE manually. Our plan:
    TILE for `n_q >= 3`; VEC for `n_q <= 2`.)
- Grid: `ntiles_x = ceil(n_q / ncols1)`;
  `ntiles_z_gqa = ceil(gqa_ratio / ncols2)` = 1 when ncols2=4, else 4;
  `blocks_num.x = ntiles_x`, `blocks_num.y = parallel_blocks` (split-K, or 1
  in Phase 1 custom launcher), `blocks_num.z = ntiles_z_gqa * K->ne[2] *
  Q->ne[3]` = `4*batch` when ncols2=4, `16*batch` when ncols2=1.
  Kernel mapping: `sequence = blockIdx.z / (ne02/ncols2)` (ne02=16 → /4 when
  ncols2=4), `head0 = blockIdx.z*ncols2 - sequence*ne02`; each block handles
  `ncols2` Q heads sharing KV head `head0 / gqa_ratio`.
- Q staging: `Q_f` is F32 read into `Q_tmp` (float on sm_61), multiplied by
  `scale` at load time. `Q_tmp` is shared memory; Q is accessed with
  `nb01` (512 B), `nb02` (n_q*512 B), `nb03` (16*n_q*512 B).
- K/V staging: TILE reads `K_h2`/`V_h2` as `const half2*` (F16!) even though
  `KV_tmp` is float; on sm_61 each `half2` is converted to `float2` when
  loaded into `KV_tmp`. Therefore **TILE requires F16 K/V** (`need_f16_K =
  need_f16_V = true` when the cache is Q4_0). The host launcher converts
  Q4_0 → F16 before launch (§6.5).
- TILE indexing with converted F16 K/V:
  - `stride_K2 = nb11 / 4` (half2 units per KV token),
    `stride_V2 = nb21 / 4`;
  - `stride_mask = nb31 / 2` (halfs per query row = n_kv);
  - `K_h2 = K + nb13*sequence + nb12*(head0/gqa_ratio)`;
  - V likewise with `nb23`, `nb22`;
  - `maskh = mask + nb33*(sequence % ne33)`;
  - inner read: `K_h2 + k_VKQ_0*stride_K2 + k_KQ_0/2` (and V analog),
    `mask[j*stride_mask + k_VKQ_0 + i_KQ]`.
  - For ncols2=4, the main loop has no OOB checks and advances by
    `gridDim.y * nbatch_fa`; `n_kv` multiple of 256 ensures safety. For
    ncols2=1, a tail iteration with OOB checks handles non-multiple lengths.
- TILE output layout: same F32 `[D, 16, n_q, batch]` as VEC; when
  `parallel_blocks > 1` (grid y > 1), TILE uses `dst_tmp` + metadata and
  `flash_attn_combine_results`, or stream-K fixup depending on arch; Phase 1
  custom launcher uses grid y=1.

### 6.5 TILE F16 conversion layout and extra buffers

For TILE, `launch_fattn` converts K and V from Q4_0 to F16 when
`need_f16_K/V = true`. Key finding: `ggml_is_contiguously_allocated(K)` is
**true** for the permuted Q4_0 view. Why: `ggml_nbytes` for a quantized tensor
is `ne0*nb0/blck_size + Σ_{i>=1}(ne_i-1)*nb_i`; with `ne = [128, n_kv, 4, 1]`,
`nb = [18, 288, 72, 288*n_kv]`:
`128*18/32 + (n_kv-1)*288 + 3*72 = 72 + 288*n_kv - 288 + 216 = 288*n_kv`,
which equals `nelements*18/32 = 128*n_kv*4*18/32 = 288*n_kv`. So the buffer is
dense and the fast path is used.

- Conversion: sequential `to_fp16(K_data, K_f16, ggml_nelements(K), stream)`
  over the underlying `[512, n_kv]` Q4_0 buffer (i.e. `n_kv * 512` values in
  slot-major order: token 0 head 0 dims 0..127, token 0 head 1, ..., token 1
  head 0, ...). Result is a dense token-major F16 array:
  `[n_kv][4 heads][128 dims]` = `[n_kv][512]` halfs.
- Strides after conversion (derived in `launch_fattn` as
  `nb = nb * blck_size * sizeof(half) / type_size`):
  - token stride: `288 * 32 * 2 / 18 = 1024 B` (`nb11 = nb21 = 1024`);
  - head stride: `72 * 64 / 18 = 256 B` (`nb12 = nb22 = 256`);
  - stream stride: `nb13 = nb23 = 1024 * n_kv` bytes (for batch=1 unused).
  - In half2 units for TILE: `stride_K2 = 1024/4 = 256` half2 per token;
    `stride_V2 = 256`.
- Extra buffer placement expected by `ggml_cuda_flash_attn_ext_get_f16_extra_data`:
  - `data.end = (uintptr_t)dst->data + ggml_nbytes(dst)`;
  - if `need_f16_K`: `data.end = GGML_PAD(data.end, 128)`, `data.K = data.end`,
    `data.end += nelements(K) * 2` bytes;
  - if `need_f16_V`: if V is a K view (`V->view_src == K` or same view
    src+offset), `data.V = data.K` (no extra space); else
    `data.end = GGML_PAD(data.end, 128)`, `data.V = data.end`,
    `data.end += nelements(V) * 2` bytes.
  - Total allocation size returned by `ggml_cuda_flash_attn_ext_get_alloc_size`:
    `f16_extra.end - (uintptr_t)dst->data` (i.e. `dst` bytes + alignment +
    K F16 buffer + alignment + V F16 buffer). With our independent K/V
    buffers, allocate:
    `dst_f32[n_q*16*128]` followed by 128-byte-aligned
    `K_f16[n_kv*512]` and `V_f16[n_kv*512]` (each 2 bytes per element).
- In Phase 1, a custom launcher can use separate standalone F16 buffers
  (allocated once, sized `max_n_kv*512*2` each) instead of appending them to
  `dst`; `launch_fattn`'s extra-data logic is only needed if calling the
  upstream `launch_fattn`. Validated in the shim test:
  - `dequant_q4_0_to_f16_kernel`: one block per Q4_0 block, 16 threads
    (or 32), each thread handles `j` and `j+16` nibble halves:
    `out[j] = fp16(((qs[j] & 0xF) - 8) * d)`,
    `out[j+16] = fp16(((qs[j] >> 4) - 8) * d)`.
    Sequential block order over the `[512, n_kv]` buffer gives the exact
    token-major `[token][head][dim]` F16 layout above.
  - Only `ggml_get_to_fp16_cuda(GGML_TYPE_Q4_0)` and a stub
    `ggml_get_to_fp16_nc_cuda` need to be supplied; `convert.cuh` is header
    declarations only.

### 6.6 Mask tensor layout and generation

The FA kernels consume an additive F16 mask:

- Shape: `[n_kv, n_q, 1, n_seq]`, contiguous (row-major in ggml order:
  fastest dim is `n_kv`).
- Strides: `nb[0] = 2` (F16), `nb[1] = 2 * n_kv`, `nb[2] = 2 * n_kv * n_q`,
  `nb[3] = 2 * n_kv * n_q * n_seq`. With `n_seq = 1`: `nb31 = 2*n_kv`,
  `nb32 = nb33 = 2*n_kv*n_q`.
- Kernel params: `ne31 = mask->ne[1] = n_q`, `ne32 = mask->ne[2] = 1`,
  `ne33 = mask->ne[3] = n_seq`, `nb31 = mask->nb[1]`, `nb32 = mask->nb[2]`,
  `nb33 = mask->nb[3]`.
- Element `(q, s)` at byte offset `q * (2*n_kv) + s * 2`.
  VEC reads `maskh[j*ne11 + i_KQ]` with `maskh = mask + nb33*seq +
  nb31*ic0`; TILE reads `maskh[j*stride_mask + k_VKQ_0 + i_KQ]` with
  `stride_mask = nb31/2 = n_kv`.
- Values:
  - `0.0h` (0x0000) = attend;
  - masked = `-INFINITY` cast to F16 (0xFC00) in llama.cpp
    (`llama_cast<T>(-INFINITY)` with `T = half`), or `-65504.0h` (0xFBFF,
    `-HALF_MAX_HALF`) as chosen in `docs/ENGINE_DESIGN.md`. Both work
    numerically: the kernels add the mask to the QK score, initialize
    `KQ_max = -FLT_MAX/2`, and compute `expf(score - max)`; `-inf` and
    `-65504` both yield `0` weight. `-65504` avoids IEEE `-inf` arithmetic
    and is the engine convention. (Never use `NaN`; and keep masked K/V
    payloads finite as noted in §6.2.)
- Mask semantics (llama.cpp `llama_kv_cache::set_input_kq_mask`):
  for query position `p1` and key position `p0` in slot `s`:
  - if slot empty / wrong sequence / `s` outside written cells → drop;
  - if `p0 > p1` → drop (causal future);
  - if SWA layer and `p1 - p0 >= n_swa` → drop (`n_swa = 512`,
    `LLAMA_SWA_TYPE_STANDARD`); equivalently keep `p1 - p0 < 512`;
  - otherwise keep (`0.0h`).
  - Full layers: only causal (`p0 <= p1`) and valid-sequence conditions.
- For the engine ring buffer (slot `s = pos & 1023`), the SWA mask for query
  position `p` is: keep iff `s < n_kv_slide` and `d = (p - s) & 1023`
  satisfies `d <= min(511, p)` (512-incl-current; if switching to HF parity
  use `d <= min(512, p)` and ring 2048 as discussed). For a prefill chunk
  `[p0, p0+n-1]`, query row `t` has position `p = p0 + t`; the same predicate
  applies. Full cache mask: keep iff `s <= p` and `s < n_kv_full` (and slot
  holds a written position).
- All 18 SWA layers share one `[n_q][n_kv_slide]` mask per call (same window,
  same positions); all 6 full layers share one `[n_q][n_kv_full]` mask.
  Regenerate only when `(p0, n_tokens, n_kv)` changes.
- Mask buffer size: F16. Decode (`n_q=1`): full `n_kv_full*2` B (≤128 KiB for
  64k context), SWA `n_kv_slide*2` B (≤2 KiB for 1024). Prefill (`n_q=512`):
  full `512*65536*2 = 64 MiB` at 64k context; SWA `512*1024*2 = 1 MiB`.
  (For 131072 context full mask would be 128 MiB; engine design caps v1 at
  65536.)
- Mask fill can be a small custom CUDA kernel; one launch per mask per step
  (both masks before the layer loop). `docs/ENGINE_DESIGN.md` §4.4 has the
  exact fill kernels.

### 6.7 Phase plan for the launcher

Phase 1 (correctness-first, VEC-only):
- Instantiate only:
  - `flash_attn_ext_vec<128, 1, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, false>`
    (decode, `n_q == 1`),
  - `flash_attn_ext_vec<128, 2, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, false>`
    (prefill, `n_q > 1`).
- Custom host launcher (no `ggml_backend_cuda_context`, no `launch_fattn`):
  - block dim `(32, 4, 1)` (128 threads);
  - grid `(ceil(n_q/ncols), 1, 16*batch)`; for batch=1: `(ceil(n_q/ncols), 1, 16)`;
  - `nbytes_shared = 0`;
  - pass `Q` F32 `[128,n_q,16,batch]`, K/V Q4_0 pointers with
    `nb11=288, nb12=72, nb13=288*n_slots`, mask pointer/ne/nb, dst F32,
    `KV_max=nullptr`, `dst_meta=nullptr`, `scale=1/sqrt(128)`,
    `max_bias=0, m0=m1=1, n_head_log2=16, logit_softcap=0`.
  - `gridDim.y == 1` → kernel writes normalized final output directly.
- Works for all `n_q` (decode and prefill) and both mask types; no F16
  conversion, no extra buffers, no combine kernel.

Phase 2 (performance parity with llama.cpp):
- Add TILE for `n_q >= 3` using the exact config table in §6.4 (real
  `flash_attn_tile` templates: `<128,128,4,4,false>` for `n_q=3..4`,
  `<128,128,8,4,false>` for `n_q=5..16`, `<128,128,32,1,false>` for
  `n_q > 16`; `<128,128,1,4,false>` / `<128,128,2,4,false>` only if needed).
- Add Q4_0→F16 conversion kernel (§6.5) + F16 K/V buffers (either standalone
  or appended to `dst` in the `get_f16_extra_data` layout if adopting
  `launch_fattn`).
- Add split-K for VEC (`parallel_blocks > 1`, `dst_tmp`,
  `dst_tmp_meta`, `flash_attn_combine_results<128>`), and optionally
  TILE stream-K/fixup (only relevant for very large `n_q`/batch; sm_61 is
  not Ada, so upstream only uses stream-K when `tiles_efficiency_percent <
  75`).
- KV_max mask-to-KV_max optimization only matters for `n_q >= 1024` or
  batch>1; optional, can be skipped in v1 since prefill chunks are ≤ 512 and
  batch=1.

Phase 3 (optional):
- TILE F16/Q4_0 fusion or a custom MMA-free kernel if profiling shows TILE
  conversion overhead is significant; on GTX 1060 the Q4_0→F16 conversion
  cost is small relative to the TQ1_0 MoE GEMMs.

---

## 7. Minimal `common.cuh` shim: required symbols and gotchas

The real `ggml-cuda/common.cuh` pulls in the ggml backend, device pool,
CUDA error macros, architecture helpers, and more. The local shim only needs
what `fattn-vec.cuh`, `fattn-tile.cuh`, `fattn-common.cuh`, `convert.cuh`,
and `vecdotq.cuh` use. The validated shim is in `/tmp/opencode/fa_shim_test/`
(reference; not part of the repo).

Required definitions:

1. Includes / basic types:
   - `<cuda_runtime.h>`, `<cuda_fp16.h>`, `<cuda_bf16.h>`, `<cstdint>`,
     `<cstddef>`, `<cstdio>`, `<cstdlib>`, `<cstring>`, `<cfloat>`,
     `<cmath>`, `<cassert>`, `<algorithm>`, `<type_traits>`, `<limits>`,
     `<memory>`.
   - `#define GGML_COMMON_DECL_CUDA` (and optionally
     `GGML_COMMON_IMPL_CUDA`) **before** `#include "ggml-common.h"`.
   - Minimal `enum ggml_type` with the exact values used by FA:
     `F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9,
     Q4_K=12, BF16=30` (and any others referenced by the included headers;
     `ggml-common.h` itself defines the block structs/constants, not the
     enum).
   - `GGML_MAX_DIMS 4`; minimal `struct ggml_tensor` with `type`, `op`,
     `ne[4]`, `nb[4]`, `data`, `src[5]`, `op_params[64]`, `view_src`,
     `view_offs`; `GGML_OP_FLASH_ATTN_EXT`.
   - `ggml_blck_size`, `ggml_type_size`, `ggml_element_size`,
     `ggml_nelements`, `ggml_nrows`, `ggml_nbytes`,
     `ggml_is_contiguously_allocated`. **Critical:** `ggml_nbytes` must match
     `ggml.c`'s formula for quantized tensors:
     `ne[0]*nb[0]/blck_size + Σ_{i>=1}(ne[i]-1)*nb[i]`; the fast-path
     `ggml_is_contiguously_allocated` (used by `launch_fattn` to choose the
     sequential TILE conversion) depends on this exact formula.
2. Macros / constants:
   - `WARP_SIZE 32`, `GGML_PAD(x,n)` (`((x)+(n)-1)&~((n)-1)`),
     `GGML_UNUSED`, `GGML_UNUSED_VARS(...)`, `GGML_ASSERT`,
     `GGML_ABORT`, `GGML_CUDA_RESTRICT`, `GGML_CUDA_NAME`, `NO_DEVICE_CODE`,
     `CUDA_CHECK` (and `CUDA_CHECK_GEN`), `GGML_CUDA_MAX_DEVICES`,
     `GGML_CUDA_MAX_STREAMS`.
   - Compute-capability constants: `GGML_CUDA_CC_PASCAL 600`,
     `GGML_CUDA_CC_DP4A 610`, `GGML_CUDA_CC_VOLTA 700`,
     `GGML_CUDA_CC_TURING 750`, `GGML_CUDA_CC_AMPERE 800`,
     `GGML_CUDA_CC_ADA_LOVELACE 890`, `GGML_CUDA_CC_HOPPER 900`,
     `GGML_CUDA_CC_OFFSET_AMD`, `GGML_CUDA_CC_OFFSET_MTHREADS`,
     `GGML_CUDA_CC_IS_NVIDIA/AMD`, `GGML_CUDA_CC_RDNA1/RDNA2`,
     `GGML_CUDA_CC_IS_RDNA`.
   - Arch feature macros:
     ```c
     #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
     #define FP16_AVAILABLE
     #endif
     #if defined(FP16_AVAILABLE) && __CUDA_ARCH__ != 610
     #define FAST_FP16_AVAILABLE
     #endif
     #ifndef GGML_CUDA_NO_FA
     #define FLASH_ATTN_AVAILABLE
     #endif
     ```
     (Do not define `V_DOT2_F32_F16_AVAILABLE` on CUDA; do not define
     `TURING_MMA_AVAILABLE`/`VOLTA_MMA_AVAILABLE`.)
   - `CUDART_HMAX`/`CUDART_HMASK` if needed by helpers.
   - `GGML_CUDA_USE_CUB`/other unused feature macros are not required.
3. Device helpers:
   - `ggml_cuda_pdl_sync()`, `ggml_cuda_pdl_lc()` (no-ops on sm_61).
   - `ggml_cuda_get_physical_warp_size()` returns 32 (constexpr device).
   - `ggml_cuda_get_max_cpy_bytes()`: 16 if `__CUDA_ARCH__ >= 700`, else 8
     (on sm_61 → 8).
   - `ggml_cuda_dp4a(a,b,c)`: `__dp4a` when `__CUDA_ARCH__ >= 610`, else
     scalar int8 dot fallback.
   - `ggml_cuda_mad` overloads: `(float&, float, float)`,
     `(float&, float2, float2)`, `(float&, half2, half2)`,
     `(half2&, half2, half2)`; on sm_61 avoid fast half2 math (use
     `__half22float2` then float multiply-add).
   - `ggml_cuda_memcpy_1<nbytes, alignment=0>` template with
     `static_assert(nbytes <= ggml_cuda_get_max_cpy_bytes() || alignment==0)`;
     copy granularity 1/2/4/8/16 bytes.
   - `ggml_cuda_unroll<n>` template helper.
   - Warp reductions: `warp_reduce_sum` (int, float, float2, half2),
     `warp_reduce_max` (float), `warp_reduce_all`, `warp_reduce_any`
     (shuffle-based; `warp_reduce_all` calls
     `ggml_cuda_get_physical_warp_size()`). `block_reduce` helper if used.
   - `ggml_cuda_hmax`, `ggml_cuda_hmax2` (if referenced; can implement with
     `__hmax`/`fmaxf` or include in shim as needed).
   - Fast division: `init_fastdiv_values(uint64_t)` returning `uint3(mp, L,
     d)` (host, `__host__` callable), `fastdiv`, `fastmodulo`,
     `fast_div_modulo`.
   - `get_alibi_slope(max_bias, h, n_head_log2, m0, m1)` returning `1.0f`
     when `max_bias <= 0` (always in Maple) and the standard formula
     otherwise.
   - `amd_wmma_available(int)`, `amd_mfma_available(int)` stubs returning
     `false`; `ggml_cuda_highest_compiled_arch`; `fast_fp16_available(cc)`.
4. Host scaffolding (needed only if compiling/using `launch_fattn`; a
   Phase-1 custom launcher bypasses most of it, but `fattn-common.cuh` still
   references these types at compile time):
   - `ggml_cuda_device_info` with `devices[i].cc`, `.nsm`,
     `.physical_device`, `device_count`; `ggml_cuda_info()` returning a
     reference; `ggml_cuda_get_device()`, `ggml_cuda_set_device()`.
   - `ggml_cuda_pool` interface (`alloc(size, &actual_size)`, `free(ptr,
     size)`), `simple_cuda_pool` using `cudaMalloc`/`cudaFree`, and
     `ggml_cuda_pool_alloc<T>` (constructors, `alloc`, `get`, destructor).
   - `ggml_backend_cuda_context` with `device`, `stream()`, `pool()`.
   - `ggml_cuda_kernel_launch_params` (`block_nums`, `block_dims`, `shmem`,
     `stream`, constructors) and `ggml_cuda_kernel_launch(kernel, params,
     args...)` doing a plain `kernel<<<p.block_nums, p.block_dims, p.shmem,
     p.stream>>>(...)` followed by `cudaGetLastError()` check. (Upstream may
     use PDL launch attributes on newer arch; sm_61 path is plain `<<<>>>`.)
5. `vecdotq.cuh` shim:
   - `fattn-common.cuh` references `vec_dot_q8_0_q8_1_impl<T,vdr>(v, u,
     d8_0, d8_1)` in the `vec_dot_fattn_vec_KQ_q8_0` template, which is not
     instantiated for Q4_0 K but still parsed. Provide:
     ```c
     template <typename T, int vdr>
     static __device__ __forceinline__ T vec_dot_q8_0_q8_1_impl(
         const int * v, const int * u, const T & d8_0, const T & d8_1) {
         int sumi = 0;
         #pragma unroll
         for (int i = 0; i < vdr; ++i) sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
         return d8_0*d8_1 * ((T)sumi);
     }
     ```
   - Alternatively copy real `vecdotq.cuh` if all its dependencies resolve.
6. `convert.cuh` support:
   - Real header declares `ggml_get_to_fp16_cuda(ggml_type)`,
     `ggml_get_to_fp16_nc_cuda(ggml_type)`, `to_fp16_cuda_t`,
     `to_fp16_nc_cuda_t`, `ggml_cuda_cast`, etc. Implement:
     - `ggml_get_to_fp16_cuda(t)`: return the custom Q4_0→F16 conversion
       launcher for `GGML_TYPE_Q4_0`, else `nullptr`.
     - `ggml_get_to_fp16_nc_cuda(t)`: return `nullptr` (only used for
       non-contiguous tensors; our KV views are contiguously allocated).
   - If using a custom launcher, `ggml_get_to_fp16_cuda` is not even called
     unless TILE conversion goes through `launch_fattn`; still needed to
     satisfy the header/link.

Compile invocation that was verified:

```
nvcc -ccbin g++-14 -arch=sm_61 -std=c++17 \
    --extended-lambda -O2 -I<shim_dir> -I<ggml_src_dir> run_test.cu -o run_test
```

Gotchas found while building the shim:
- `ggml-common.h` without `GGML_COMMON_DECL_CUDA` defines `ggml_half` as
  `uint16_t`, which breaks `static_assert`s and half math; define it before
  include.
- `GGML_PAD` is used in `fattn-common.cuh` / extra-data code; define it even
  if not including real `ggml.h`.
- `amd_wmma_available` / `amd_mfma_available` are referenced by the TILE host
  dispatch; provide stubs.
- `GGML_UNUSED_VARS` is used in `fattn-vec.cuh`'s unused-variant early-return
  block; define it.
- `ggml_nbytes` for quantized tensors must match ggml's formula; otherwise
  `ggml_is_contiguously_allocated` returns false and `launch_fattn` takes the
  non-contiguous conversion path (which we stub out) and computes different
  F16 strides.
- `warp_reduce_all` calls `ggml_cuda_get_physical_warp_size()`, which must be
  a `constexpr __device__` function returning 32.
- Do not include `fattn.cu`; include `fattn-vec.cuh` and `fattn-tile.cuh`
  directly in one `.cu` translation unit (they have no conflicting static
  symbols when used this way) and instantiate only the needed kernels.

---

## 8. Validation performed (GTX 1060, sm_61)

Test harness: `/tmp/opencode/fa_shim_test/` (not part of the repo) with
copied real `fattn-vec.cuh`, `fattn-tile.cuh`, `fattn-common.cuh`,
`convert.cuh`, `ggml-common.h`, plus shim `common.cuh` and minimal
`vecdotq.cuh`. `run_test.cu` / `run_test_nq1.cu` compare kernel output
against a CPU reference implementation of Q4_0 dequant + attention.

Test setup: `D=128`, `H=16`, `HKV=4`, `GQA=4`, Q4_0 KV cache in slot-major
288 B/token layout, `n_kv=768` (multiple of 256), `n_q=8` (prefill) and
`n_q=1` (decode), query positions `700..707`, causal + SWA-512 mask.

Results:
- VEC Q4_0, `n_q=8`: `max_abs = 0.00001`, bad elements = 0.
- VEC Q4_0, `n_q=1`: `max_abs = 0.00001`, bad elements = 0.
- TILE F16, `n_q=8`: `max_abs = 0.00000`, bad elements = 0.
- TILE Q4_0→F16 (`need_f16_K/V=true`, extra F16 buffers, `n_q=8`):
  `max_abs = 0.00001`, bad elements = 0.
- Verified TILE Q4_0→F16 buffer layout: 128-byte-aligned buffers after
  `dst`; sequential Q4_0 dequantization produces token-major F16
  `[token][head][dim]`; strides as in §6.5:
  `nb11 = 1024`, `nb12 = 256`, `nb13 = 1024*n_kv` (and same for V:
  `nb21 = 1024`, `nb22 = 256`, `nb23 = 1024*n_kv`).
- Verified template arguments and launch geometry:
  - VEC: `flash_attn_ext_vec<128,1,Q4_0,Q4_0,false>` /
    `<128,2,Q4_0,Q4_0,false>`, `launch_fattn<128,1/2,1>`, nwarps=4,
    nbatch_fa=128.
  - TILE `n_q=8`: `flash_attn_tile<128,128,8,4,false>`,
    `launch_fattn<128,8,4>`, nwarps=8, nbatch_fa=64.
- Compiler: nvcc 12.9 with `-ccbin g++-14`, flags above.

---

## 9. Implementation checklist / pitfalls

- [ ] Parse GGUF with correct type ids (`TQ1_0=34`, `TQ2_0=35`, `Q4_K=12`,
      `F32=0`, `F16=1`); validate tensor table against §2.1 byte counts.
- [ ] Implement TQ1_0 dequant/GEMM with exact 48+4+2 layout and strided
      element mapping (§2.2); verify against `dequantize_row_tq1_0` on random
      blocks.
- [ ] Implement Q4_0 KV quantize/dequantize (18 B blocks, `(nibble-8)*d`,
      low nibble = j, high nibble = j+16) and slot-major 288 B token layout.
- [ ] Implement RMSNorm in fp32 with eps 1e-6; QK-norm per head width 128;
      partial NeoX RoPE 64 dims on SWA layers only; NoPE on global layers.
- [ ] Verify layer schedule `[T,T,T,F]×6` from GGUF pattern; assert.
- [ ] Router in fp32: softmax 256, top-8, renormalize with `+1e-20`; no
      expert bias; weights scale 1.0.
- [ ] Clamped SwiGLU: `silu(min(gate, 7.0)) * clamp(up, -7.0, 7.0)`;
      expert intermediate width 512; 256 experts; TQ1_0 layouts
      `gate/up [2048,512,256]`, `down [512,2048,256]`.
- [ ] Decide SWA boundary: 512 incl. current (llama.cpp/engine design) vs
      513 (HF `fa3.py`); document choice. If 513, use ring ≥ 2048 for
      prefill chunks of 512.
- [ ] KV cache: Q4_0 per layer, capacity multiple of 256; zero-initialize
      allocations; `n_kv_runtime` multiple of 256; masks F16 contiguous
      `[n_kv, n_q, 1, 1]`; `0` / `-65504` (or `-inf`) values; SWA ring 1024
      (`slot = pos & 1023`) with position-derived mask; full cache linear
      capacity 65536 (or configurable).
- [ ] FA Phase 1: VEC `ncols=1` (decode) / `ncols=2` (prefill), grid y=1,
      custom launcher, Q4_0 K/V direct, no F16 conversion, no split-K.
- [ ] FA Phase 2: TILE for `n_q >= 3` with exact config table, Q4_0→F16
      conversion kernel and token-major F16 strides `1024/256/1024*n_kv`;
      split-K + combine for VEC; optional KV_max and TILE stream-K.
- [ ] Never include `fattn.cu`; use real kernel headers + shim `common.cuh`
      + real `ggml-common.h` with `GGML_COMMON_DECL_CUDA`.
- [ ] Numerical validation: CPU reference vs GPU for each layer type
      (SWA with RoPE, full NoPE), both decode and prefill, positions below
      and above 512, and short/long KV; tolerance ~1e-3 on activations
      (kernel unit test tolerance was 1e-5).

Known risks / open questions:
- The 512 vs 513 SWA boundary (§3.6) is the only semantic difference from
  the HF reference; it will cause small divergence in SWA layers once
  `p >= 512`.
- TILE's FP32 path on sm_61 is slower than FP16 paths on newer archs;
  Phase 1 VEC-only may be competitive for small prefill chunks. Profile
  before investing in Phase 2 complexity.
- Split-K combine changes floating-point summation order relative to a
  single-block reduction; tolerance must allow for that (or keep grid y=1
  when strict determinism/parity matters).
- Q4_0 KV quantization itself is lossy relative to an F16 KV cache (both HF
  and llama.cpp use quantized KV in this deployment); this is a model-level
  precision choice, not a kernel discrepancy. Ensure the reference
  comparison uses the same Q4_0 KV values (dequantized) to isolate kernel
  correctness.

---

## Appendix A: Quick constants

| Name | Value |
|---|---|
| hidden | 2048 |
| layers | 24 (18 SWA, 6 full) |
| heads / KV heads / head_dim | 16 / 4 / 128 |
| Q dim / KV dim | 2048 / 512 |
| GQA ratio | 4 |
| RMSNorm eps | 1e-6 |
| RoPE theta / rotated dims | 10000 / 64 (partial 0.5, NeoX) |
| SWA window | 512 (llama.cpp: 512 incl. current; HF fa3: 513 incl. current) |
| experts / top-k / expert FF | 256 / 8 / 512 |
| SwiGLU clamp | 7.0 (gate upper only; up both sides) |
| router | fp32, softmax, top-8, renormalize (+1e-20), scale 1.0 |
| vocab | 151936 |
| `QK_K` / `QK4_0` / `K_SCALE_SIZE` | 256 / 32 / 12 |
| `block_tq1_0` / `block_tq2_0` | 54 B / 66 B |
| `block_q4_0` / `block_q4_K` | 18 B / 144 B |
| Q4_0 KV per token (K or V) | 288 B (4 heads × 72 B) |
| Q4_0 KV per token (K+V, one layer) | 576 B |
| `FATTN_KQ_STRIDE` | 256 |
| VEC threads / ncols | 128 / 1 (n_q=1) or 2 (n_q>1) |
| TILE D=128 sm_61 configs | ncols 2/4/8/16/32 → nthreads 128/128/128/128/256, nbatch_fa 64/32/64/32/64 |
| TILE F16 strides from Q4_0 | token 1024 B, head 256 B, stream 1024*n_kv B |

## Appendix B: Key source locations

- Model config / metadata: `docs/ref/config.json`,
  `third_party/llama.cpp/src/models/maple.cpp`.
- HF forward math: `docs/ref/modeling_maple.py` (`MapleRMSNorm` ~line 115,
  `MapleMLP` ~line 95, `MapleGate` ~line 148, `MapleAttention` ~line 275,
  `MapleDecoderLayer` ~line 341, `MapleRotaryEmbedding` ~line 41,
  `apply_rotary_pos_emb` ~line 80).
- HF attention wrapper: `docs/ref/fa3.py` (`_flash_attention_forward`
  window_size logic ~line 128, `flash_attention_forward` ~line 216).
- ggml blocks: `third_party/llama.cpp/ggml/src/ggml-common.h`
  (`block_q4_0` ~line 193, `block_tq1_0` ~line 273, `block_tq2_0` ~line 284,
  `block_q4_K` ~line 325).
- Dequant: `third_party/llama.cpp/ggml/src/ggml-quants.c`
  (`dequantize_row_q4_0` ~459, `get_scale_min_k4` ~880,
  `dequantize_row_q4_K` ~1529, `quantize_row_tq1_0_ref` ~2316,
  `dequantize_row_tq1_0` ~2428, `dequantize_row_tq2_0` ~2467).
- llama.cpp graph/math: `src/llama-graph.cpp` (`build_norm` ~1555,
  `build_qkv` ~1591, `build_moe_ffn` ~1870, clamped SwiGLU ~2100+),
  `src/llama-kv-cache.cpp` (mask fill ~1540-1700),
  `src/llama-kv-cache-iswa.cpp` (SWA sizing ~40-110),
  `src/llama-hparams.h` (`is_masked_swa` ~381).
- FA kernels: `ggml/src/ggml-cuda/fattn.cu` (selection ~570, alloc size
  ~536), `fattn-vec.cuh` (kernel ~19, host cases ~534),
  `fattn-tile.cuh` (config ~21, kernel ~813, host dispatch ~1241),
  `fattn-common.cuh` (extra data ~47, `launch_fattn` ~990+),
  `convert.cuh`, `common.cuh`.
- Engine design alignment: `docs/ENGINE_DESIGN.md` (§4 hybrid KV/ring/masks).
- Shim validation artifact: `/tmp/opencode/fa_shim_test/`.
