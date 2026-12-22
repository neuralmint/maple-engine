# Head QAT + Vocab Pruning Toolkit (`tools/head_qat/`)

Pure-Python toolkit for shrinking Maple-Preview's vocabulary (English + Code +
Japanese/CJK), optionally fine-tuning a ternary `TQ1_0` LM head on an H200, and
rewriting the GGUF without touching any other engine source.

| File | Purpose |
|---|---|
| `prune_vocab.py` | Prune Qwen2 byte-level BPE tokenizer, enforce merge closure, remap specials, align to 256, verify round-trip, write `keep_ids.json` |
| `train_head_tq1.py` | H200 single-GPU head-only TQ1_0 QAT (BF16 frozen body, FP32 master head, exact STE + KL loss); includes CPU `--self-test` |
| `patch_gguf.py` | Streaming GGUF v3 rewriter: slice `token_embd.weight`/`output.weight` + tokenizer metadata; instant `--keep-q4k` or `--tq1-head` |
| `README.md` | This guide |

## Pipeline

```text
models/tokenizer.json
        │  prune_vocab.py
        ▼
tools/head_qat/keep_ids.json ──────────────┐
        │                                   │
        │  train_head_tq1.py (H200, 45 min) │  patch_gguf.py --keep-q4k (instant CPU)
        ▼                                   ▼
lm_head_tq1.bin + lm_head_meta.json    pruned-q4k.gguf
        │
        │  patch_gguf.py --tq1-head
        ▼
pruned-tq1.gguf
```

All paths below are relative to the repository root (`./`).

---

## 1. Prune the vocabulary

Dry-run (no files written; verifies BPE closure and UTF-8 round-trips):

```bash
python3 tools/head_qat/prune_vocab.py --dry-run
```

Write `tools/head_qat/keep_ids.json`:

```bash
python3 tools/head_qat/prune_vocab.py --output tools/head_qat/keep_ids.json
```

What is kept:

* All **256** GPT-2 byte-level base tokens → arbitrary UTF-8 still round-trips
  via byte fallback with zero `<unk>`.
* All **26** added/special tokens (`<|endoftext|>`, `<|im_start|>`,
  `<|im_end|>`, `<think>`, `</think>`, tool-call, FIM, vision, ...).
* All **27,658** Japanese/CJK tokens: Hiragana `U+3040–309F`, Katakana
  `U+30A0–30FF` (+ phonetic ext), CJK punctuation `U+3000–303F`, fullwidth/
  halfwidth `U+FF00–FFEF`, CJK Ext-A `U+3400–4DBF`, Unified Ideographs
  `U+4E00–9FFF`, compatibility ideographs `U+F900–FAFF`.
* English / Latin / code / whitespace / digits / punctuation tokens prioritised
  by BPE merge order (lower id = earlier/more frequent merge) up to
  `--max-vocab` (default **96,000**), then padded to a multiple of 256.
* BPE merge closure: every surviving merged token has both parent tokens and
  its producing merge kept. Byte-fragment ancestors required by CJK tokens are
  retained automatically (571 tokens at the default budget).

Pruned: Cyrillic, Arabic, Hebrew, Thai, Devanagari, Hangul, emoji, etc.
Default result: **96,000** tokens (63.3% of the 151,669 real tokens, 36.7%
pruned), **95,718** merges. Pass `--max-vocab 0` to keep every allowed token
(129,792 after alignment/padding).

Remapped special IDs at the default 96,000 budget:

| Token | Old ID | New ID |
|---|---:|---:|
| `<\|endoftext\|>` / bos / padding | 151643 | **95974** |
| `<\|im_start\|>` | 151644 | **95975** |
| `<\|im_end\|>` / eos | 151645 | **95976** |
| `<think>` | 151667 | **95998** |
| `</think>` | 151668 | **95999** |

Dry-run round-trip samples verified: English, Python, C++, HTML, Japanese
(`こんにちは世界。...`), Chinese (`你好世界，...`), arbitrary UTF-8 fallback
(Cyrillic/Arabic/Hebrew/Thai/Hangul/emoji), and chat/`<think>`/`<tool_call>`
special tokens.

`keep_ids.json` fields:

* `keep_ids` — kept old ids in new-id order (`keep_ids[new_id] = old_id`)
* `old_to_new` — map `"old_id" -> new_id`
* `specials` — remapped `bos_token_id`, `eos_token_id`, `padding_token_id`,
  `endoftext_token_id`, `im_start_token_id`, `im_end_token_id`,
  `think_token_id`, `think_end_token_id`, `unk_token_id`
* `special_tokens` — every added token content → `{old_id, new_id}`
* `keep_merge_indices` / `kept_merges` — merge closure for `patch_gguf.py`
* `stats` — exact counts and composition

---

## 2. Instant CPU Q4_K pruning (no retraining)

Slices the existing Q4_K `output.weight` rows and F16 `token_embd.weight` rows,
and rewrites tokenizer arrays + special IDs. Streaming 64 MiB chunks, 32-byte
alignment, validated before atomic rename.

```bash
python3 tools/head_qat/patch_gguf.py --keep-q4k \
    --input  models/maple-preview-TQ1_0-head-Q4_K.gguf \
    --output models/maple-preview-TQ1_0-head-Q4_K.pruned-q4k.gguf \
    --keep-ids tools/head_qat/keep_ids.json
```

On the 4,984,016,416-byte input this produces ~4,688,148,288 bytes
(−295.9 MB, −5.94%) in ~85 s on CPU, with `output.weight` still `Q4_K`
(`[2048, 96000]`, 166.92 → 105.47 MiB) and `token_embd.weight` F16
(`[2048, 96000]`, 593.50 → 375.00 MiB). Tokenizer metadata, merges, and
`maple.vocab_size` are updated; `tokenizer.chat_template` and all other tensors
are preserved byte-for-byte.

---

## 3. H200 TQ1_0 head QAT (~45 min)

### Self-test (CPU only, no GPU / network / model download)

```bash
python3 tools/head_qat/train_head_tq1.py --self-test
```

Verifies on 9 tensors / 56 blocks (random scales, zeros, constants, ±0.5·amax
threshold edges, ternary+noise) that:

* `pack_tq1_0()` bytes match the scalar C transliteration of
  `quantize_row_tq1_0_ref` **bit-for-bit** (also verified against the actual C
  functions in `third_party/llama.cpp/ggml/src/ggml-quants.c`: 94 blocks, 0
  differing bytes);
* `dequantize_tq1_0_blocks()` matches `dequantize_row_tq1_0` bit-for-bit;
* `tq1_0_ste_quantize()` forward equals packed dequantization bit-for-bit and
  backward is identity (STE);
* atomic checkpoint save/load round-trip restores master weights, optimizer
  state and scheduler state exactly.

### Training

```bash
python3 tools/head_qat/train_head_tq1.py \
    --model deepgrove/maple-preview \
    --keep-ids tools/head_qat/keep_ids.json \
    --output lm_head_tq1.bin \
    --meta lm_head_meta.json
```

Key behavior:

* Loads `deepgrove/maple-preview` (`trust_remote_code=True`) in BF16, freezes
  and evals the body; keeps **FP32 master weights for `lm_head` only**
  (sliced to `keep_ids` if `--keep-ids` is given).
* Exact 256-block `block_tq1_0` STE: `d = fp16(amax)`,
  `trits = round_half_away(clamp(w / amax, -1, 1))`, `q = trits * d`.
* Streaming dataset mix: **40% code** (`OpenCoder-LLM/opc-sft-stage2` with
  `bigcode/starcoderdata` fallback), **35% `<think>` reasoning/math**
  (`open-thoughts/OpenThoughts-114k`), **15% English/chat**
  (`HuggingFaceFW/fineweb-edu` `sample-10BT`), **10% Japanese/CJK**
  (`wikimedia/wikipedia` `20231101.ja` + `20231101.zh`) + synthetic
  `<tool_call>` JSON samples.
* Loss: `F.kl_div(log_softmax(student), softmax(teacher), reduction='batchmean')`
  at `T=1.0` over the surviving vocabulary (teacher logits restricted to the
  same kept rows).
* AdamW `lr=1e-4` cosine to `1e-5` (50-step warmup), default
  `--max-steps 2000`, `--max-minutes 45`, `--seq-len 512`, `--batch-size 1`,
  `--grad-accum 4`.
* Eval every `--eval-every 100` steps logs KL loss, top-1 greedy agreement and
  top-5 agreement against the frozen BF16 teacher.
* Saves `lm_head_tq1.bin` (raw packed `block_tq1_0` bytes `[V_keep, 2048]`:
  432 bytes/row = 8 blocks × 54 B; **41,472,000 bytes** at 96,000 vocab) and
  `lm_head_meta.json` every `--save-every 500` steps and at the end. Optional
  `--save-master master.pt` also saves FP32 master weights.
* Interruptible checkpointing: writes `ckpt_latest.pt` atomically (tmp +
  `fsync` + `os.replace`) every `--ckpt-every 100` steps or
  `--ckpt-seconds 120`, whichever comes first, into `--ckpt-dir` (default:
  the `--output` directory). Checkpoints contain the FP32 master head,
  optimizer, scheduler, `step`, `tokens_seen`, `best_kl`, `stream_samples_seen`
  and eval history. On restart, `--resume auto` (default) restores
  `ckpt_latest.pt` when present (use `--resume off` to disable or pass a
  specific path).
* `SIGTERM`/`SIGINT` set a stop flag; the script finishes the current step,
  writes an atomic checkpoint, exports `lm_head_tq1.bin` + meta, and exits 0.
  Eval logs include `best_kl` and a `plateau=k/patience` counter;
  `--early-stop-kl-delta D --patience N` stops early when eval KL fails to
  improve by at least `D` for `N` consecutive evals.

Useful flags: `--device cuda`, `--max-steps`, `--max-minutes`, `--lr`,
`--min-lr`, `--warmup-steps`, `--eval-every`, `--save-every`, `--seed`,
`--grad-clip`, `--weight-decay`, `--ckpt-dir`, `--ckpt-every`,
`--ckpt-seconds`, `--resume`, `--early-stop-kl-delta`, `--patience`.

---

## 4. Patch the GGUF with the TQ1_0 head

```bash
python3 tools/head_qat/patch_gguf.py --tq1-head lm_head_tq1.bin \
    --input  models/maple-preview-TQ1_0-head-Q4_K.gguf \
    --output models/maple-preview-TQ1_0-head-Q4_K.pruned-tq1.gguf \
    --keep-ids tools/head_qat/keep_ids.json
```

* Replaces `output.weight` with `GGML_TYPE_TQ1_0 = 34`, dims `[2048, 96000]`,
  bytes copied from `lm_head_tq1.bin` (size checked exactly:
  `V_keep × 432`).
* Slices `token_embd.weight` F16 rows to `keep_ids` (`[2048, 96000]`).
* Rewrites `maple.vocab_size`, `tokenizer.ggml.tokens`,
  `tokenizer.ggml.token_type`, `tokenizer.ggml.merges`, and remaps
  `tokenizer.ggml.{bos,eos,padding}_token_id`; preserves all other metadata
  (including `tokenizer.chat_template`) and all other tensors byte-for-byte.
* Streams in 64 MiB chunks (`--chunk-mib`), aligns every tensor to 32 bytes,
  validates header/offsets/sizes/metadata/sampled rows before atomic rename.
  Expected output size ~4,619,028,288 bytes (−365 MB, −7.32%).

### GGUF type note

In this repository's `third_party/llama.cpp/ggml/include/ggml.h`,
`GGML_TYPE_TQ1_0 = 34` with `sizeof(block_tq1_0) = 54` bytes per 256 elements
(`qs[48]`, `qh[4]`, fp16 `d` little-endian; 1.6875 bpw). The older
`scripts/inspect_gguf.py` type table is stale (`34` is listed as MXFP4);
`patch_gguf.py` uses the current ggml layout and validates all tensor sizes
against it.

---

## Verification

```bash
# Syntax
python3 -m py_compile tools/head_qat/prune_vocab.py \
    tools/head_qat/train_head_tq1.py tools/head_qat/patch_gguf.py

# Vocab pruning (expect 96,000 surviving tokens, 95,718 merges, all round-trips True)
python3 tools/head_qat/prune_vocab.py --dry-run

# TQ1_0 packing / dequant bit-exact self-test (CPU only)
python3 tools/head_qat/train_head_tq1.py --self-test
```

## Engine compatibility

The engine now reads `maple.vocab_size` dynamically (any positive multiple of
256, e.g. 96,000) and accepts either `GGML_TYPE_Q4_K` (12) or
`GGML_TYPE_TQ1_0` (34) for `output.weight`:

* `src/config.cpp` validates `n_vocab > 0 && n_vocab % 256 == 0`;
* `src/weights.{h,cpp}` detect the output type, size the LM-head arena per
  quantization (1,152 B/row Q4_K, 432 B/row TQ1_0) and expose
  `ModelWeights::output_is_tq1`;
* `src/model.cpp` dispatches `launch_lm_head_gemv_tq1` for TQ1_0 heads and
  `launch_lm_head_gemv_q4k` for Q4_K heads, both with the dynamic `n_vocab`;
* `src/workspace.cpp` sizes logits by `cfg.n_vocab`.

The `--keep-q4k` output keeps the Q4_K head layout and works without a TQ1_0
head; the `--tq1-head` output uses the new native TQ1_0 LM-head kernel.
