---
license: mit
base_model: deepgrove/maple-preview
base_model_relation: quantized
tags:
  - gguf
  - ternary
  - tq1_0
  - pruned-vocab
  - qat
  - moe
  - reasoning
language:
  - en
  - ja
  - zh
---

# Maple-Preview 20B-A1B — Pruned Vocab & Head-QAT GGUF

Vocabulary-pruned (English + Code + Japanese/CJK) and head-distilled GGUF variants of
[`deepgrove/maple-preview`](https://huggingface.co/deepgrove/maple-preview)

## Why?

For more speed, mostly. Sure, you lose out on some languages, but not all. I kept the ones I consider
the most important. If your language is not included, it will still encode, it will simply not provide
any benefit either.

The untied Qwen2 LM head in `Q4_K` is **175.0 MB** — **43–46% of total short-context decode traffic** by itself.
With the reduction? (plus a quick re-train for TQ1_0) **41.5 MB**. That is **4.2× less** bytes per token (head's part, at least).

Keeping only EN, JP and CJK languages alongside coding while retaining
**all 256 raw byte-level BPE base tokens** (so any UTF-8 text still round-trips via byte
fallback with zero `<unk>`) cuts the vocabulary from 151,936 to **96,000 tokens** (36.7% pruned). Distilling the
surviving head rows to native `TQ1_0` via head-only KL-divergence QAT (frozen transformer body)
drops the head from **175.0 MB → 41.5 MB**.

## Contents

| file | vocab | head quant | head size | total size | notes |
|---|---:|---|---:|---:|---|
| `maple-preview-pruned-Q4_K.gguf` | `96,000` | `Q4_K` | `110.6 MB` | `4.37 GiB` | zero-retraining slice; bit-exact on surviving tokens |
| `maple-preview-pruned-TQ1_0.gguf` | `96,000` | `TQ1_0` | `41.5 MB` | `4.30 GiB` | head-only KL-distilled STE `TQ1_0` (256-block) |
| `keep_ids.json` | — | — | — | — | exact old→new token ID map & remapped specials |

## Quality & verification

Evaluated on a corpus disjoint from the distillation stream (English, Japanese, CJK, and code):

| variant | head quant | KL vs FP16 head | Top-1 agreement | PPL (disjoint) | decode @ short (GTX 1060 6G) |
|---|---|---:|---:|---:|---:|
| upstream `TQ1_0-head-Q4_K` (152k) | `Q4_K` | reference | 100.0% | `[TBD]` | 222 tok/s |
| `pruned-Q4_K` | `Q4_K` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `pruned-TQ1_0` | `TQ1_0` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

> Rows are only meaningful relative to the upstream reference measured on the same corpus, context
> length, and engine settings. Numbers marked `[TBD]` will be filled in once the H200 head-QAT run
> and disjoint PPL evaluation complete.

## How did you make them?

Here's my recipe, fully reproducible using the scripts in [`maple-engine/tools/head_qat/`](https://github.com/neuralmint/maple-engine):

1. **Vocab pruning (`prune_vocab.py`):**
   - Source: `deepgrove/maple-preview` `tokenizer.json` (151,936 Qwen2 BPE tokens).
   - Kept: all 256 byte-level base tokens, all special/control tokens (`<|im_start|>`, `<|im_end|>`,
     `<think>`, `</think>`, etc.), ASCII/Latin/English/Code/whitespace/punctuation, Japanese
     (Hiragana, Katakana, fullwidth/punctuation), and CJK Unified Ideographs.
   - Enforced strict BPE merge closure and padded vocab size to a multiple of 256.
2. **Head-only `TQ1_0` QAT (`train_head_tq1.py`):**
   - **Frozen body:** all 24 layers of `deepgrove/maple-preview` frozen in BF16.
   - **Trainable:** only the sliced `lm_head` (`[V_keep, 2048]`) in FP32 master weights with
     exact 256-block `TQ1_0` STE (`d = fp16(amax)`, `trit = round(clamp(w/d, -1, 1))`).
   - **Objective:** pure KL-divergence `KL(softmax(h @ W_fp16^T) || softmax(h @ W_qat^T))` at `T = 1.0`
     over the surviving vocabulary.
   - **Hardware:** 1× H200 NVL (interruptible, atomic checkpoints every ~2–3 min).
   - **Distillation mix (~250M tokens, entirely public):**

     | slice | share | source |
     |---|---:|---|
     | Code | 40% | `OpenCoder-LLM/opc-sft-stage2`, `bigcode/starcoderdata` |
     | Reasoning / `<think>` | 35% | `open-thoughts/OpenThoughts-114k` (Maple ChatML format) |
     | General English / Chat | 15% | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) |
     | Japanese / CJK & JSON | 10% | `wikimedia/wikipedia` (`20231101.ja`, `20231101.zh`) + tool calls |

3. **GGUF patching (`patch_gguf.py`):**
   - Rewrites `maple-preview-TQ1_0-head-Q4_K.gguf` in streaming 64 MiB chunks: slices
     `token_embd.weight` (`F16`), replaces `output.weight` (`Q4_K` or packed `TQ1_0` type 34),
     and updates `maple.vocab_size` and tokenizer metadata/special IDs.

## Running

Runs natively in [`maple-engine`](https://github.com/neuralmint/maple-engine) (custom CUDA `sm_61`
engine with OpenAI HTTP/SSE server, TUI, and 64k Q4_0 hybrid KV cache):

```bash
maple-engine --model maple-preview-pruned-TQ1_0.gguf --router-f16 --serve --port 8080
```

## Caveats

- **Non-EN/non-JP/non-CJK languages** (Cyrillic, Arabic, Korean, Thai, Indic, etc.) still encode
  and decode via byte-level fallback, but at lower token efficiency and degraded quality compared
  to upstream.
- Upstream Maple-Preview is a reasoning-focused preview release with minimal agentic/tool-use
  post-training; pruning and head QAT preserve upstream capability and do not add new agentic
  training.
- `maple-preview-pruned-TQ1_0.gguf` uses `GGML_TYPE_TQ1_0` (type 34) on `output.weight`, which
  requires an engine that supports ternary LM-head GEMV (`maple-engine` or a compatible
  `llama.cpp` fork).

## License

MIT — same as [`deepgrove/maple-preview`](https://huggingface.co/deepgrove/maple-preview).
