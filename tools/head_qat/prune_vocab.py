#!/usr/bin/env python3
"""Prune the Qwen2 GPT-2 byte-level BPE tokenizer for head-only QAT.

Keeps:
  * all 256 byte-level base tokens (lossless UTF-8 byte fallback, zero <unk>),
  * all added / special tokens (chat, thinking, tool-call, FIM, ...),
  * all Japanese (Hiragana / Katakana / CJK punctuation / fullwidth) and
    CJK Unified Ideograph (incl. Extension A) tokens,
  * English / Latin / code / whitespace / digits / punctuation tokens,
    prioritised by BPE merge order (lower id = earlier / more frequent merge)
    up to --max-vocab (default 96000), then padded to a multiple of 256.

Prunes Cyrillic, Arabic, Hebrew, Thai, Devanagari, Hangul, emoji, etc.
The pruned vocabulary is BPE-merge-closed: every surviving merged token has
both parent tokens and its producing merge kept.

Writes ``keep_ids.json`` (kept old ids in new-id order, old->new map,
remapped specials, kept merge indices/strings and stats).

Usage:
  python3 tools/head_qat/prune_vocab.py --dry-run
  python3 tools/head_qat/prune_vocab.py --output tools/head_qat/keep_ids.json
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Script / character classification
# ---------------------------------------------------------------------------

# Tokens whose decoded UTF-8 text consists exclusively of these code points
# are "allowed" (subject to the vocab budget).
ALLOWED_RANGES: List[Tuple[int, int]] = [
    (0x0000, 0x007F),  # ASCII: English, code, whitespace, digits, punctuation
    (0x00A0, 0x024F),  # Latin-1 Supplement, Latin Extended-A/B
    (0x1E00, 0x1EFF),  # Latin Extended Additional
    (0x2000, 0x206F),  # General Punctuation (smart quotes, dashes, ellipsis)
    (0x2070, 0x209F),  # Superscripts / subscripts
    (0x20A0, 0x20CF),  # Currency symbols
    (0x2100, 0x214F),  # Letterlike symbols
    (0x2190, 0x22FF),  # Arrows + Mathematical Operators
    (0x2300, 0x23FF),  # Miscellaneous Technical
    (0x2460, 0x24FF),  # Enclosed Alphanumerics
    (0x2500, 0x257F),  # Box Drawing
    (0x2580, 0x259F),  # Block Elements
    (0x25A0, 0x25FF),  # Geometric Shapes
    (0x3000, 0x303F),  # CJK Symbols and Punctuation
    (0x3040, 0x309F),  # Hiragana
    (0x30A0, 0x30FF),  # Katakana
    (0x31F0, 0x31FF),  # Katakana Phonetic Extensions
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0xFE10, 0xFE1F),  # Vertical Forms
    (0xFE30, 0xFE4F),  # CJK Compatibility Forms
    (0xFF00, 0xFFEF),  # Halfwidth and Fullwidth Forms
]

# Tokens containing any of these code points are kept unconditionally
# (never dropped by the English/code budget).
JP_CJK_RANGES: List[Tuple[int, int]] = [
    (0x3000, 0x303F),
    (0x3040, 0x309F),
    (0x30A0, 0x30FF),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFE10, 0xFE1F),
    (0xFE30, 0xFE4F),
    (0xFF00, 0xFFEF),
]

BASE_BYTE_TOKENS = 256
VOCAB_ALIGNMENT = 256

# Special token ids in the original Qwen2 / Maple tokenizer.json.
ORIG_SPECIAL_IDS = {
    "endoftext": 151643,
    "im_start": 151644,
    "im_end": 151645,
    "think": 151667,
    "think_end": 151668,
}


def in_ranges(cp: int, ranges: Sequence[Tuple[int, int]]) -> bool:
    for lo, hi in ranges:
        if lo <= cp <= hi:
            return True
    return False


def is_allowed_cp(cp: int) -> bool:
    return in_ranges(cp, ALLOWED_RANGES)


def is_jp_cjk_cp(cp: int) -> bool:
    return in_ranges(cp, JP_CJK_RANGES)


# ---------------------------------------------------------------------------
# GPT-2 byte-level encoding helpers
# ---------------------------------------------------------------------------

def bytes_to_unicode() -> Dict[int, str]:
    """GPT-2 byte -> printable unicode char mapping (matches tokenizer.cpp)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_char_to_byte() -> Dict[str, int]:
    return {ch: b for b, ch in bytes_to_unicode().items()}


def decode_gpt2_token(token: str, char_to_byte: Dict[str, int]) -> bytes:
    """Decode a GPT-2 byte-level token string back to its raw byte sequence."""
    out = bytearray()
    for ch in token:
        b = char_to_byte.get(ch)
        if b is not None:
            out.append(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def decode_token_text(token: str, char_to_byte: Dict[str, int]) -> Tuple[str, bool]:
    """Return (text, valid_utf8). Invalid UTF-8 fragments use U+FFFD."""
    raw = decode_gpt2_token(token, char_to_byte)
    try:
        return raw.decode("utf-8"), True
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), False


# ---------------------------------------------------------------------------
# Prune plan construction
# ---------------------------------------------------------------------------

def parse_merges(raw_merges: Sequence) -> List[str]:
    merges: List[str] = []
    for m in raw_merges:
        if isinstance(m, str):
            merges.append(m)
        else:
            merges.append(" ".join(str(x) for x in m))
    return merges


def build_plan(
    tok_json: dict,
    max_vocab: int = 96000,
) -> dict:
    """Compute the kept token set, remapping and merge closure."""
    model = tok_json["model"]
    vocab: Dict[str, int] = model["vocab"]
    id_to_token: Dict[int, str] = {int(v): k for k, v in vocab.items()}
    if len(id_to_token) != len(vocab):
        raise ValueError("tokenizer.json model.vocab contains duplicate ids")
    n_model_vocab = len(id_to_token)
    if min(id_to_token) != 0 or max(id_to_token) != n_model_vocab - 1:
        raise ValueError("model.vocab ids are not contiguous 0..N-1")

    merges = parse_merges(model.get("merges", []))
    added = sorted(tok_json.get("added_tokens", []), key=lambda t: int(t["id"]))
    added_ids = {int(t["id"]) for t in added}
    added_by_content = {t["content"]: int(t["id"]) for t in added}
    if added_ids & set(id_to_token):
        raise ValueError("added_tokens overlap model.vocab ids")

    char_to_byte = build_char_to_byte()

    # --- decode and classify all base vocab tokens -------------------------
    token_text: Dict[int, str] = {}
    token_valid: Dict[int, bool] = {}
    allowed: Dict[int, bool] = {}
    jpcjk: Dict[int, bool] = {}
    for tid in range(n_model_vocab):
        tok = id_to_token[tid]
        text, valid = decode_token_text(tok, char_to_byte)
        token_text[tid] = text
        token_valid[tid] = valid
        ok = valid and len(text) > 0 and all(is_allowed_cp(ord(c)) for c in text)
        allowed[tid] = ok
        jpcjk[tid] = ok and any(is_jp_cjk_cp(ord(c)) for c in text)

    # --- merge -> parent / child mapping -----------------------------------
    parents: Dict[int, Tuple[int, int]] = {}
    merge_child: List[Optional[int]] = []
    for m in merges:
        parts = m.split(" ")
        if len(parts) != 2:
            raise ValueError(f"unexpected merge format: {m!r}")
        a_tok, b_tok = parts
        child_tok = a_tok + b_tok
        a_id = vocab.get(a_tok)
        b_id = vocab.get(b_tok)
        c_id = vocab.get(child_tok)
        if a_id is None or b_id is None or c_id is None:
            raise ValueError(f"merge {m!r} references tokens missing from vocab")
        if c_id < BASE_BYTE_TOKENS:
            raise ValueError(f"merge {m!r} maps to base token {c_id}")
        parents[c_id] = (a_id, b_id)
        merge_child.append(c_id)

    missing_parents = [tid for tid in range(BASE_BYTE_TOKENS, n_model_vocab) if tid not in parents]
    if missing_parents:
        raise ValueError(
            f"{len(missing_parents)} merged tokens have no producing merge "
            f"(first: {missing_parents[:5]})"
        )

    def add_with_ancestors(target: set, tid: int, bucket: Optional[set] = None) -> int:
        """Add tid and all missing ancestors; return number of newly added ids."""
        stack = [tid]
        added_count = 0
        while stack:
            cur = stack.pop()
            if cur in target:
                continue
            target.add(cur)
            added_count += 1
            if bucket is not None:
                bucket.add(cur)
            par = parents.get(cur)
            if par is not None:
                a, b = par
                if a not in target:
                    stack.append(a)
                if b not in target:
                    stack.append(b)
        return added_count

    # --- core set: base bytes + added/special + all JP/CJK tokens ----------
    core: set = set(range(BASE_BYTE_TOKENS)) | set(added_ids)
    for tid in range(BASE_BYTE_TOKENS, n_model_vocab):
        if jpcjk[tid]:
            core.add(tid)
    closure_fragment_ids: set = set()
    for tid in sorted(core):
        par = parents.get(tid)
        if par is not None:
            for p in par:
                if p not in core:
                    add_with_ancestors(core, p, closure_fragment_ids)

    # --- budget / target size ----------------------------------------------
    core_size = len(core)
    if max_vocab and max_vocab > 0:
        target = (int(max_vocab) // VOCAB_ALIGNMENT) * VOCAB_ALIGNMENT
        if target < core_size:
            target = ((core_size + VOCAB_ALIGNMENT - 1) // VOCAB_ALIGNMENT) * VOCAB_ALIGNMENT
    else:
        # No cap: keep every allowed token, then pad to multiple of 256.
        all_allowed = set(core)
        for tid in range(BASE_BYTE_TOKENS, n_model_vocab):
            if allowed[tid]:
                add_with_ancestors(all_allowed, tid, closure_fragment_ids)
        target = ((len(all_allowed) + VOCAB_ALIGNMENT - 1) // VOCAB_ALIGNMENT) * VOCAB_ALIGNMENT
        core = all_allowed

    keep: set = set(core)
    # Pad additions are tracked separately from closure fragments.
    padding_ids: set = set()

    def try_add(tid: int) -> int:
        """Cost (new ids) to add tid + missing ancestors, without mutating."""
        seen = set()
        stack = [tid]
        cost = 0
        while stack:
            cur = stack.pop()
            if cur in keep or cur in seen:
                continue
            seen.add(cur)
            cost += 1
            par = parents.get(cur)
            if par is not None:
                for p in par:
                    if p not in keep and p not in seen:
                        stack.append(p)
        return cost

    def commit_add(tid: int) -> int:
        seen = set()
        stack = [tid]
        n_added = 0
        while stack:
            cur = stack.pop()
            if cur in keep:
                continue
            keep.add(cur)
            padding_ids.add(cur)
            n_added += 1
            par = parents.get(cur)
            if par is not None:
                for p in par:
                    if p not in keep:
                        stack.append(p)
        return n_added

    # Priority order for English/Latin/code tokens: ascending old id
    # (BPE merge order, roughly frequency-ordered).
    remaining_allowed = [
        tid for tid in range(BASE_BYTE_TOKENS, n_model_vocab)
        if allowed[tid] and tid not in keep
    ]
    remaining_allowed.sort()

    for tid in remaining_allowed:
        if len(keep) >= target:
            break
        cost = try_add(tid)
        if len(keep) + cost <= target:
            commit_add(tid)

    # Fallback: if greedy could not exactly fill target, scan remaining tokens
    # (including pruned-script tokens, lossless via byte fallback) for cheap
    # single-token fills. Usually never needed.
    if len(keep) < target:
        remaining_any = [
            tid for tid in range(BASE_BYTE_TOKENS, n_model_vocab)
            if tid not in keep
        ]
        progress = True
        while len(keep) < target and progress:
            progress = False
            for tid in remaining_any:
                if tid in keep:
                    continue
                gap = target - len(keep)
                if gap <= 0:
                    break
                cost = try_add(tid)
                if cost <= gap:
                    commit_add(tid)
                    progress = True
                    if len(keep) == target:
                        break
        if len(keep) < target:
            # Should be unreachable for realistic tokenizers.
            raise RuntimeError(
                f"could not fill vocab to target {target}: reached {len(keep)}"
            )

    if len(keep) % VOCAB_ALIGNMENT != 0:
        raise RuntimeError(
            f"internal error: kept vocab size {len(keep)} is not a multiple of {VOCAB_ALIGNMENT}"
        )

    # --- verify BPE merge closure ------------------------------------------
    for tid in sorted(keep):
        par = parents.get(tid)
        if par is not None:
            a, b = par
            if a not in keep or b not in keep:
                raise RuntimeError(
                    f"BPE closure violated for token {tid} ({id_to_token.get(tid)!r}): "
                    f"parents {a},{b} not both kept"
                )

    keep_ids = sorted(keep)
    old_to_new = {old: new for new, old in enumerate(keep_ids)}
    keep_set = set(keep_ids)

    # --- filter merges ------------------------------------------------------
    keep_merge_indices: List[int] = []
    kept_merges: List[str] = []
    for i, m in enumerate(merges):
        child = merge_child[i]
        a_tok, b_tok = m.split(" ")
        a_id = vocab[a_tok]
        b_id = vocab[b_tok]
        if child in keep_set and a_id in keep_set and b_id in keep_set:
            keep_merge_indices.append(i)
            kept_merges.append(m)

    kept_merged_tokens = sum(
        1 for tid in keep_ids if tid >= BASE_BYTE_TOKENS and tid < n_model_vocab
    )
    if len(keep_merge_indices) != kept_merged_tokens:
        raise RuntimeError(
            f"merge closure mismatch: {len(keep_merge_indices)} merges kept "
            f"but {kept_merged_tokens} merged tokens kept"
        )

    # --- special tokens remap ----------------------------------------------
    def remap(old_id: Optional[int]) -> Optional[int]:
        if old_id is None:
            return None
        if old_id not in old_to_new:
            raise RuntimeError(f"special token id {old_id} was pruned")
        return old_to_new[old_id]

    def find_added(content: str, fallback_old: int) -> int:
        return added_by_content.get(content, fallback_old)

    special_ids = {
        "bos_token_id": remap(find_added("<|endoftext|>", ORIG_SPECIAL_IDS["endoftext"])),
        "eos_token_id": remap(find_added("<|im_end|>", ORIG_SPECIAL_IDS["im_end"])),
        "padding_token_id": remap(find_added("<|endoftext|>", ORIG_SPECIAL_IDS["endoftext"])),
        "unk_token_id": None,
        "endoftext_token_id": remap(find_added("<|endoftext|>", ORIG_SPECIAL_IDS["endoftext"])),
        "im_start_token_id": remap(find_added("<|im_start|>", ORIG_SPECIAL_IDS["im_start"])),
        "im_end_token_id": remap(find_added("<|im_end|>", ORIG_SPECIAL_IDS["im_end"])),
        "think_token_id": remap(find_added("<think>", ORIG_SPECIAL_IDS["think"])),
        "think_end_token_id": remap(find_added("</think>", ORIG_SPECIAL_IDS["think_end"])),
    }
    special_tokens = {
        t["content"]: {"old_id": int(t["id"]), "new_id": old_to_new[int(t["id"])]}
        for t in added
    }

    # --- category statistics -----------------------------------------------
    base_bytes = sum(1 for tid in keep_ids if tid < BASE_BYTE_TOKENS)
    added_count = sum(1 for tid in keep_ids if tid in added_ids)
    allowed_jpcjk = sum(
        1 for tid in keep_ids
        if tid >= BASE_BYTE_TOKENS and tid < n_model_vocab and allowed[tid] and jpcjk[tid]
    )
    allowed_en_code = sum(
        1 for tid in keep_ids
        if tid >= BASE_BYTE_TOKENS and tid < n_model_vocab and allowed[tid] and not jpcjk[tid]
    )
    closure_fragments = sum(
        1 for tid in keep_ids
        if tid >= BASE_BYTE_TOKENS and tid < n_model_vocab and not allowed[tid]
    )
    categorized = base_bytes + added_count + allowed_jpcjk + allowed_en_code + closure_fragments
    if categorized != len(keep_ids):
        # Any non-allowed padding token (only possible with max_vocab=0 padding).
        other = len(keep_ids) - categorized
    else:
        other = 0

    old_total = n_model_vocab + len(added)
    allowed_before_budget = (
        BASE_BYTE_TOKENS
        + len(added)
        + sum(1 for tid in range(BASE_BYTE_TOKENS, n_model_vocab) if allowed[tid])
    )

    stats = {
        "old_model_vocab_size": n_model_vocab,
        "old_added_tokens": len(added),
        "old_total_vocab_size": old_total,
        "old_gguf_vocab_size": 151936,
        "old_merges": len(merges),
        "allowed_before_budget": allowed_before_budget,
        "max_vocab": int(max_vocab) if max_vocab else 0,
        "vocab_size": len(keep_ids),
        "vocab_size_keep": len(keep_ids),
        "alignment": VOCAB_ALIGNMENT,
        "is_aligned": len(keep_ids) % VOCAB_ALIGNMENT == 0,
        "kept_merges": len(keep_merge_indices),
        "kept_base_byte_tokens": base_bytes,
        "kept_added_special_tokens": added_count,
        "kept_jp_cjk_tokens": allowed_jpcjk,
        "kept_en_latin_code_tokens": allowed_en_code,
        "kept_closure_fragment_tokens": closure_fragments,
        "kept_other_padding_tokens": other,
        "pruned_base_vocab_tokens": n_model_vocab - sum(
            1 for tid in keep_ids if tid < n_model_vocab
        ),
        "pruned_total_tokens": old_total - len(keep_ids),
    }

    return {
        "keep_ids": keep_ids,
        "old_to_new": old_to_new,
        "keep_set": keep_set,
        "keep_merge_indices": keep_merge_indices,
        "kept_merges": kept_merges,
        "specials": special_ids,
        "special_tokens": special_tokens,
        "stats": stats,
        "id_to_token": id_to_token,
        "token_text": token_text,
        "added_tokens": added,
        "merges": merges,
        "allowed": allowed,
        "jpcjk": jpcjk,
    }


# ---------------------------------------------------------------------------
# keep_ids.json
# ---------------------------------------------------------------------------

def build_keep_ids_document(plan: dict, tokenizer_path: str) -> dict:
    keep_ids = plan["keep_ids"]
    old_to_new = {str(k): v for k, v in sorted(plan["old_to_new"].items())}
    return {
        "format": "maple-head-qat-keep-ids-v1",
        "tokenizer": os.path.abspath(tokenizer_path),
        "vocab_size": len(keep_ids),
        "vocab_size_keep": len(keep_ids),
        "alignment": VOCAB_ALIGNMENT,
        "old_model_vocab_size": plan["stats"]["old_model_vocab_size"],
        "old_added_tokens": plan["stats"]["old_added_tokens"],
        "old_total_vocab_size": plan["stats"]["old_total_vocab_size"],
        "old_gguf_vocab_size": plan["stats"]["old_gguf_vocab_size"],
        "keep_ids": keep_ids,
        "old_to_new": old_to_new,
        "specials": plan["specials"],
        "special_tokens": plan["special_tokens"],
        "keep_merge_indices": plan["keep_merge_indices"],
        "kept_merges": plan["kept_merges"],
        "stats": plan["stats"],
    }


# ---------------------------------------------------------------------------
# Round-trip verification with the `tokenizers` library
# ---------------------------------------------------------------------------

VERIFY_SAMPLES = [
    ("english", "The quick brown fox jumps over the lazy dog. Hello, world! It's 2026."),
    (
        "python",
        "def fib(n: int) -> int:\n"
        "    if n < 2:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n\n"
        "print([fib(i) for i in range(10)])\n",
    ),
    (
        "cpp",
        "#include <iostream>\n"
        "#include <vector>\n"
        "int main() {\n"
        "    std::vector<int> v{1, 2, 3};\n"
        '    std::cout << "hello" << std::endl;\n'
        "    return 0;\n"
        "}\n",
    ),
    (
        "html",
        '<!DOCTYPE html><html><body><div class="box" data-x="1">'
        "Hello &amp; 世界</div></body></html>",
    ),
    ("japanese", "こんにちは世界。今日はいい天気ですね！カタカナとひらがな、漢字テスト。"),
    ("chinese", "你好世界，今天天气很好。这是一个中文测试。"),
    (
        "utf8_fallback",
        "Привет, мир! مرحبا بالعالم שלום עולם สวัสดีชาวโลก 안녕하세요 😀🚀 café naïve",
    ),
    (
        "chat_special",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\n<think>2+2?</think>4<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n2+2=4\n</think>\n4<|im_end|>\n"
        "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 2, \"b\": 2}}\n</tool_call>",
    ),
]


def build_pruned_tokenizer_json(tok_json: dict, plan: dict) -> dict:
    new_json = copy.deepcopy(tok_json)
    old_to_new = plan["old_to_new"]
    id_to_token = plan["id_to_token"]
    keep_set = plan["keep_set"]

    new_vocab = {}
    for old_id in sorted(keep_set):
        if old_id < len(id_to_token):
            new_vocab[id_to_token[old_id]] = old_to_new[old_id]
    new_json["model"]["vocab"] = new_vocab
    new_json["model"]["merges"] = plan["kept_merges"]
    new_added = []
    for t in plan["added_tokens"]:
        t2 = dict(t)
        t2["id"] = old_to_new[int(t["id"])]
        new_added.append(t2)
    new_json["added_tokens"] = sorted(new_added, key=lambda t: int(t["id"]))
    return new_json


def verify_roundtrip(tok_json: dict, plan: dict, tokenizer_path: str) -> List[Tuple[str, bool, int, int]]:
    try:
        from tokenizers import Tokenizer
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "round-trip verification requires the `tokenizers` package "
            "(pip install tokenizers) or pass --no-verify"
        ) from e

    pruned_json = build_pruned_tokenizer_json(tok_json, plan)
    pruned_tok = Tokenizer.from_str(json.dumps(pruned_json, ensure_ascii=False))
    try:
        orig_tok = Tokenizer.from_file(tokenizer_path)
    except Exception:
        orig_tok = None

    vocab_size = plan["stats"]["vocab_size"]
    results: List[Tuple[str, bool, int, int]] = []
    for name, text in VERIFY_SAMPLES:
        enc = pruned_tok.encode(text, add_special_tokens=False)
        ids = list(enc.ids)
        decoded = pruned_tok.decode(ids, skip_special_tokens=False)
        ok = decoded == text and all(0 <= i < vocab_size for i in ids)
        if not ok:
            raise AssertionError(
                f"round-trip failed for {name}: decoded={decoded!r} expected={text!r}"
            )
        orig_len = len(orig_tok.encode(text, add_special_tokens=False).ids) if orig_tok else -1
        results.append((name, ok, len(ids), orig_len))
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def print_stats(plan: dict, tokenizer_path: str, roundtrip=None) -> None:
    s = plan["stats"]
    print("=" * 72)
    print("Tokenizer vocabulary pruning summary")
    print("=" * 72)
    print(f"Tokenizer:                    {tokenizer_path}")
    print(f"Original model.vocab:         {s['old_model_vocab_size']:,}")
    print(f"Original added/special:       {s['old_added_tokens']:,}")
    print(f"Original total (model+added): {s['old_total_vocab_size']:,}")
    print(f"Original GGUF padded vocab:   {s['old_gguf_vocab_size']:,}")
    print(f"Original merges:              {s['old_merges']:,}")
    print("-" * 72)
    print(f"Allowed before budget:        {s['allowed_before_budget']:,}")
    print(f"Max vocab budget:             {s['max_vocab']:,} (0 = no cap)")
    print(f"Surviving vocab size:         {s['vocab_size']:,}")
    print(f"Aligned to 256:               {s['is_aligned']} (alignment {s['alignment']})")
    print(f"Surviving merges:             {s['kept_merges']:,}")
    print("-" * 72)
    print("Kept composition:")
    print(f"  base byte tokens:           {s['kept_base_byte_tokens']:,}")
    print(f"  added / special tokens:     {s['kept_added_special_tokens']:,}")
    print(f"  JP / CJK tokens:            {s['kept_jp_cjk_tokens']:,}")
    print(f"  EN / Latin / code tokens:   {s['kept_en_latin_code_tokens']:,}")
    print(f"  closure byte-fragment toks: {s['kept_closure_fragment_tokens']:,}")
    if s["kept_other_padding_tokens"]:
        print(f"  other padding tokens:       {s['kept_other_padding_tokens']:,}")
    print(f"Pruned tokens:                {s['pruned_total_tokens']:,} "
          f"({100.0 * s['pruned_total_tokens'] / s['old_total_vocab_size']:.1f}%)")
    print("-" * 72)
    print("Remapped special token IDs:")
    for k, v in plan["specials"].items():
        print(f"  {k:22s} = {v}")
    print("  all added tokens:")
    for content, pair in plan["special_tokens"].items():
        if pair["old_id"] is None:
            continue
        print(f"    {content!r:24s} {pair['old_id']} -> {pair['new_id']}")
    if roundtrip is not None:
        print("-" * 72)
        print("Round-trip verification (encode -> decode, zero <unk>):")
        print(f"  {'sample':16s} {'ok':>4s} {'pruned_toks':>12s} {'orig_toks':>10s}")
        for name, ok, n_new, n_old in roundtrip:
            print(f"  {name:16s} {str(ok):>4s} {n_new:12d} {n_old:10d}")
    print("=" * 72)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    default_tok = os.path.join(repo, "models", "tokenizer.json")
    default_out = os.path.join(here, "keep_ids.json")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default=default_tok, help="path to tokenizer.json")
    ap.add_argument("--output", default=default_out, help="path for keep_ids.json")
    ap.add_argument("--dry-run", action="store_true", help="compute + verify, do not write keep_ids.json")
    ap.add_argument(
        "--max-vocab",
        type=int,
        default=96000,
        help="target vocab budget, rounded down to a multiple of 256 (default 96000; 0 = keep all allowed tokens)",
    )
    ap.add_argument("--no-verify", action="store_true", help="skip tokenizers round-trip verification")
    args = ap.parse_args()

    with open(args.tokenizer, "r", encoding="utf-8") as f:
        tok_json = json.load(f)

    plan = build_plan(tok_json, max_vocab=args.max_vocab)

    roundtrip = None
    if not args.no_verify:
        roundtrip = verify_roundtrip(tok_json, plan, args.tokenizer)

    print_stats(plan, args.tokenizer, roundtrip)

    if args.dry_run:
        print("Dry run: keep_ids.json NOT written.")
        return 0

    doc = build_keep_ids_document(plan, args.tokenizer)
    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    os.replace(tmp_path, out_path)
    print(f"Wrote {out_path} ({os.path.getsize(out_path):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
