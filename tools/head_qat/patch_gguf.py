#!/usr/bin/env python3
"""Pure-Python GGUF v3 rewriter for vocab-pruned Maple models.

Modes
-----
--keep-q4k (instant, CPU only, no retraining):
    Slices ``output.weight`` Q4_K rows and ``token_embd.weight`` F16 rows to
    the kept vocabulary, and remaps tokenizer metadata + special token IDs.

--tq1-head lm_head_tq1.bin:
    Replaces ``output.weight`` with packed GGML_TYPE_TQ1_0 (type 34) blocks
    produced by train_head_tq1.py, slices ``token_embd.weight`` F16 rows, and
    remaps tokenizer metadata + special token IDs.

Tensor data is streamed in 64 MiB chunks so peak RAM stays small. All
tensors remain 32-byte (general.alignment) aligned and the output is
validated (header, offsets, sizes, tokenizer arrays, sampled rows) before
being atomically moved into place.

Usage:
  python3 tools/head_qat/patch_gguf.py --keep-q4k \
      --input models/maple-preview-TQ1_0-head-Q4_K.gguf \
      --output models/maple-preview-TQ1_0-head-Q4_K.pruned-q4k.gguf \
      --keep-ids tools/head_qat/keep_ids.json

  python3 tools/head_qat/patch_gguf.py --tq1-head lm_head_tq1.bin \
      --input models/maple-preview-TQ1_0-head-Q4_K.gguf \
      --output models/maple-preview-TQ1_0-head-Q4_K.pruned-tq1.gguf \
      --keep-ids tools/head_qat/keep_ids.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_K = 12
GGML_TYPE_TQ1_0 = 34

# type id -> (block_size, bytes_per_block)
GGML_TYPE_LAYOUT: Dict[int, Tuple[int, int]] = {
    0: (1, 4),        # F32
    1: (1, 2),        # F16
    2: (32, 18),      # Q4_0
    3: (32, 20),      # Q4_1
    6: (32, 22),      # Q5_0
    7: (32, 24),      # Q5_1
    8: (32, 34),      # Q8_0
    9: (32, 40),      # Q8_1
    10: (256, 84),    # Q2_K
    11: (256, 110),   # Q3_K
    12: (256, 144),   # Q4_K
    13: (256, 176),   # Q5_K
    14: (256, 210),   # Q6_K
    15: (256, 292),   # Q8_K
    16: (256, 66),    # IQ2_XXS
    17: (256, 74),    # IQ2_XS
    18: (256, 98),    # IQ3_XXS
    19: (256, 50),    # IQ1_S
    20: (32, 18),     # IQ4_NL
    21: (256, 110),   # IQ3_S
    22: (256, 82),    # IQ2_S
    23: (256, 136),   # IQ4_XS
    24: (1, 1),       # I8
    25: (1, 2),       # I16
    26: (1, 4),       # I32
    27: (1, 8),       # I64
    28: (1, 8),       # F64
    29: (256, 56),    # IQ1_M
    30: (1, 2),       # BF16
    34: (256, 54),    # TQ1_0 (qs[48] + qh[4] + fp16 d)
    35: (256, 66),    # TQ2_0
    39: (32, 17),     # MXFP4
    41: (128, 18),    # Q1_0 (if present in newer ggml)
}

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 41: "Q1_0",
}

VALUE_TYPE_FMT = {
    0: "B",  # UINT8
    1: "b",  # INT8
    2: "H",  # UINT16
    3: "h",  # INT16
    4: "I",  # UINT32
    5: "i",  # INT32
    6: "f",  # FLOAT32
    7: "?",  # BOOL
    10: "Q",  # UINT64
    11: "q",  # INT64
    12: "d",  # FLOAT64
}
VALUE_TYPE_STRING = 8
VALUE_TYPE_ARRAY = 9


def align_up(x: int, alignment: int) -> int:
    return (x + alignment - 1) // alignment * alignment


def type_name(ttype: int) -> str:
    return GGML_TYPE_NAMES.get(ttype, f"TYPE_{ttype}")


def tensor_nbytes(dims: Sequence[int], ttype: int) -> int:
    n_elem = 1
    for d in dims:
        n_elem *= int(d)
    if ttype not in GGML_TYPE_LAYOUT:
        raise ValueError(f"unknown GGML tensor type {ttype}")
    block, block_bytes = GGML_TYPE_LAYOUT[ttype]
    if n_elem % block != 0:
        raise ValueError(f"tensor elements {n_elem} not divisible by block {block} for {type_name(ttype)}")
    return (n_elem // block) * block_bytes


# ---------------------------------------------------------------------------
# GGUF value / header parsing & serialization
# ---------------------------------------------------------------------------

class GgufValue:
    __slots__ = ("vtype", "value", "elem_type")

    def __init__(self, vtype: int, value: Any, elem_type: Optional[int] = None):
        self.vtype = vtype
        self.value = value
        self.elem_type = elem_type


class TensorInfo:
    __slots__ = ("name", "dims", "ttype", "offset", "nbytes")

    def __init__(self, name: str, dims: List[int], ttype: int, offset: int):
        self.name = name
        self.dims = dims
        self.ttype = ttype
        self.offset = offset
        self.nbytes = 0

    def clone(self) -> "TensorInfo":
        t = TensorInfo(self.name, list(self.dims), self.ttype, self.offset)
        t.nbytes = self.nbytes
        return t


class GgufHeader:
    def __init__(self):
        self.version = GGUF_VERSION
        self.kvs: List[Tuple[str, GgufValue]] = []
        self.tensors: List[TensorInfo] = []
        self.alignment = 32
        self.data_start = 0
        self.file_size = 0

    def kv_map(self) -> Dict[str, GgufValue]:
        return {k: v for k, v in self.kvs}

    def get_kv(self, key: str) -> Optional[GgufValue]:
        for k, v in self.kvs:
            if k == key:
                return v
        return None

    def set_kv(self, key: str, value: Any, elem_type: Optional[int] = None) -> None:
        """Update an existing KV preserving its type, or append if missing."""
        for i, (k, v) in enumerate(self.kvs):
            if k == key:
                self.kvs[i] = (key, GgufValue(v.vtype, value, v.elem_type if v.vtype == VALUE_TYPE_ARRAY else None))
                return
        # Infer a sensible type for a missing key.
        if isinstance(value, list):
            et = elem_type if elem_type is not None else VALUE_TYPE_STRING
            self.kvs.append((key, GgufValue(VALUE_TYPE_ARRAY, value, et)))
        elif isinstance(value, bool):
            self.kvs.append((key, GgufValue(7, value)))
        elif isinstance(value, int):
            self.kvs.append((key, GgufValue(4, value)))
        elif isinstance(value, float):
            self.kvs.append((key, GgufValue(6, value)))
        else:
            self.kvs.append((key, GgufValue(VALUE_TYPE_STRING, str(value))))


def _read_exact(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise EOFError(f"unexpected EOF: wanted {n} bytes, got {len(b)}")
    return b


def _read_u32(f) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_string(f) -> str:
    n = _read_u64(f)
    return _read_exact(f, n).decode("utf-8", errors="surrogateescape")


def _read_value(f, vtype: int) -> GgufValue:
    if vtype == VALUE_TYPE_STRING:
        return GgufValue(vtype, _read_string(f))
    if vtype == VALUE_TYPE_ARRAY:
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type == VALUE_TYPE_STRING:
            vals = [_read_string(f) for _ in range(count)]
        elif elem_type == VALUE_TYPE_ARRAY:
            vals = [_read_value(f, VALUE_TYPE_ARRAY) for _ in range(count)]
        else:
            if elem_type not in VALUE_TYPE_FMT:
                raise ValueError(f"unsupported GGUF array element type {elem_type}")
            fmt = "<" + VALUE_TYPE_FMT[elem_type] * count
            raw = _read_exact(f, struct.calcsize(fmt))
            vals = list(struct.unpack(fmt, raw))
        return GgufValue(vtype, vals, elem_type)
    if vtype not in VALUE_TYPE_FMT:
        raise ValueError(f"unsupported GGUF value type {vtype}")
    fmt = "<" + VALUE_TYPE_FMT[vtype]
    return GgufValue(vtype, struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0])


def _write_string(buf, s: str) -> None:
    b = s.encode("utf-8", errors="surrogateescape")
    buf.write(struct.pack("<Q", len(b)))
    buf.write(b)


def _write_value(buf, val: GgufValue) -> None:
    if val.vtype == VALUE_TYPE_STRING:
        _write_string(buf, val.value)
        return
    if val.vtype == VALUE_TYPE_ARRAY:
        et = val.elem_type
        buf.write(struct.pack("<IQ", et, len(val.value)))
        if et == VALUE_TYPE_STRING:
            for s in val.value:
                _write_string(buf, s)
        elif et == VALUE_TYPE_ARRAY:
            for sub in val.value:
                _write_value(buf, sub)
        else:
            fmt = "<" + VALUE_TYPE_FMT[et] * len(val.value)
            buf.write(struct.pack(fmt, *val.value))
        return
    buf.write(struct.pack("<" + VALUE_TYPE_FMT[val.vtype], val.value))


def parse_gguf(path: str, parse_tensor_data: bool = False) -> GgufHeader:
    """Parse a GGUF header (metadata + tensor infos)."""
    hdr = GgufHeader()
    with open(path, "rb") as f:
        hdr.file_size = os.path.getsize(path)
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file (magic={magic!r})")
        hdr.version = _read_u32(f)
        if hdr.version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {hdr.version}")
        tensor_count = _read_u64(f)
        kv_count = _read_u64(f)
        for _ in range(kv_count):
            key = _read_string(f)
            vtype = _read_u32(f)
            val = _read_value(f, vtype)
            hdr.kvs.append((key, val))
        for _ in range(tensor_count):
            name = _read_string(f)
            n_dims = _read_u32(f)
            dims = [_read_u64(f) for _ in range(n_dims)]
            ttype = _read_u32(f)
            offset = _read_u64(f)
            hdr.tensors.append(TensorInfo(name, dims, ttype, offset))

        align_kv = hdr.get_kv("general.alignment")
        if align_kv is not None and align_kv.vtype in VALUE_TYPE_FMT:
            hdr.alignment = int(align_kv.value)
        else:
            hdr.alignment = 32
        if hdr.alignment <= 0 or (hdr.alignment & (hdr.alignment - 1)) != 0:
            raise ValueError(f"{path}: invalid alignment {hdr.alignment}")

        header_end = f.tell()
        hdr.data_start = align_up(header_end, hdr.alignment)
        if hdr.data_start > hdr.file_size:
            raise ValueError(f"{path}: truncated file (data_start {hdr.data_start} > size {hdr.file_size})")

        data_size = hdr.file_size - hdr.data_start
        for t in hdr.tensors:
            t.nbytes = tensor_nbytes(t.dims, t.ttype)
            if t.offset % hdr.alignment != 0:
                raise ValueError(
                    f"{path}: tensor {t.name} offset {t.offset} not aligned to {hdr.alignment}"
                )
            if t.offset + t.nbytes > data_size:
                raise ValueError(
                    f"{path}: tensor {t.name} range [{t.offset}, {t.offset + t.nbytes}) "
                    f"exceeds data section ({data_size} bytes)"
                )

        # Check for overlaps in the input tensor data.
        ordered = sorted(hdr.tensors, key=lambda t: t.offset)
        prev_end = 0
        for t in ordered:
            if t.offset < prev_end:
                raise ValueError(f"{path}: overlapping tensor data at {t.name}")
            prev_end = t.offset + t.nbytes

    return hdr


def serialize_header(kvs: Sequence[Tuple[str, GgufValue]], tensors: Sequence[TensorInfo]) -> bytes:
    buf = io.BytesIO()
    buf.write(GGUF_MAGIC)
    buf.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))
    for key, val in kvs:
        _write_string(buf, key)
        buf.write(struct.pack("<I", val.vtype))
        _write_value(buf, val)
    for t in tensors:
        _write_string(buf, t.name)
        buf.write(struct.pack("<I", len(t.dims)))
        for d in t.dims:
            buf.write(struct.pack("<Q", int(d)))
        buf.write(struct.pack("<IQ", t.ttype, t.offset))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Streaming tensor data copy
# ---------------------------------------------------------------------------

def copy_raw(in_f, out_f, src_offset: int, nbytes: int, chunk_bytes: int) -> None:
    in_f.seek(src_offset)
    remaining = nbytes
    while remaining > 0:
        n = min(chunk_bytes, remaining)
        data = in_f.read(n)
        if len(data) != n:
            raise EOFError(f"short read while copying raw tensor ({len(data)} < {n})")
        out_f.write(data)
        remaining -= n


def copy_sliced_rows(
    in_f,
    out_f,
    src_data_start: int,
    src_tensor_offset: int,
    row_bytes: int,
    keep_ids: Sequence[int],
    chunk_bytes: int,
) -> None:
    """Copy selected rows (new order = keep_ids) from an input tensor."""
    rows_per_batch = max(1, chunk_bytes // row_bytes)
    total_rows = len(keep_ids)
    base = src_data_start + src_tensor_offset
    for start in range(0, total_rows, rows_per_batch):
        batch = keep_ids[start:start + rows_per_batch]
        buf = bytearray()
        i = 0
        n = len(batch)
        while i < n:
            # Group consecutive old ids into one contiguous read.
            j = i + 1
            while j < n and batch[j] == batch[j - 1] + 1:
                j += 1
            run_rows = j - i
            run_bytes = run_rows * row_bytes
            in_f.seek(base + batch[i] * row_bytes)
            remaining = run_bytes
            while remaining > 0:
                take = min(chunk_bytes, remaining)
                data = in_f.read(take)
                if len(data) != take:
                    raise EOFError(
                        f"short read in row slice: wanted {take}, got {len(data)} "
                        f"(old_id={batch[i]}, row_bytes={row_bytes})"
                    )
                buf.extend(data)
                remaining -= take
            i = j
        out_f.write(buf)


# ---------------------------------------------------------------------------
# Patching
# ---------------------------------------------------------------------------

def load_keep_ids(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, list):
        doc = {"keep_ids": doc}
    if "keep_ids" not in doc:
        raise ValueError(f"{path}: missing 'keep_ids'")
    keep_ids = [int(x) for x in doc["keep_ids"]]
    if not keep_ids:
        raise ValueError(f"{path}: empty keep_ids")
    if len(set(keep_ids)) != len(keep_ids):
        raise ValueError(f"{path}: duplicate ids in keep_ids")
    if min(keep_ids) < 0:
        raise ValueError(f"{path}: negative id in keep_ids")
    old_to_new_raw = doc.get("old_to_new")
    if old_to_new_raw is not None:
        old_to_new = {int(k): int(v) for k, v in old_to_new_raw.items()}
    else:
        old_to_new = {old: new for new, old in enumerate(keep_ids)}
    for new, old in enumerate(keep_ids):
        if old_to_new.get(old) != new:
            raise ValueError(f"{path}: old_to_new inconsistent for old id {old}")
    doc["keep_ids"] = keep_ids
    doc["old_to_new"] = old_to_new
    return doc


def remap_special_ids(hdr: GgufHeader, keep_doc: dict, old_to_new: Dict[int, int]) -> Dict[str, Tuple[int, int]]:
    """Remap tokenizer.ggml.*_token_id metadata entries."""
    remapped: Dict[str, Tuple[int, int]] = {}
    specials = keep_doc.get("specials", {}) or {}
    for key, val in list(hdr.kvs):
        if not key.startswith("tokenizer.ggml.") or not key.endswith("_token_id"):
            continue
        if val.vtype not in VALUE_TYPE_FMT or isinstance(val.value, bool):
            continue
        old_id = int(val.value)
        if old_id not in old_to_new:
            raise ValueError(
                f"metadata {key}={old_id} refers to a token id that was pruned "
                f"(not in keep_ids)"
            )
        new_id = old_to_new[old_id]
        suffix = key[len("tokenizer.ggml."):]
        if suffix in specials and specials[suffix] is not None and int(specials[suffix]) != new_id:
            raise ValueError(
                f"metadata {key}: old id {old_id} -> {new_id}, but keep_ids.json "
                f"specials[{suffix!r}] = {specials[suffix]}"
            )
        hdr.set_kv(key, new_id)
        remapped[key] = (old_id, new_id)
    return remapped


def build_new_tensors(
    in_hdr: GgufHeader,
    keep_ids: Sequence[int],
    mode: str,
    tq1_head_path: Optional[str],
    tq1_head_size: int,
) -> Tuple[List[TensorInfo], Dict[str, int]]:
    """Return new tensor infos (with nbytes + new offsets) and layout info."""
    v_keep = len(keep_ids)
    embd = next((t for t in in_hdr.tensors if t.name == "token_embd.weight"), None)
    out_w = next((t for t in in_hdr.tensors if t.name == "output.weight"), None)
    if embd is None:
        raise ValueError("input GGUF missing token_embd.weight")
    if out_w is None:
        raise ValueError("input GGUF missing output.weight")

    # Validate token_embd: F16 [H, V_old]
    if embd.ttype != GGML_TYPE_F16 or len(embd.dims) != 2:
        raise ValueError(
            f"token_embd.weight must be F16 2D, got {type_name(embd.ttype)} dims={embd.dims}"
        )
    hidden = int(embd.dims[0])
    v_old = int(embd.dims[1])
    if max(keep_ids) >= v_old:
        raise ValueError(f"keep_ids max {max(keep_ids)} >= input vocab {v_old}")
    if len(out_w.dims) != 2 or int(out_w.dims[0]) != hidden:
        raise ValueError(
            f"output.weight dims {out_w.dims} incompatible with hidden size {hidden}"
        )
    if int(out_w.dims[1]) != v_old:
        raise ValueError(
            f"output.weight vocab dim {out_w.dims[1]} != token_embd vocab dim {v_old}"
        )

    hidden_bytes = hidden * 2
    if hidden % 256 != 0:
        raise ValueError(f"hidden size {hidden} not divisible by 256 (TQ1_0 block)")
    tq1_row_bytes = (hidden // 256) * 54
    q4k_row_bytes = (hidden // 256) * 144

    if mode == "tq1":
        if out_w.ttype not in (GGML_TYPE_Q4_K, GGML_TYPE_TQ1_0):
            raise ValueError(
                f"output.weight has unexpected input type {type_name(out_w.ttype)}"
            )
        expected_size = v_keep * tq1_row_bytes
        if tq1_head_size != expected_size:
            raise ValueError(
                f"lm_head_tq1.bin size {tq1_head_size} != expected {expected_size} "
                f"({v_keep} rows x {tq1_row_bytes} bytes)"
            )
    elif mode == "q4k":
        if out_w.ttype != GGML_TYPE_Q4_K:
            raise ValueError(
                f"--keep-q4k requires input output.weight to be Q4_K, got {type_name(out_w.ttype)}"
            )
    else:
        raise ValueError(f"unknown mode {mode}")

    new_tensors: List[TensorInfo] = []
    for t in in_hdr.tensors:
        nt = t.clone()
        if t.name == "token_embd.weight":
            nt.dims = [hidden, v_keep]
            nt.nbytes = v_keep * hidden_bytes
        elif t.name == "output.weight":
            nt.dims = [hidden, v_keep]
            if mode == "tq1":
                nt.ttype = GGML_TYPE_TQ1_0
                nt.nbytes = v_keep * tq1_row_bytes
            else:
                nt.ttype = GGML_TYPE_Q4_K
                nt.nbytes = v_keep * q4k_row_bytes
        else:
            nt.nbytes = tensor_nbytes(nt.dims, nt.ttype)
        new_tensors.append(nt)

    # Compute aligned new offsets sequentially.
    cur = 0
    for nt in new_tensors:
        cur = align_up(cur, in_hdr.alignment)
        nt.offset = cur
        cur += nt.nbytes
    total_data = cur

    layout = {
        "hidden": hidden,
        "v_old": v_old,
        "v_keep": v_keep,
        "hidden_bytes": hidden_bytes,
        "tq1_row_bytes": tq1_row_bytes,
        "q4k_row_bytes": q4k_row_bytes,
        "total_data": total_data,
        "embd_old_offset": embd.offset,
        "out_old_offset": out_w.offset,
    }
    return new_tensors, layout


def patch_gguf(
    input_path: str,
    output_path: str,
    keep_doc: dict,
    mode: str,
    tq1_head_path: Optional[str],
    chunk_mib: int = 64,
) -> dict:
    chunk_bytes = max(1, int(chunk_mib)) * 1024 * 1024
    keep_ids: List[int] = keep_doc["keep_ids"]
    old_to_new: Dict[int, int] = keep_doc["old_to_new"]
    v_keep = len(keep_ids)

    in_hdr = parse_gguf(input_path)
    old_offset_by_name = {t.name: t.offset for t in in_hdr.tensors}
    tq1_head_size = os.path.getsize(tq1_head_path) if tq1_head_path else 0

    # --- validate tokenizer metadata before doing any work ----------------
    tokens_kv = in_hdr.get_kv("tokenizer.ggml.tokens")
    if tokens_kv is None or tokens_kv.vtype != VALUE_TYPE_ARRAY or tokens_kv.elem_type != VALUE_TYPE_STRING:
        raise ValueError("input GGUF missing tokenizer.ggml.tokens string array")
    old_tokens: List[str] = tokens_kv.value
    if len(old_tokens) != int(next(t for t in in_hdr.tensors if t.name == "token_embd.weight").dims[1]):
        # token_embd vocab dim is authoritative for tensor slicing; tokenizer
        # array should match it.
        raise ValueError(
            f"tokenizer.ggml.tokens length {len(old_tokens)} != token_embd vocab dim"
        )
    if max(keep_ids) >= len(old_tokens):
        raise ValueError(f"keep_ids max {max(keep_ids)} >= tokenizer tokens length {len(old_tokens)}")
    new_tokens = [old_tokens[i] for i in keep_ids]

    type_kv = in_hdr.get_kv("tokenizer.ggml.token_type")
    new_token_types: Optional[List[int]] = None
    if type_kv is not None:
        if type_kv.vtype != VALUE_TYPE_ARRAY or len(type_kv.value) != len(old_tokens):
            raise ValueError("tokenizer.ggml.token_type length does not match tokens")
        new_token_types = [type_kv.value[i] for i in keep_ids]

    merges_kv = in_hdr.get_kv("tokenizer.ggml.merges")
    if merges_kv is None or merges_kv.vtype != VALUE_TYPE_ARRAY or merges_kv.elem_type != VALUE_TYPE_STRING:
        raise ValueError("input GGUF missing tokenizer.ggml.merges string array")
    old_merges: List[str] = merges_kv.value
    keep_merge_indices = keep_doc.get("keep_merge_indices")
    kept_merges_doc = keep_doc.get("kept_merges")
    if keep_merge_indices is not None:
        idxs = [int(i) for i in keep_merge_indices]
        if idxs and max(idxs) >= len(old_merges):
            raise ValueError(f"keep_merge_indices max {max(idxs)} >= input merges {len(old_merges)}")
        new_merges = [old_merges[i] for i in idxs]
        if kept_merges_doc is not None and new_merges != list(kept_merges_doc):
            raise ValueError(
                "kept_merges in keep_ids.json does not match input GGUF merges at "
                "keep_merge_indices (tokenizer/GGUF mismatch)"
            )
    elif kept_merges_doc is not None:
        new_merges = list(kept_merges_doc)
    else:
        # Fallback: filter merges whose parts and concatenation are kept.
        kept_token_set = set(new_tokens)
        new_merges = []
        for m in old_merges:
            parts = m.split(" ")
            if len(parts) == 2 and parts[0] in kept_token_set and parts[1] in kept_token_set \
                    and (parts[0] + parts[1]) in kept_token_set:
                new_merges.append(m)

    # --- metadata updates ---------------------------------------------------
    # Work on a copy of KVs so the input header object stays pristine for validation.
    out_kvs = [(k, GgufValue(v.vtype, v.value, v.elem_type)) for k, v in in_hdr.kvs]
    tmp_hdr = GgufHeader()
    tmp_hdr.kvs = out_kvs
    tmp_hdr.alignment = in_hdr.alignment
    tmp_hdr.set_kv("maple.vocab_size", v_keep)
    tmp_hdr.set_kv("tokenizer.ggml.tokens", new_tokens)
    if new_token_types is not None:
        tmp_hdr.set_kv("tokenizer.ggml.token_type", new_token_types)
    tmp_hdr.set_kv("tokenizer.ggml.merges", new_merges)
    remapped_specials = remap_special_ids(tmp_hdr, keep_doc, old_to_new)
    out_kvs = tmp_hdr.kvs

    # --- build output tensor table -----------------------------------------
    new_tensors, layout = build_new_tensors(
        in_hdr, keep_ids, mode, tq1_head_path, tq1_head_size
    )

    header_bytes = serialize_header(out_kvs, new_tensors)
    data_start = align_up(len(header_bytes), in_hdr.alignment)

    out_abs = os.path.abspath(output_path)
    in_abs = os.path.abspath(input_path)
    if out_abs == in_abs:
        raise ValueError("output path must differ from input path")
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    tmp_path = out_abs + ".tmp"

    print(f"[patch] input:  {input_path} ({in_hdr.file_size:,} bytes)", flush=True)
    print(f"[patch] output: {output_path}", flush=True)
    print(f"[patch] mode={mode} vocab {layout['v_old']:,} -> {layout['v_keep']:,} "
          f"tokens {len(old_tokens):,} -> {len(new_tokens):,}, "
          f"merges {len(old_merges):,} -> {len(new_merges):,}", flush=True)
    print(f"[patch] header {len(header_bytes):,} B, data_start {data_start:,} B, "
          f"data {layout['total_data']:,} B, chunk {chunk_mib} MiB", flush=True)

    # --- write output -------------------------------------------------------
    with open(input_path, "rb") as in_f, open(tmp_path, "wb") as out_f:
        out_f.write(header_bytes)
        pad = data_start - len(header_bytes)
        if pad:
            out_f.write(b"\x00" * pad)

        for nt in new_tensors:
            # Ensure aligned padding before tensor data.
            expected_pos = data_start + nt.offset
            cur_pos = out_f.tell()
            if cur_pos > expected_pos:
                raise RuntimeError(f"internal layout error: pos {cur_pos} > expected {expected_pos}")
            if cur_pos < expected_pos:
                out_f.write(b"\x00" * (expected_pos - cur_pos))

            if nt.name == "token_embd.weight":
                copy_sliced_rows(
                    in_f, out_f, in_hdr.data_start, layout["embd_old_offset"],
                    layout["hidden_bytes"], keep_ids, chunk_bytes,
                )
            elif nt.name == "output.weight":
                if mode == "tq1":
                    assert tq1_head_path is not None
                    with open(tq1_head_path, "rb") as hf:
                        copy_raw(hf, out_f, 0, tq1_head_size, chunk_bytes)
                else:
                    copy_sliced_rows(
                        in_f, out_f, in_hdr.data_start, layout["out_old_offset"],
                        layout["q4k_row_bytes"], keep_ids, chunk_bytes,
                    )
            else:
                copy_raw(
                    in_f, out_f,
                    in_hdr.data_start + old_offset_by_name[nt.name],
                    nt.nbytes, chunk_bytes,
                )

        expected_size = data_start + layout["total_data"]
        if out_f.tell() != expected_size:
            raise RuntimeError(
                f"output size mismatch: wrote {out_f.tell()} expected {expected_size}"
            )

    # --- validate output before moving into place --------------------------
    try:
        info = validate_output(
            tmp_path, input_path, in_hdr, keep_doc, new_tensors, new_merges,
            new_tokens, new_token_types, remapped_specials, mode,
            tq1_head_path, layout, data_start,
        )
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise

    os.replace(tmp_path, out_abs)
    info.update({
        "input_path": in_abs,
        "output_path": out_abs,
        "input_bytes": in_hdr.file_size,
        "output_bytes": os.path.getsize(out_abs),
        "vocab_old": layout["v_old"],
        "vocab_new": layout["v_keep"],
        "mode": mode,
    })
    saved = info["input_bytes"] - info["output_bytes"]
    print(f"[patch] wrote {out_abs} ({info['output_bytes']:,} bytes, "
          f"saved {saved:,} bytes / {100.0 * saved / info['input_bytes']:.2f}%)", flush=True)
    print("[patch] validation PASSED", flush=True)
    return info


def validate_output(
    path: str,
    input_path: str,
    in_hdr: GgufHeader,
    keep_doc: dict,
    expected_tensors: List[TensorInfo],
    expected_merges: List[str],
    expected_tokens: List[str],
    expected_token_types: Optional[List[int]],
    remapped_specials: Dict[str, Tuple[int, int]],
    mode: str,
    tq1_head_path: Optional[str],
    layout: dict,
    data_start: int,
) -> dict:
    hdr = parse_gguf(path)
    if hdr.version != GGUF_VERSION:
        raise AssertionError(f"output GGUF version {hdr.version} != {GGUF_VERSION}")
    if len(hdr.tensors) != len(expected_tensors):
        raise AssertionError("output tensor count mismatch")
    if len(hdr.kvs) != len(in_hdr.kvs):
        raise AssertionError(
            f"output KV count {len(hdr.kvs)} != input KV count {len(in_hdr.kvs)}"
        )

    # Metadata checks
    kv = hdr.kv_map()
    if "maple.vocab_size" not in kv or int(kv["maple.vocab_size"].value) != layout["v_keep"]:
        raise AssertionError("maple.vocab_size not remapped")
    if kv["tokenizer.ggml.tokens"].value != expected_tokens:
        raise AssertionError("tokenizer.ggml.tokens slice mismatch")
    if expected_token_types is not None:
        if kv["tokenizer.ggml.token_type"].value != expected_token_types:
            raise AssertionError("tokenizer.ggml.token_type slice mismatch")
    if kv["tokenizer.ggml.merges"].value != expected_merges:
        raise AssertionError("tokenizer.ggml.merges filter mismatch")
    for key, (old_id, new_id) in remapped_specials.items():
        if key not in kv or int(kv[key].value) != new_id:
            raise AssertionError(f"special id metadata {key} not remapped to {new_id}")

    # Tensor offsets/sizes/alignment
    if hdr.data_start != data_start:
        raise AssertionError(f"output data_start {hdr.data_start} != expected {data_start}")
    expected_by_name = {t.name: t for t in expected_tensors}
    if [t.name for t in hdr.tensors] != [t.name for t in expected_tensors]:
        raise AssertionError("output tensor order/names mismatch")
    prev_end = 0
    for got in hdr.tensors:
        exp = expected_by_name[got.name]
        if got.dims != exp.dims:
            raise AssertionError(f"tensor {got.name} dims {got.dims} != {exp.dims}")
        if got.ttype != exp.ttype:
            raise AssertionError(f"tensor {got.name} type {got.ttype} != {exp.ttype}")
        if got.offset != exp.offset:
            raise AssertionError(f"tensor {got.name} offset {got.offset} != {exp.offset}")
        if got.nbytes != exp.nbytes:
            raise AssertionError(f"tensor {got.name} nbytes {got.nbytes} != {exp.nbytes}")
        if got.offset % hdr.alignment != 0:
            raise AssertionError(f"tensor {got.name} offset not aligned")
        if got.offset < prev_end:
            raise AssertionError(f"tensor {got.name} overlaps previous tensor")
        prev_end = got.offset + got.nbytes
    if prev_end != layout["total_data"]:
        raise AssertionError(f"output data end {prev_end} != expected {layout['total_data']}")
    if hdr.file_size != hdr.data_start + prev_end:
        raise AssertionError(
            f"output file size {hdr.file_size} != {hdr.data_start + prev_end}"
        )

    # Sampled row checks against input / lm_head_tq1.bin
    keep_ids: List[int] = keep_doc["keep_ids"]
    v_keep = len(keep_ids)
    sample_rows = sorted({0, v_keep // 2, v_keep - 1})
    embd_new = next(t for t in hdr.tensors if t.name == "token_embd.weight")
    out_new = next(t for t in hdr.tensors if t.name == "output.weight")
    hidden = layout["hidden"]
    with open(path, "rb") as out_f, open(input_path, "rb") as in_f:
        for new_row in sample_rows:
            old_row = keep_ids[new_row]
            # token_embd F16 row check
            out_f.seek(hdr.data_start + embd_new.offset + new_row * layout["hidden_bytes"])
            got_row = out_f.read(layout["hidden_bytes"])
            in_f.seek(in_hdr.data_start + layout["embd_old_offset"] + old_row * layout["hidden_bytes"])
            exp_row = in_f.read(layout["hidden_bytes"])
            if got_row != exp_row:
                raise AssertionError(f"token_embd row {new_row} (old {old_row}) mismatch")
            # output.weight row check
            if mode == "q4k":
                out_f.seek(hdr.data_start + out_new.offset + new_row * layout["q4k_row_bytes"])
                got_row = out_f.read(layout["q4k_row_bytes"])
                in_f.seek(in_hdr.data_start + layout["out_old_offset"] + old_row * layout["q4k_row_bytes"])
                exp_row = in_f.read(layout["q4k_row_bytes"])
                if got_row != exp_row:
                    raise AssertionError(f"output.weight Q4_K row {new_row} mismatch")
            else:
                assert tq1_head_path is not None
                with open(tq1_head_path, "rb") as hf:
                    hf.seek(new_row * layout["tq1_row_bytes"])
                    exp_row = hf.read(layout["tq1_row_bytes"])
                out_f.seek(hdr.data_start + out_new.offset + new_row * layout["tq1_row_bytes"])
                got_row = out_f.read(layout["tq1_row_bytes"])
                if got_row != exp_row:
                    raise AssertionError(f"output.weight TQ1_0 row {new_row} mismatch")

    return {
        "tensor_count": len(hdr.tensors),
        "kv_count": len(hdr.kvs),
        "data_start": hdr.data_start,
        "output_weight_type": type_name(out_new.ttype),
        "output_weight_type_id": out_new.ttype,
        "output_weight_dims": out_new.dims,
        "token_embd_dims": embd_new.dims,
        "merges": len(expected_merges),
        "specials_remapped": {k: {"old": o, "new": n} for k, (o, n) in remapped_specials.items()},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    default_input = os.path.join(repo, "models", "maple-preview-TQ1_0-head-Q4_K.gguf")
    default_keep = os.path.join(here, "keep_ids.json")

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--input", "-i", default=default_input, help="input GGUF path")
    ap.add_argument("--output", "-o", default=None, help="output GGUF path")
    ap.add_argument("--keep-ids", default=default_keep, help="keep_ids.json from prune_vocab.py")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--keep-q4k", action="store_true",
                      help="instant CPU mode: slice existing Q4_K output.weight rows")
    mode.add_argument("--tq1-head", default=None, metavar="LM_HEAD_TQ1_BIN",
                      help="replace output.weight with packed TQ1_0 head from train_head_tq1.py")
    ap.add_argument("--chunk-mib", type=int, default=64,
                    help="streaming chunk size in MiB (default 64)")
    args = ap.parse_args()

    output = args.output
    if output is None:
        stem = os.path.splitext(args.input)[0]
        suffix = ".pruned-tq1.gguf" if args.tq1_head else ".pruned-q4k.gguf"
        output = stem + suffix

    keep_doc = load_keep_ids(args.keep_ids)
    v_keep = len(keep_doc["keep_ids"])
    if v_keep % 256 != 0:
        print(f"[warn] keep vocab size {v_keep} is not a multiple of 256", file=sys.stderr)

    mode_name = "tq1" if args.tq1_head else "q4k"

    info = patch_gguf(
        input_path=args.input,
        output_path=output,
        keep_doc=keep_doc,
        mode=mode_name,
        tq1_head_path=args.tq1_head,
        chunk_mib=args.chunk_mib,
    )
    print("[result] " + json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
