#!/usr/bin/env python3
"""Pure-Python GGUF inspector (no external dependencies).

Parses the GGUF header, metadata key/value table and tensor info table, then
computes per-tensor byte sizes and grouped memory breakdowns.

Usage:
  python3 inspect_gguf.py [path/to/model.gguf] [--md out.md]
"""

import argparse
import collections
import os
import re
import struct
import sys

GGUF_MAGIC = b"GGUF"

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 31: "TQ1_0", 32: "TQ2_0",
    33: "IQ4_NL_4_4", 34: "MXFP4", 35: "Q1_0",
}

# type_id -> (block_size, bytes_per_block, bits_per_weight)
GGML_TYPE_LAYOUT = {
    0: (1, 4, 32.0),          # F32
    1: (1, 2, 16.0),          # F16
    2: (32, 18, 4.5),         # Q4_0
    3: (32, 20, 5.0),         # Q4_1
    6: (32, 22, 5.5),         # Q5_0
    7: (32, 24, 6.0),         # Q5_1
    8: (32, 34, 8.5),         # Q8_0
    9: (32, 40, 10.0),        # Q8_1
    10: (256, 84, 2.625),     # Q2_K
    11: (256, 110, 3.4375),   # Q3_K
    12: (256, 144, 4.5),      # Q4_K
    13: (256, 176, 5.5),      # Q5_K
    14: (256, 210, 6.5625),   # Q6_K
    15: (256, 292, 9.125),    # Q8_K
    16: (256, 66, 2.0625),    # IQ2_XXS
    17: (256, 74, 2.3125),    # IQ2_XS
    18: (256, 98, 3.0625),    # IQ3_XXS
    19: (256, 50, 1.5625),    # IQ1_S
    20: (32, 18, 4.5),        # IQ4_NL
    21: (256, 110, 3.4375),   # IQ3_S
    22: (256, 82, 2.5625),    # IQ2_S
    23: (256, 136, 4.25),     # IQ4_XS
    24: (1, 1, 8.0),          # I8
    25: (1, 2, 16.0),         # I16
    26: (1, 4, 32.0),         # I32
    27: (1, 8, 64.0),         # I64
    28: (1, 8, 64.0),         # F64
    29: (256, 56, 1.75),      # IQ1_M
    30: (1, 2, 16.0),         # BF16
    31: (256, 54, 1.6875),    # TQ1_0  (qs[48] + qh[4] + fp16 scale[2])
    32: (256, 66, 2.0625),    # TQ2_0  (qs[64] + fp16 scale[2])
    33: (32, 18, 4.5),        # IQ4_NL_4_4
    34: (32, 17, 4.25),       # MXFP4
    35: (128, 18, 1.125),     # Q1_0
}

GGUF_VALUE_TYPES = {
    0: ("UINT8", "B"), 1: ("INT8", "b"), 2: ("UINT16", "H"), 3: ("INT16", "h"),
    4: ("UINT32", "I"), 5: ("INT32", "i"), 6: ("FLOAT32", "f"), 7: ("BOOL", "?"),
    8: ("STRING", None), 9: ("ARRAY", None), 10: ("UINT64", "Q"),
    11: ("INT64", "q"), 12: ("FLOAT64", "d"),
}


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("unexpected EOF (wanted %d got %d)" % (n, len(b)))
        return b

    def unpack(self, fmt):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(size))[0]

    def string(self):
        n = self.unpack("<Q")
        return self.read(n).decode("utf-8", errors="replace")

    def value(self, vtype):
        name, fmt = GGUF_VALUE_TYPES[vtype]
        if name == "STRING":
            return self.string()
        if name == "ARRAY":
            etype = self.unpack("<I")
            count = self.unpack("<Q")
            # Protect against insane arrays (e.g. tokenizer vocab) but keep a
            # capped preview plus length.
            if count <= 64:
                return [self.value(etype) for _ in range(count)]
            # Still must consume the bytes to stay aligned.
            vals = []
            if etype == 8:
                for i in range(count):
                    s = self.string()
                    if i < 8:
                        vals.append(s)
            elif etype == 9:
                raise NotImplementedError("nested ARRAY with count>64")
            else:
                _, efmt = GGUF_VALUE_TYPES[etype]
                raw = self.read(struct.calcsize("<" + efmt) * count)
                return {
                    "__array__": name,
                    "element_type": GGUF_VALUE_TYPES[etype][0],
                    "count": count,
                }
            return {
                "__array__": name,
                "element_type": GGUF_VALUE_TYPES[etype][0],
                "count": count,
                "preview": vals,
            }
        return self.unpack("<" + fmt)


def parse_gguf(path):
    file_size = os.path.getsize(path)
    metadata = []
    with open(path, "rb") as f:
        r = Reader(f)
        magic = r.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError("not a GGUF file (magic=%r)" % magic)
        version = r.unpack("<I")
        tensor_count = r.unpack("<Q")
        kv_count = r.unpack("<Q")
        for _ in range(kv_count):
            key = r.string()
            vtype = r.unpack("<I")
            val = r.value(vtype)
            metadata.append((key, GGUF_VALUE_TYPES[vtype][0], val))
        tensors = []
        for _ in range(tensor_count):
            name = r.string()
            n_dims = r.unpack("<I")
            dims = [r.unpack("<Q") for _ in range(n_dims)]
            ttype = r.unpack("<I")
            offset = r.unpack("<Q")
            tensors.append({
                "name": name,
                "dims": dims,
                "type_id": ttype,
                "type": GGML_TYPE_NAMES.get(ttype, "UNKNOWN_%d" % ttype),
                "offset": offset,
            })
        alignment = 32
        for k, _, v in metadata:
            if k == "general.alignment" and isinstance(v, int):
                alignment = v
        data_start = (f.tell() + alignment - 1) // alignment * alignment
        data_end = file_size
        data_size = max(0, data_end - data_start)
    return {
        "path": path,
        "file_size": file_size,
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "alignment": alignment,
        "data_start": data_start,
        "data_size": data_size,
        "metadata": metadata,
        "tensors": tensors,
    }


def tensor_nbytes(t):
    n_elem = 1
    for d in t["dims"]:
        n_elem *= d
    layout = GGML_TYPE_LAYOUT.get(t["type_id"])
    if layout is None:
        return None, n_elem, None
    block, nbytes_block, bpw = layout
    if n_elem % block != 0:
        return None, n_elem, bpw
    return n_elem // block * nbytes_block, n_elem, bpw


def classify(name):
    if name == "token_embd.weight":
        return "Token embedding (token_embd)"
    if name.startswith("output."):
        return "Output / LM head (output.*)"
    m = re.match(r"blk\.(\d+)\.(.+)", name)
    if not m:
        return "Other / global"
    rest = m.group(2)
    if rest.startswith("attn_q."):
        return "Attention Q (attn_q)"
    if rest.startswith("attn_k."):
        return "Attention K (attn_k)"
    if rest.startswith("attn_v."):
        return "Attention V (attn_v)"
    if rest.startswith("attn_output."):
        return "Attention O (attn_output)"
    if rest.startswith("attn_q_norm") or rest.startswith("attn_k_norm"):
        return "Attention QK-norms"
    if rest.startswith("attn_norm") or rest.startswith("ffn_norm") or rest.startswith("post_attention_norm") or rest.startswith("post_ffw_norm") or rest.endswith("_norm.weight"):
        return "Layer norms (attn/ffn norm)"
    if rest.startswith("ffn_gate_inp") or rest.startswith("ffn_gate_tid2eid"):
        return "MoE router (ffn_gate_inp)"
    if "exps" in rest:
        if rest.startswith("ffn_gate_exps") or "ffn_gate_exps" in rest:
            return "MoE experts - gate (ffn_gate_exps)"
        if rest.startswith("ffn_up_exps") or "ffn_up_exps" in rest:
            return "MoE experts - up (ffn_up_exps)"
        if rest.startswith("ffn_down_exps") or "ffn_down_exps" in rest:
            return "MoE experts - down (ffn_down_exps)"
        if "ffn_gate_shexp" in rest:
            return "MoE shared expert - gate"
        if "ffn_up_shexp" in rest:
            return "MoE shared expert - up"
        if "ffn_down_shexp" in rest:
            return "MoE shared expert - down"
        return "MoE experts - other"
    if rest.startswith("ffn_"):
        return "Dense FFN (ffn_*)"
    return "Other per-layer"


def fmt_mib(n):
    return "%.2f" % (n / (1024.0 * 1024.0))


def build_report(info):
    tensors = info["tensors"]
    total_bytes = 0
    counted = 0
    for t in tensors:
        nb, ne, bpw = tensor_nbytes(t)
        t["n_elem"] = ne
        t["nbytes"] = nb
        t["bpw"] = bpw
        t["group"] = classify(t["name"])
        if nb is not None:
            total_bytes += nb
            counted += 1
        else:
            total_bytes_unknown = True

    meta_by_key = collections.OrderedDict()
    for k, vt, v in info["metadata"]:
        meta_by_key[k] = (vt, v)

    def meta_get(key, default=None):
        if key in meta_by_key:
            return meta_by_key[key][1]
        return default

    lines = []
    A = lines.append
    A("# Maple-Preview GGUF Manifest")
    A("")
    A("Generated by `scripts/inspect_gguf.py` (pure Python, no external deps).")
    A("")
    A("## File")
    A("")
    A("- Path: `%s`" % os.path.relpath(info["path"]))
    A("- File size: **%d bytes** (%.3f GiB / %.2f MiB)" % (
        info["file_size"], info["file_size"] / (1024.0 ** 3),
        info["file_size"] / (1024.0 ** 2)))
    A("- GGUF version: %d" % info["version"])
    A("- Tensor count: **%d**" % info["tensor_count"])
    A("- Metadata KV count: **%d**" % info["kv_count"])
    A("- Data alignment: %d bytes" % info["alignment"])
    A("- Tensor data start offset: %d (0x%x)" % (info["data_start"], info["data_start"]))
    A("- Tensor data section size: %d bytes (%.2f MiB / %.3f GiB)" % (
        info["data_size"], info["data_size"] / (1024.0 ** 2),
        info["data_size"] / (1024.0 ** 3)))
    A("- Sum of computed tensor sizes: %d bytes (%.2f MiB / %.3f GiB)" % (
        total_bytes, total_bytes / (1024.0 ** 2), total_bytes / (1024.0 ** 3)))
    A("- Untyped/unknown-layout tensors: %d" % sum(1 for t in tensors if t["nbytes"] is None))
    A("")

    A("## Key Architecture Metadata")
    A("")
    mkeys = [
        "general.architecture", "general.name", "general.size_label",
        "general.file_type", "general.quantization_version", "general.alignment",
    ]
    for k in mkeys:
        if k in meta_by_key:
            vt, v = meta_by_key[k]
            A("- `%s` = `%s`" % (k, v))
    arch = str(meta_get("general.architecture", ""))
    if arch:
        prefix = arch + "."
        for k, (vt, v) in meta_by_key.items():
            if k.startswith(prefix):
                if isinstance(v, dict) and "__array__" in v:
                    val = "<array %s[%d]>" % (v["element_type"], v["count"])
                elif isinstance(v, list):
                    if len(v) > 12:
                        val = str(v[:12]) + " ... (%d items)" % len(v)
                    else:
                        val = str(v)
                else:
                    val = str(v)
                A("- `%s` = `%s`" % (k, val))
    A("")

    A("## Full Metadata (KV pairs)")
    A("")
    A("| Key | Type | Value |")
    A("|---|---|---|")
    for k, vt, v in info["metadata"]:
        if isinstance(v, dict) and "__array__" in v:
            s = "<array %s[%d]>" % (v["element_type"], v["count"])
        elif isinstance(v, list):
            if len(v) > 16:
                s = str(v[:8]) + " ... (%d items)" % len(v)
            else:
                s = str(v)
        else:
            s = str(v)
        s = s.replace("|", "\\|").replace("\n", " ")
        A("| `%s` | %s | `%s` |" % (k, vt, s))
    A("")

    # Group breakdown
    groups = collections.OrderedDict()
    for t in tensors:
        g = groups.setdefault(t["group"], {
            "count": 0, "bytes": 0, "types": collections.Counter(), "tensors": []
        })
        g["count"] += 1
        if t["nbytes"]:
            g["bytes"] += t["nbytes"]
        g["types"][t["type"]] += 1
        g["tensors"].append(t)

    A("## Memory Breakdown by Tensor Group")
    A("")
    A("| Group | Tensors | Dtypes | Size (MiB) | Size (GiB) | % of weights |")
    A("|---|---:|---|---:|---:|---:|")
    for gname, g in groups.items():
        dtypes = ", ".join("%s x%d" % (ty, c) for ty, c in sorted(g["types"].items()))
        pct = 100.0 * g["bytes"] / total_bytes if total_bytes else 0.0
        A("| %s | %d | %s | %s | %.3f | %.2f%% |" % (
            gname, g["count"], dtypes, fmt_mib(g["bytes"]),
            g["bytes"] / (1024.0 ** 3), pct))
    A("| **Total** | **%d** | | **%s** | **%.3f** | **100.00%%** |" % (
        len(tensors), fmt_mib(total_bytes), total_bytes / (1024.0 ** 3)))
    A("")

    # Dtype totals
    A("## Breakdown by GGML Dtype")
    A("")
    A("| Dtype | Tensors | Elements | MiB | GiB | Avg bits/weight |")
    A("|---|---:|---:|---:|---:|---:|")
    by_type = collections.OrderedDict()
    for t in tensors:
        d = by_type.setdefault(t["type"], {"count": 0, "bytes": 0, "elems": 0, "bpw": t["bpw"]})
        d["count"] += 1
        d["bytes"] += t["nbytes"] or 0
        d["elems"] += t["n_elem"]
    for ty, d in sorted(by_type.items(), key=lambda kv: -kv[1]["bytes"]):
        bpw = d["bpw"]
        A("| %s | %d | %d | %s | %.3f | %s |" % (
            ty, d["count"], d["elems"], fmt_mib(d["bytes"]),
            d["bytes"] / (1024.0 ** 3),
            ("%.4f" % bpw) if bpw is not None else "n/a"))
    A("")

    # Layer count info
    blk_ids = sorted({int(re.match(r"blk\.(\d+)\.", t["name"]).group(1))
                      for t in tensors if re.match(r"blk\.(\d+)\.", t["name"])})
    if blk_ids:
        A("## Layer Summary")
        A("")
        A("- Block indices: %d..%d (%d layers)" % (blk_ids[0], blk_ids[-1], len(blk_ids)))
        per_layer = collections.Counter()
        for t in tensors:
            m = re.match(r"blk\.\d+\.(.+)", t["name"])
            if m:
                per_layer[m.group(1)] += 1
        A("- Per-layer tensor suffixes (occurrence counts = number of layers):")
        for suffix, cnt in sorted(per_layer.items()):
            sample = next(t for t in tensors if t["name"].endswith("." + suffix) or t["name"].split(".", 2)[-1] == suffix)
            A("  - `%s`: %d occurrences, sample dims=%s, dtype=%s" % (
                suffix, cnt, sample["dims"], sample["type"]))
        A("")

    A("## Tensor Naming Convention")
    A("")
    A("- Global tensors: `token_embd.weight`, `output_norm.weight`, `output.weight` (verify actual presence below).")
    A("- Per-layer tensors: `blk.{layer_idx}.{suffix}` with layer_idx zero-padded to the width used by the file.")
    A("")

    A("## Full Tensor Manifest")
    A("")
    A("| # | Tensor Name | Dims | Dtype | Elements | Bytes | MiB | Offset |")
    A("|---:|---|---|---|---:|---:|---:|---:|")
    for i, t in enumerate(tensors):
        dims = " x ".join(str(d) for d in t["dims"])
        nb = t["nbytes"]
        A("| %d | `%s` | %s | %s | %d | %s | %s | %d |" % (
            i, t["name"], dims, t["type"], t["n_elem"],
            str(nb) if nb is not None else "UNKNOWN",
            fmt_mib(nb) if nb is not None else "UNKNOWN",
            t["offset"]))
    A("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="models/maple-preview-TQ1_0-head-Q4_K.gguf")
    ap.add_argument("--md", default=None, help="Write markdown report to this path")
    args = ap.parse_args()
    info = parse_gguf(args.path)
    report = build_report(info)
    if args.md:
        os.makedirs(os.path.dirname(os.path.abspath(args.md)), exist_ok=True)
        with open(args.md, "w") as f:
            f.write(report)
        print("wrote %s (%d bytes)" % (args.md, len(report)))
    else:
        sys.stdout.write(report)


if __name__ == "__main__":
    main()
