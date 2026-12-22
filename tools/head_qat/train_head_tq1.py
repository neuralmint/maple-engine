#!/usr/bin/env python3
"""Head-only TQ1_0 QAT for deepgrove/maple-preview on a single H200.

* Frozen BF16 body, FP32 master weights for ``lm_head`` only.
* Exact 256-element-block ternary TQ1_0 STE quantizer matching ggml's
  ``block_tq1_0`` (54 bytes / 256 elements, fp16 scale d = fp16(amax),
  trits round-half-away(clamp(w / amax, -1, 1))).
* Exact ``pack_tq1_0()`` exporter matching
  ``third_party/llama.cpp/ggml/src/ggml-quants.c`` (``qs[48], qh[4], d``).
* Streaming dataset mix: 40% code, 35% <think> reasoning/math,
  15% English/chat, 10% Japanese/CJK + tool-call JSON.
* Pure KL divergence loss (T=1.0) over the surviving (optionally pruned)
  vocabulary, AdamW lr 1e-4 -> 1e-5 cosine, periodic eval of KL / top-1 /
  top-5 greedy agreement.
* Saves raw packed ``lm_head_tq1.bin`` ([V_keep, 2048] rows of 54-byte blocks)
  plus ``lm_head_meta.json``.

Self-test (CPU only, no GPU / network / model download):
  python3 tools/head_qat/train_head_tq1.py --self-test

Training:
  python3 tools/head_qat/train_head_tq1.py \
      --model deepgrove/maple-preview \
      --keep-ids tools/head_qat/keep_ids.json \
      --output lm_head_tq1.bin --meta lm_head_meta.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import signal
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# TQ1_0 constants (ggml block_tq1_0)
# ---------------------------------------------------------------------------

QK_K = 256
TQ1_0_QS_BYTES = 48          # (QK_K - 4 * QK_K / 64) / 5 = 48
TQ1_0_QH_BYTES = 4           # QK_K / 64 = 4
TQ1_0_BLOCK_BYTES = 54       # qs[48] + qh[4] + fp16 d[2]
TQ1_0_BITS_PER_WEIGHT = TQ1_0_BLOCK_BYTES * 8.0 / QK_K  # 1.6875
GGML_TYPE_TQ1_0 = 34


# ---------------------------------------------------------------------------
# Exact TQ1_0 quantizer / packer / dequantizer
# ---------------------------------------------------------------------------

def _fp16_le_bytes(d16: torch.Tensor) -> torch.Tensor:
    """float16 tensor [N] -> uint8 little-endian bytes [N, 2]."""
    bits = d16.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo = (bits & 0xFF).to(torch.uint8)
    hi = ((bits >> 8) & 0xFF).to(torch.uint8)
    return torch.stack([lo, hi], dim=1)


def _fp16_from_le_bytes(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """uint8 little-endian byte tensors -> float16 tensor."""
    bits = (lo.to(torch.int32) | (hi.to(torch.int32) << 8)).to(torch.int16)
    return bits.view(torch.float16)


def _quantize_trits(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, 256] float32 blocks to trits {-1,0,1} + fp16 scale.

    Mirrors ggml's quantize_row_tq1_0_ref:
      amax = max |x|            (float32)
      id   = 1 / amax           (float32, 0 if amax == 0)
      xi   = lroundf(x * id)    (half away from zero, within [-1, 1])
      d    = fp16(amax)
    Returns (trits float32 [N,256], d fp16 [N]).
    """
    amax = x.abs().amax(dim=1, keepdim=True)
    inv = torch.where(amax > 0, torch.ones_like(amax) / amax, torch.zeros_like(amax))
    v = x * inv
    trits = torch.where(
        v >= 0.5,
        torch.ones_like(v),
        torch.where(v <= -0.5, -torch.ones_like(v), torch.zeros_like(v)),
    )
    d16 = amax.squeeze(1).to(torch.float16)
    return trits, d16


def pack_tq1_0_tensor(w: torch.Tensor) -> torch.Tensor:
    """Pack float weights [..., K] (K % 256 == 0) to block_tq1_0 bytes.

    Returns a uint8 tensor shaped [*w.shape[:-1], K // 256, 54].
    Runs on CPU float32 so the reciprocal/rounding matches the C reference
    bit-for-bit.
    """
    if not torch.is_tensor(w):
        w = torch.as_tensor(w, dtype=torch.float32)
    if w.shape[-1] % QK_K != 0:
        raise ValueError(f"last dim {w.shape[-1]} is not a multiple of {QK_K}")
    rows_shape = tuple(w.shape[:-1])
    n_blocks_per_row = w.shape[-1] // QK_K
    x = w.detach().to(device="cpu", dtype=torch.float32).contiguous().reshape(-1, QK_K)
    n = x.shape[0]

    trits, d16 = _quantize_trits(x)
    xi = trits.to(torch.int32) + 1  # 0, 1, 2

    # qs[0:32]: 5 elements per byte, 32 groups of 32 elements (elements 0..159)
    w5 = torch.tensor([81, 27, 9, 3, 1], dtype=torch.int32)
    a = xi[:, :160].reshape(n, 5, 32)
    qa = (a * w5.view(1, 5, 1)).sum(dim=1)
    byte_a = ((qa * 256 + (243 - 1)) // 243).to(torch.uint8)

    # qs[32:48]: 5 elements per byte, 16 groups of 16 elements (elements 160..239)
    b = xi[:, 160:240].reshape(n, 5, 16)
    qb = (b * w5.view(1, 5, 1)).sum(dim=1)
    byte_b = ((qb * 256 + (243 - 1)) // 243).to(torch.uint8)

    # qh[0:4]: 4 elements per byte, first trit in most significant position,
    # then 5-trit base-3 value (elements 240..255, layout j + m*4).
    c = xi[:, 240:256].reshape(n, 4, 4)  # [m, j]
    w4 = torch.tensor([27, 9, 3, 1], dtype=torch.int32)
    qc = (c * w4.view(1, 4, 1)).sum(dim=1) * 3
    byte_c = ((qc * 256 + (243 - 1)) // 243).to(torch.uint8)

    qs = torch.cat([byte_a, byte_b], dim=1)          # [n, 48]
    qh = byte_c                                      # [n, 4]
    d_bytes = _fp16_le_bytes(d16)                    # [n, 2]
    blocks = torch.cat([qs, qh, d_bytes], dim=1)     # [n, 54]
    return blocks.reshape(*rows_shape, n_blocks_per_row, TQ1_0_BLOCK_BYTES)


def pack_tq1_0(w: torch.Tensor) -> bytes:
    """Pack [rows, K] float weights into raw block_tq1_0 bytes (little endian)."""
    blocks = pack_tq1_0_tensor(w).contiguous()
    return blocks.numpy().tobytes()


def dequantize_tq1_0_blocks(blocks: torch.Tensor) -> torch.Tensor:
    """Dequantize packed block_tq1_0 uint8 blocks [N, 54] -> float32 [N, 256].

    Bit-exact replica of ggml's dequantize_row_tq1_0 (including the uint8
    truncation of ``qs * pow3[n]`` / ``qh * pow3[n]`` before the 3x>>8 digit
    extraction).
    """
    if not torch.is_tensor(blocks):
        blocks = torch.as_tensor(blocks, dtype=torch.uint8)
    b = blocks.detach().to(device="cpu", dtype=torch.uint8).contiguous().reshape(-1, TQ1_0_BLOCK_BYTES)
    n = b.shape[0]
    qs = b[:, :TQ1_0_QS_BYTES].to(torch.int32)
    qh = b[:, TQ1_0_QS_BYTES:TQ1_0_QS_BYTES + TQ1_0_QH_BYTES].to(torch.int32)
    d = _fp16_from_le_bytes(
        b[:, TQ1_0_BLOCK_BYTES - 2], b[:, TQ1_0_BLOCK_BYTES - 1]
    ).to(torch.float32)

    pow3 = (1, 3, 9, 27, 81)

    # qs bytes 0..31 -> elements 0..159 (n outer, m inner)
    part_a = []
    for i in range(5):
        q = (qs[:, :32] * pow3[i]) & 0xFF
        xi = (q * 3) >> 8
        part_a.append(xi - 1)
    trits_a = torch.stack(part_a, dim=1).reshape(n, 160)

    # qs bytes 32..47 -> elements 160..239 (n outer, m inner)
    part_b = []
    for i in range(5):
        q = (qs[:, 32:48] * pow3[i]) & 0xFF
        xi = (q * 3) >> 8
        part_b.append(xi - 1)
    trits_b = torch.stack(part_b, dim=1).reshape(n, 80)

    # qh bytes 0..3 -> elements 240..255 (n outer, j inner)
    part_c = []
    for i in range(4):
        q = (qh * pow3[i]) & 0xFF
        xi = (q * 3) >> 8
        part_c.append(xi - 1)
    trits_c = torch.stack(part_c, dim=1).reshape(n, 16)

    trits = torch.cat([trits_a, trits_b, trits_c], dim=1)
    return trits.to(torch.float32) * d.unsqueeze(1)


def tq1_0_ste_quantize(w: torch.Tensor) -> torch.Tensor:
    """Straight-through TQ1_0 quantizer for training.

    Forward matches ``dequantize_row_tq1_0(pack_tq1_0(w))`` exactly (CPU);
    backward is identity w.r.t. the FP32 master weights.
    """
    if w.shape[-1] % QK_K != 0:
        raise ValueError(f"last dim {w.shape[-1]} is not a multiple of {QK_K}")
    orig_shape = w.shape
    x = w.reshape(-1, QK_K)
    trits, d16 = _quantize_trits(x)
    d = d16.to(torch.float32).unsqueeze(1)
    q = trits * d
    # Forward is exactly q; backward is identity w.r.t. x (STE).
    q_ste = q.detach() + (x - x.detach())
    return q_ste.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Scalar C-reference implementation (independent of vectorized code)
# ---------------------------------------------------------------------------

def _ref_pack_tq1_0(w: torch.Tensor) -> bytes:
    """Scalar Python transliteration of quantize_row_tq1_0_ref."""
    import numpy as np

    x = w.detach().to(torch.float32).cpu().numpy().reshape(-1, QK_K)
    out = bytearray()
    for row in x:
        amax = np.float32(0.0)
        for val in row:
            av = np.float32(abs(float(val)))
            if av > amax:
                amax = av
        d = np.float32(amax)
        inv = np.float32(1.0) / d if d != 0 else np.float32(0.0)
        xi = []
        for val in row:
            v = np.float32(val) * inv
            if v >= np.float32(0.5):
                t = 1
            elif v <= np.float32(-0.5):
                t = -1
            else:
                t = 0
            xi.append(t + 1)

        qs = bytearray(TQ1_0_QS_BYTES)
        # first loop: j += 32, 5*32 = 160 elements per chunk
        for j in range(32):
            q = 0
            for n in range(5):
                q = q * 3 + xi[j + n * 32]
            qs[j] = ((q * 256 + (243 - 1)) // 243) & 0xFF
        # second loop: j += 16, 5*16 = 80 elements (elements 160..239)
        for j in range(16):
            q = 0
            for n in range(5):
                q = q * 3 + xi[160 + j + n * 16]
            qs[32 + j] = ((q * 256 + (243 - 1)) // 243) & 0xFF
        # qh: 4 bytes, 4 elements each (elements 240..255)
        qh = bytearray(TQ1_0_QH_BYTES)
        for j in range(TQ1_0_QH_BYTES):
            q = 0
            for m in range(4):
                q = q * 3 + xi[240 + j + m * 4]
            q *= 3
            qh[j] = ((q * 256 + (243 - 1)) // 243) & 0xFF
        d16 = np.float16(d)
        out.extend(qs)
        out.extend(qh)
        out.extend(d16.astype("<f2").tobytes())
    return bytes(out)


def _ref_dequant_tq1_0(data: bytes, k: int) -> torch.Tensor:
    """Scalar Python transliteration of dequantize_row_tq1_0."""
    import numpy as np

    assert len(data) % TQ1_0_BLOCK_BYTES == 0
    nblocks = len(data) // TQ1_0_BLOCK_BYTES
    out = np.empty(nblocks * QK_K, dtype=np.float32)
    pow3 = (1, 3, 9, 27, 81)
    pos = 0
    for bi in range(nblocks):
        blk = data[bi * TQ1_0_BLOCK_BYTES:(bi + 1) * TQ1_0_BLOCK_BYTES]
        qs = blk[:48]
        qh = blk[48:52]
        d = np.frombuffer(blk[52:54], dtype="<f2")[0].astype(np.float32)
        # qs first loop: j += 32
        for j in range(0, 32, 32):
            for n in range(5):
                for m in range(32):
                    q = (qs[j + m] * pow3[n]) & 0xFF
                    xi = (q * 3) >> 8
                    out[pos] = np.float32(xi - 1) * d
                    pos += 1
        # qs second loop: j += 16 (j = 32)
        for j in range(32, 48, 16):
            for n in range(5):
                for m in range(16):
                    q = (qs[j + m] * pow3[n]) & 0xFF
                    xi = (q * 3) >> 8
                    out[pos] = np.float32(xi - 1) * d
                    pos += 1
        # qh loop
        for n in range(4):
            for j in range(4):
                q = (qh[j] * pow3[n]) & 0xFF
                xi = (q * 3) >> 8
                out[pos] = np.float32(xi - 1) * d
                pos += 1
    assert pos == nblocks * QK_K
    return torch.from_numpy(out.reshape(nblocks, QK_K))


# ---------------------------------------------------------------------------
# Atomic checkpoint helpers
# ---------------------------------------------------------------------------

def _to_cpu(obj):
    """Recursively detach tensors and move them to CPU for portable saves."""
    if torch.is_tensor(obj):
        return obj.detach().to(device="cpu").contiguous()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def atomic_torch_save(obj, path: str) -> None:
    """Atomically write a torch checkpoint: tmp -> flush/fsync -> os.replace."""
    path_abs = os.path.abspath(path)
    parent = os.path.dirname(path_abs) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = path_abs + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path_abs)
    # Best-effort directory fsync so the rename survives power loss too.
    try:
        dfd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def load_checkpoint(path: str) -> dict:
    """Load a checkpoint saved by atomic_torch_save (tensors on CPU)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older PyTorch without weights_only
        return torch.load(path, map_location="cpu")


def resolve_ckpt_dir(args) -> str:
    if getattr(args, "ckpt_dir", None):
        return os.path.abspath(os.path.expanduser(args.ckpt_dir))
    return os.path.dirname(os.path.abspath(args.output)) or "."


def resolve_resume_path(resume: Optional[str], ckpt_dir: str) -> Optional[str]:
    if resume is None:
        return None
    r = str(resume).strip()
    if r == "" or r.lower() == "auto":
        p = os.path.join(ckpt_dir, "ckpt_latest.pt")
        return p if os.path.isfile(p) else None
    if r.lower() in ("0", "false", "no", "off", "none", "never", "disable", "disabled"):
        return None
    if not os.path.isfile(r):
        raise FileNotFoundError(f"--resume checkpoint not found: {r}")
    return os.path.abspath(r)


def save_checkpoint(ckpt_path: str, *, step: int, tokens_seen: int,
                    best_kl: Optional[float], stream_samples_seen: int,
                    master: torch.Tensor, optimizer, scheduler,
                    history: List[dict], best_metrics: Dict,
                    no_improve_evals: int, keep_ids: Optional[List[int]],
                    old_vocab: int, elapsed: float, args) -> None:
    state = {
        "format": "maple-head-tq1-ckpt-v1",
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "best_kl": None if best_kl is None else float(best_kl),
        "stream_samples_seen": int(stream_samples_seen),
        "lm_head_master": _to_cpu(master),
        "optimizer": _to_cpu(optimizer.state_dict()),
        "scheduler": scheduler.state_dict(),
        "history": history[-50:],
        "best_metrics": best_metrics,
        "no_improve_evals": int(no_improve_evals),
        "vocab_keep": int(master.shape[0]),
        "hidden": int(master.shape[1]),
        "old_vocab": int(old_vocab),
        "keep_ids_sha256": _sha256_ids(keep_ids) if keep_ids is not None else None,
        "elapsed_sec": round(float(elapsed), 2),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": {
            "lr": args.lr,
            "min_lr": args.min_lr,
            "max_steps": args.max_steps,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "seed": args.seed,
        },
    }
    atomic_torch_save(state, ckpt_path)
    size_mb = os.path.getsize(os.path.abspath(ckpt_path)) / (1024.0 * 1024.0)
    print(f"[ckpt] wrote {os.path.abspath(ckpt_path)} "
          f"(step={step} tokens={tokens_seen} size={size_mb:.1f} MiB)", flush=True)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    print("TQ1_0 self-test (CPU only)")
    print(f"  block: QK_K={QK_K}, qs={TQ1_0_QS_BYTES} B, qh={TQ1_0_QH_BYTES} B, "
          f"d=2 B -> {TQ1_0_BLOCK_BYTES} B ({TQ1_0_BITS_PER_WEIGHT:.4f} bpw)")

    torch.manual_seed(0)
    tensors: List[torch.Tensor] = []
    # Random gaussian blocks at several scales
    for scale in (1e-6, 1e-2, 1.0, 10.0):
        tensors.append(torch.randn(4, 512, dtype=torch.float32) * scale)
    # All-zero and constant blocks
    tensors.append(torch.zeros(2, 256, dtype=torch.float32))
    tensors.append(torch.full((2, 256), 0.375, dtype=torch.float32))
    tensors.append(torch.full((1, 256), -2.5, dtype=torch.float32))
    # Threshold edge cases around +/-0.5 * amax
    edge = torch.zeros(1, 256, dtype=torch.float32)
    edge[0, 0] = 1.0
    edge[0, 1] = -1.0
    edge[0, 2] = 0.5
    edge[0, 3] = -0.5
    edge[0, 4] = math.nextafter(0.5, 0.0)
    edge[0, 5] = -math.nextafter(0.5, 0.0)
    edge[0, 6] = 0.49999997
    edge[0, 7] = -0.49999997
    edge[0, 8:256] = torch.linspace(-1.0, 1.0, 248)
    tensors.append(edge)
    # Random ternary-like weights + noise
    trits = torch.randint(-1, 2, (6, 768), dtype=torch.float32)
    scales = torch.rand(6, 3, 1) * 0.2 + 1e-4
    noise = torch.randn(6, 768) * 0.01
    tensors.append((trits.reshape(6, 3, 256) * scales).reshape(6, 768) + noise)

    total_blocks = 0
    for ti, w in enumerate(tensors):
        packed_vec = pack_tq1_0(w)
        packed_ref = _ref_pack_tq1_0(w)
        if packed_vec != packed_ref:
            # find first differing byte
            for i, (a, b) in enumerate(zip(packed_vec, packed_ref)):
                if a != b:
                    raise AssertionError(
                        f"tensor {ti}: packed byte {i} differs: vectorized={a} ref={b}"
                    )
            raise AssertionError(f"tensor {ti}: packed length differs "
                                 f"({len(packed_vec)} vs {len(packed_ref)})")
        nblocks = w.numel() // QK_K
        if len(packed_vec) != nblocks * TQ1_0_BLOCK_BYTES:
            raise AssertionError(f"tensor {ti}: bad packed size {len(packed_vec)}")
        total_blocks += nblocks

        blocks = torch.frombuffer(bytearray(packed_vec), dtype=torch.uint8).reshape(
            nblocks, TQ1_0_BLOCK_BYTES
        )
        deq_vec = dequantize_tq1_0_blocks(blocks).reshape(w.shape)
        deq_ref = _ref_dequant_tq1_0(packed_ref, w.shape[-1]).reshape(w.shape)
        if not torch.equal(deq_vec.view(torch.int32), deq_ref.view(torch.int32)):
            diff = (deq_vec - deq_ref).abs().max().item()
            raise AssertionError(
                f"tensor {ti}: dequant mismatch vs C reference (max abs diff {diff})"
            )
        # STE forward must equal packed dequantization bit-for-bit
        ste = tq1_0_ste_quantize(w)
        if not torch.equal(ste.view(torch.int32), deq_vec.view(torch.int32)):
            diff = (ste - deq_vec).abs().max().item()
            raise AssertionError(
                f"tensor {ti}: STE forward mismatch vs packed dequant (max abs diff {diff})"
            )
        # Recovered values must be {-d, 0, +d} per block
        vals = deq_ref.reshape(nblocks, QK_K)
        d = vals.abs().amax(dim=1, keepdim=True)
        scaled = vals / torch.where(d > 0, d, torch.ones_like(d))
        if d.max() > 0:
            rounded = torch.round(scaled)
            if not torch.allclose(scaled, rounded, atol=1e-6):
                raise AssertionError(f"tensor {ti}: dequantized values are not ternary")

    # Gradient check: STE must pass gradients straight through.
    w = torch.randn(2, 256, requires_grad=True)
    loss = tq1_0_ste_quantize(w).sum()
    loss.backward()
    if not torch.equal(w.grad, torch.ones_like(w)):
        raise AssertionError("STE gradient is not identity")

    # Packing size check for a full [V, 2048] row shape (small V stand-in).
    full = torch.randn(3, 2048, dtype=torch.float32)
    packed_full = pack_tq1_0(full)
    if len(packed_full) != 3 * (2048 // QK_K) * TQ1_0_BLOCK_BYTES:
        raise AssertionError("full-row packed size mismatch")
    if len(packed_full) != 3 * 432:
        raise AssertionError(f"expected 432 bytes/row, got {len(packed_full) // 3}")

    # Atomic checkpoint save/load round-trip (tiny CPU-only stand-in head).
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        w = torch.randn(4, 512, requires_grad=True)
        opt = torch.optim.AdamW([w], lr=1e-3, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5)
        w.sum().backward()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        ckpt_path = os.path.join(td, "ckpt_latest.pt")
        atomic_torch_save({
            "step": 7,
            "tokens_seen": 123,
            "best_kl": 0.5,
            "stream_samples_seen": 42,
            "lm_head_master": _to_cpu(w),
            "optimizer": _to_cpu(opt.state_dict()),
            "scheduler": sched.state_dict(),
        }, ckpt_path)
        if os.path.exists(ckpt_path + ".tmp"):
            raise AssertionError("atomic checkpoint left a .tmp file behind")
        ck = load_checkpoint(ckpt_path)
        if (ck["step"] != 7 or ck["tokens_seen"] != 123
                or ck["stream_samples_seen"] != 42
                or abs(ck["best_kl"] - 0.5) > 1e-9):
            raise AssertionError("checkpoint scalar fields mismatch")
        w2 = w.detach().clone().requires_grad_(True)
        opt2 = torch.optim.AdamW([w2], lr=1e-3, betas=(0.9, 0.95))
        sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 0.5)
        with torch.no_grad():
            w2.copy_(ck["lm_head_master"])
        opt2.load_state_dict(ck["optimizer"])
        sched2.load_state_dict(ck["scheduler"])
        if not torch.equal(w2, w.detach()):
            raise AssertionError("checkpoint master weights mismatch")
        if not torch.equal(opt2.state[w2]["exp_avg"], opt.state[w]["exp_avg"]):
            raise AssertionError("checkpoint optimizer state mismatch")
        if sched2.last_epoch != sched.last_epoch:
            raise AssertionError("checkpoint scheduler state mismatch")

    print(f"  PASS: {len(tensors)} tensors / {total_blocks} blocks")
    print("  PASS: pack_tq1_0 bytes == scalar C transliteration (bit-exact)")
    print("  PASS: dequantize_row_tq1_0 == scalar C transliteration (bit-exact)")
    print("  PASS: tq1_0_ste_quantize forward == packed dequant (bit-exact)")
    print("  PASS: 432 bytes per 2048-wide row (8 blocks x 54 B)")
    print("  PASS: atomic checkpoint save/load round-trip "
          "(master/optimizer/scheduler)")
    print("SELF-TEST OK")
    return 0


# ---------------------------------------------------------------------------
# Streaming dataset mixer
# ---------------------------------------------------------------------------

def _extract_message_content(m: dict) -> str:
    content = m.get("content")
    if content is None:
        content = m.get("value")
    if content is None:
        content = m.get("text")
    if content is None:
        content = ""
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(str(p.get("text", p.get("content", ""))))
            else:
                parts.append(str(p))
        content = "".join(parts)
    content = str(content)
    reasoning = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking")
    if reasoning and "<think>" not in content:
        content = f"<think>\n{reasoning}\n</think>\n\n{content}"
    return content


def render_messages(msgs: Sequence, reasoning: bool = False) -> str:
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from") or "user"
        role = {"human": "user", "gpt": "assistant", "model": "assistant"}.get(role, role)
        content = _extract_message_content(m)
        if role == "assistant" and reasoning and "<think>" not in content:
            content = f"<think>\n{content}\n</think>"
        out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(out)


def extract_text(example: dict, kind: str) -> Optional[str]:
    if not isinstance(example, dict):
        return str(example)

    # Conversation / message style datasets
    for key in ("messages", "conversations", "conversation", "dialog"):
        msgs = example.get(key)
        if isinstance(msgs, list) and msgs:
            text = render_messages(msgs, reasoning=(kind == "reasoning"))
            if text:
                return text

    # OpenThoughts / reasoning style flat fields
    if kind == "reasoning":
        q = example.get("question") or example.get("problem") or example.get("prompt")
        a = example.get("response") or example.get("solution") or example.get("answer")
        reason = (
            example.get("deepseek_reasoning")
            or example.get("reasoning")
            or example.get("thinking")
            or ""
        )
        if a is not None:
            a = str(a)
            if reason and "<think>" not in a:
                assistant = f"<think>\n{reason}\n</think>\n\n{a}"
            elif "<think>" not in a:
                assistant = f"<think>\n{a}\n</think>"
            else:
                assistant = a
            if q:
                return (
                    f"<|im_start|>user\n{q}<|im_end|>\n"
                    f"<|im_start|>assistant\n{assistant}<|im_end|>\n"
                )
            return assistant

    for key in ("text", "content", "code", "raw_content", "document", "completion"):
        val = example.get(key)
        if isinstance(val, str) and val.strip():
            return val
    # Last resort: join string values
    parts = [v for v in example.values() if isinstance(v, str) and v.strip()]
    return "\n".join(parts) if parts else None


class TextSource:
    """Cycles through a list of streaming HF dataset specs, yielding text."""

    def __init__(self, specs: List[dict], kind: str, seed: int, log=print):
        self.specs = specs
        self.kind = kind
        self.seed = seed
        self.log = log
        self.idx = 0
        self.it = None
        self.current_kind = kind

    def _open(self, spec: dict):
        from datasets import load_dataset

        kwargs = {"split": spec.get("split", "train"), "streaming": True}
        if spec.get("name"):
            kwargs["name"] = spec["name"]
        if spec.get("data_dir"):
            kwargs["data_dir"] = spec["data_dir"]
        ds = load_dataset(spec["path"], **kwargs)
        try:
            ds = ds.shuffle(seed=self.seed, buffer_size=1000)
        except Exception:
            pass
        return iter(ds)

    def __next__(self) -> str:
        failures = 0
        empties = 0
        while True:
            if self.it is None:
                spec = self.specs[self.idx % len(self.specs)]
                try:
                    self.it = self._open(spec)
                    self.current_kind = spec.get("kind", self.kind)
                    failures = 0
                except Exception as e:
                    self.log(
                        f"[data] failed to open {spec['path']} "
                        f"({spec.get('name') or spec.get('data_dir') or 'default'}): {e}"
                    )
                    self.idx += 1
                    failures += 1
                    if failures >= len(self.specs):
                        raise RuntimeError(f"all dataset specs failed for kind={self.kind}") from e
                    continue
            try:
                ex = next(self.it)
            except StopIteration:
                self.it = None
                self.idx += 1
                continue
            except Exception as e:
                self.log(f"[data] stream error: {e}")
                self.it = None
                self.idx += 1
                continue
            text = extract_text(ex, self.current_kind)
            if text and len(text.strip()) >= 32:
                return text
            empties += 1
            if empties >= 1000:
                self.it = None
                self.idx += 1
                empties = 0


TOOL_TEMPLATES = [
    (
        "get_weather",
        lambda rng: {"city": rng.choice(["Tokyo", "Osaka", "London", "Beijing", "New York"]),
                     "unit": rng.choice(["celsius", "fahrenheit"])},
        lambda a: f"What is the weather in {a['city']} in {a['unit']}?",
        lambda rng, a: {"temperature": rng.randint(5, 30), "condition": "sunny", "city": a["city"]},
    ),
    (
        "search_files",
        lambda rng: {"pattern": rng.choice(["*.py", "*.cpp", "*.md", "TODO"]),
                     "directory": rng.choice(["/src", "/home/user/project", "."])},
        lambda a: f"Find files matching {a['pattern']} under {a['directory']}.",
        lambda rng, a: {"matches": ["main.py", "utils.py"], "count": 2},
    ),
    (
        "run_python",
        lambda rng: {"code": rng.choice(["print(2 + 2)", "sum(range(10))", "len('hello')"])},
        lambda a: f"Run this Python code: {a['code']}",
        lambda rng, a: {"stdout": "4\n", "exit_code": 0},
    ),
    (
        "read_file",
        lambda rng: {"path": rng.choice(["README.md", "src/main.py", "config.json"])},
        lambda a: f"Read the file {a['path']}.",
        lambda rng, a: {"content": "example file contents", "path": a["path"]},
    ),
]


def make_tool_call_text(rng: random.Random) -> str:
    name, arg_fn, query_fn, resp_fn = rng.choice(TOOL_TEMPLATES)
    args = arg_fn(rng)
    query = query_fn(args)
    call = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    response = json.dumps(resp_fn(rng, args), ensure_ascii=False)
    return (
        "<|im_start|>system\n"
        "You are a helpful assistant with access to tools. When a tool is needed, "
        "call it using a JSON object inside <tool_call></tool_call> tags.<|im_end|>\n"
        f"<|im_start|>user\n{query}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"<think>\nI should call the {name} tool to answer the request.\n</think>\n"
        f"<tool_call>\n{call}\n</tool_call><|im_end|>\n"
        f"<|im_start|>user\n<tool_response>\n{response}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\nThe tool returned a result; I can answer now.\n</think>\n"
        "Here is the answer based on the tool response.<|im_end|>\n"
    )


class MixedStream:
    """Weighted streaming mix: 40% code, 35% reasoning, 15% EN, 10% JP/CJK+tool."""

    def __init__(self, seed: int, log=print):
        self.rng = random.Random(seed)
        self.log = log
        code_specs = [
            {"path": "OpenCoder-LLM/opc-sft-stage2", "name": "evol_instruct", "kind": "messages"},
            {"path": "OpenCoder-LLM/opc-sft-stage2", "name": "educational_instruct", "kind": "messages"},
            {"path": "OpenCoder-LLM/opc-sft-stage2", "name": "filtered_code", "kind": "messages"},
            {"path": "OpenCoder-LLM/opc-sft-stage2", "kind": "messages"},
            {"path": "bigcode/starcoderdata", "data_dir": "python", "kind": "code"},
            {"path": "bigcode/starcoderdata", "data_dir": "cpp", "kind": "code"},
            {"path": "bigcode/starcoderdata", "data_dir": "html", "kind": "code"},
        ]
        reasoning_specs = [
            {"path": "open-thoughts/OpenThoughts-114k", "kind": "reasoning"},
        ]
        english_specs = [
            {"path": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "kind": "english"},
        ]
        jp_specs = [
            {"path": "wikimedia/wikipedia", "name": "20231101.ja", "kind": "english"},
            {"path": "wikimedia/wikipedia", "name": "20231101.zh", "kind": "english"},
        ]
        self.code = TextSource(code_specs, "code", seed + 1, log)
        self.reasoning = TextSource(reasoning_specs, "reasoning", seed + 2, log)
        self.english = TextSource(english_specs, "english", seed + 3, log)
        self.ja = TextSource([jp_specs[0]], "english", seed + 4, log)
        self.zh = TextSource([jp_specs[1]], "english", seed + 5, log)
        self.weights = [0.40, 0.35, 0.15, 0.10]
        self.tool_prob = 0.10  # 10% of the JP/CJK bucket -> ~1% overall
        self.samples_seen = 0

    def _next_jp_cjk(self) -> str:
        r = self.rng.random()
        if r < self.tool_prob:
            return make_tool_call_text(self.rng)
        try:
            if r < self.tool_prob + (1 - self.tool_prob) / 2:
                return next(self.ja)
            return next(self.zh)
        except Exception:
            return make_tool_call_text(self.rng)

    def sample(self) -> str:
        self.samples_seen += 1
        r = self.rng.random()
        if r < 0.40:
            return next(self.code)
        if r < 0.75:
            return next(self.reasoning)
        if r < 0.90:
            return next(self.english)
        return self._next_jp_cjk()

    def skip(self, n: int) -> None:
        """Replay the deterministic stream for n samples to restore position."""
        total = int(n)
        for i in range(total):
            self.sample()
            if (i + 1) % 1000 == 0:
                self.log(f"[data] resumed stream: replayed {i + 1}/{total} samples")


# ---------------------------------------------------------------------------
# Tokenization / batching
# ---------------------------------------------------------------------------

EVAL_TEXTS = [
    "The quick brown fox jumps over the lazy dog. Explain why the sky is blue.",
    "def quicksort(a):\n    if len(a) <= 1: return a\n    p = a[len(a)//2]\n"
    "    return quicksort([x for x in a if x < p]) + [x for x in a if x == p] + "
    "quicksort([x for x in a if x > p])\n",
    "こんにちは世界。今日はいい天気ですね。日本語の文章を生成してください。",
    "你好世界，今天天气很好。请用中文回答这个问题。",
    "<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n"
    "<think>\n17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391.\n</think>\n391<|im_end|>\n",
    make_tool_call_text(random.Random(7)),
]


def tokenize_text(tokenizer, text: str, max_len: int) -> List[int]:
    # Trim very long documents before tokenizing (at most ~4 chars/token).
    if len(text) > max_len * 8:
        text = text[: max_len * 8]
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) > max_len:
        ids = ids[:max_len]
    return list(map(int, ids))


def build_batch(stream: MixedStream, tokenizer, batch_size: int, seq_len: int,
                pad_id: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs: List[List[int]] = []
    while len(seqs) < batch_size:
        text = stream.sample()
        ids = tokenize_text(tokenizer, text, seq_len)
        if len(ids) >= 4:
            seqs.append(ids)
    # Always right-pad to a fixed seq_len: this keeps every row the same
    # length so the frozen body can run with attention_mask=None (causal
    # attention never lets a real token see trailing pad tokens), while the
    # loss still ignores pads via attention_mask.
    max_len = seq_len
    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.int64, device=device)
    for i, s in enumerate(seqs):
        input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attention_mask[i, :len(s)] = 1
    return input_ids, attention_mask


class BatchPrefetcher:
    """Overlap CPU-side streaming/tokenization with GPU forward/backward.

    The worker advances ``MixedStream`` ahead of training, so callers must
    checkpoint the committed ``samples_seen`` returned with each consumed
    batch (not the worker's current counter).  This keeps ``--resume auto``
    deterministic even when a stop signal leaves prefetched batches unused.
    """

    def __init__(self, stream: MixedStream, tokenizer, batch_size: int,
                 seq_len: int, pad_id: int, device: torch.device,
                 prefetch_batches: int = 2) -> None:
        self.stream = stream
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.device = device
        self.q: "queue.Queue[object]" = queue.Queue(maxsize=max(1, prefetch_batches))
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="batch-prefetch", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                input_ids, attention_mask = build_batch(
                    self.stream, self.tokenizer, self.batch_size, self.seq_len,
                    self.pad_id, self.device,
                )
                item = (input_ids, attention_mask, int(self.stream.samples_seen))
                while not self._stop.is_set():
                    try:
                        self.q.put(item, timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # surface worker failures in the main thread
            try:
                self.q.put(e, timeout=0.5)
            except Exception:
                pass

    def next(self) -> Tuple[torch.Tensor, torch.Tensor, int]:
        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        return item  # type: ignore[return-value]

    def close(self) -> None:
        self._stop.set()


def build_eval_batches(tokenizer, seq_len: int, pad_id: int,
                       device: torch.device) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    batches = []
    for text in EVAL_TEXTS:
        ids = tokenize_text(tokenizer, text, seq_len)
        if len(ids) < 2:
            continue
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        batches.append((input_ids, attention_mask))
    return batches


# ---------------------------------------------------------------------------
# Model forward / loss / eval / save
# ---------------------------------------------------------------------------

def compute_logits(body, teacher_w: torch.Tensor, student_w: torch.Tensor,
                   input_ids: torch.Tensor, attention_mask: torch.Tensor):
    """Frozen body -> BF16 hidden; teacher & STE-quantized student logits."""
    with torch.no_grad():
        out = body(
            input_ids=input_ids,
            attention_mask=None if (attention_mask is None or bool(attention_mask.all())) else attention_mask,
            use_cache=False,
            return_dict=True,
        )
        h = out.last_hidden_state.to(torch.bfloat16)
        teacher_logits = F.linear(h, teacher_w).float()
    q_w = tq1_0_ste_quantize(student_w).to(torch.bfloat16)
    student_logits = F.linear(h, q_w).float()
    return student_logits, teacher_logits


def kl_and_metrics(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                   attention_mask: torch.Tensor):
    mask = attention_mask.bool()
    s = student_logits[mask]
    t = teacher_logits[mask]
    loss = F.kl_div(
        F.log_softmax(s, dim=-1),
        torch.softmax(t, dim=-1),
        reduction="batchmean",
    )
    return loss, s, t


def body_hidden(body, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Run the frozen body under no_grad and return BF16 hidden states.

    Training batches are right-padded to a fixed length, so causal attention
    guarantees real tokens never attend to trailing pads; passing
    ``attention_mask=None`` lets the attention path run on dense batches
    (and avoids the upstream fa3 padding-mask path).  ``attention_mask`` is
    still used by the caller to exclude pad tokens from the KL loss.
    """
    with torch.no_grad():
        out = body(
            input_ids=input_ids,
            attention_mask=None,
            use_cache=False,
            return_dict=True,
        )
        return out.last_hidden_state.to(torch.bfloat16)


def kl_chunked_backward(hidden: torch.Tensor, attention_mask: torch.Tensor,
                        teacher_w: torch.Tensor, q_w: torch.Tensor,
                        chunk_tokens: int, grad_scale: float) -> float:
    """Mean KL over valid tokens, accumulating gradients chunk-by-chunk.

    Splitting the LM-head/KL computation over token chunks lets the frozen
    body run with a much larger batch (amortizing the per-expert MoE loop)
    without materializing a [batch, vocab] float32 logits tensor for the
    entire batch.  ``q_w`` is quantized once per microbatch and its graph is
    retained across chunks until the final backward.
    """
    mask_flat = attention_mask.reshape(-1).bool()
    h = hidden.reshape(-1, hidden.shape[-1])[mask_flat]
    n = int(h.shape[0])
    if n <= 0:
        raise RuntimeError("empty batch: no valid tokens")
    chunk = int(chunk_tokens)
    if chunk <= 0 or chunk >= n:
        starts = [0]
    else:
        starts = list(range(0, n, chunk))
    kl_sum = 0.0
    for idx, start in enumerate(starts):
        end = min(n, start + max(chunk, 1)) if chunk > 0 else n
        hc = h[start:end]
        with torch.no_grad():
            t_logits = F.linear(hc, teacher_w).float()
        s_logits = F.linear(hc, q_w).float()
        loss_sum = F.kl_div(
            F.log_softmax(s_logits, dim=-1),
            torch.softmax(t_logits, dim=-1),
            reduction="sum",
        )
        (loss_sum * (grad_scale / float(n))).backward(
            retain_graph=(idx + 1 < len(starts))
        )
        kl_sum += float(loss_sum.item())
        del t_logits, s_logits, loss_sum
    return kl_sum / float(n)


def evaluate(body, teacher_w: torch.Tensor, master: torch.Tensor,
             eval_batches: List[Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, float]:
    total_kl_weighted = 0.0
    total_tokens = 0
    top1_hits = 0
    top5_hits = 0
    with torch.no_grad():
        for input_ids, attention_mask in eval_batches:
            s_logits, t_logits = compute_logits(
                body, teacher_w, master, input_ids, attention_mask
            )
            loss, s, t = kl_and_metrics(s_logits, t_logits, attention_mask)
            n = s.shape[0]
            total_kl_weighted += float(loss.item()) * n
            total_tokens += n
            t_arg = t.argmax(dim=-1)
            top1_hits += int((s.argmax(dim=-1) == t_arg).sum().item())
            top5 = s.topk(5, dim=-1).indices
            top5_hits += int((top5 == t_arg.unsqueeze(1)).any(dim=1).sum().item())
    n = max(1, total_tokens)
    return {
        "eval_kl": total_kl_weighted / n,
        "eval_top1": top1_hits / n,
        "eval_top5": top5_hits / n,
        "eval_tokens": total_tokens,
    }


def save_tq1_head(output_path: str, meta_path: str, master: torch.Tensor,
                  args, keep_ids: Optional[List[int]], metrics: Dict,
                  step: int, elapsed: float, history: List[dict],
                  old_vocab: int = 151936) -> None:
    rows, hidden = master.shape
    if hidden % QK_K != 0:
        raise ValueError(f"hidden size {hidden} not divisible by {QK_K}")
    blocks = pack_tq1_0_tensor(master.detach())  # [V, H/256, 54] uint8 CPU
    data = blocks.contiguous().numpy().tobytes()
    n_blocks_per_row = hidden // QK_K
    row_bytes = n_blocks_per_row * TQ1_0_BLOCK_BYTES
    expected = rows * row_bytes
    if len(data) != expected:
        raise RuntimeError(f"packed size {len(data)} != expected {expected}")

    out_abs = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    tmp = out_abs + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_abs)

    meta = {
        "format": "maple-head-tq1-v1",
        "model": args.model,
        "keep_ids_path": os.path.abspath(args.keep_ids) if args.keep_ids else None,
        "vocab_size": int(rows),
        "vocab_size_old": int(old_vocab),
        "hidden_size": int(hidden),
        "row_bytes": int(row_bytes),
        "block_size": QK_K,
        "block_bytes": TQ1_0_BLOCK_BYTES,
        "blocks_per_row": int(n_blocks_per_row),
        "bits_per_weight": TQ1_0_BITS_PER_WEIGHT,
        "ggml_type": GGML_TYPE_TQ1_0,
        "ggml_type_name": "TQ1_0",
        "tensor_name": "output.weight",
        "layout": "row-major [V_keep, hidden]; per row: hidden/256 blocks of "
                  "{qs[48], qh[4], fp16 d little-endian}",
        "total_bytes": len(data),
        "output_file": out_abs,
        "step": int(step),
        "elapsed_sec": round(float(elapsed), 2),
        "metrics": metrics,
        "history_tail": history[-20:],
        "torch_version": torch.__version__,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": {
            "lr": args.lr,
            "min_lr": args.min_lr,
            "max_steps": args.max_steps,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "head_chunk_tokens": getattr(args, "head_chunk_tokens", 0),
            "prefetch_batches": getattr(args, "prefetch_batches", 0),
            "seed": args.seed,
        },
    }
    if keep_ids is not None:
        meta["keep_ids_sha256"] = _sha256_ids(keep_ids)
    meta_abs = os.path.abspath(meta_path)
    os.makedirs(os.path.dirname(meta_abs), exist_ok=True)
    tmpm = meta_abs + ".tmp"
    with open(tmpm, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmpm, meta_abs)
    print(f"[save] wrote {out_abs} ({len(data):,} bytes, {rows} x {hidden} TQ1_0) "
          f"and {meta_abs}", flush=True)


def _sha256_ids(keep_ids: List[int]) -> str:
    import hashlib
    import struct

    h = hashlib.sha256()
    for i in keep_ids:
        h.update(struct.pack("<I", int(i)))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_training(args) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt_dir = resolve_ckpt_dir(args)
    args.ckpt_dir = ckpt_dir
    ckpt_path = os.path.join(ckpt_dir, "ckpt_latest.pt")
    os.makedirs(ckpt_dir, exist_ok=True)
    resume_path = resolve_resume_path(args.resume, ckpt_dir)
    print(f"[init] ckpt_dir={ckpt_dir} resume={resume_path or 'none'}", flush=True)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    print(f"[init] device={device} model={args.model}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if not hasattr(model, "model") or not hasattr(model, "lm_head"):
        raise RuntimeError("unexpected model structure: need model.model and model.lm_head")
    body = model.model
    head_weight = model.lm_head.weight.detach()  # [V_old, H] bf16
    old_vocab, hidden = head_weight.shape

    keep_ids: Optional[List[int]] = None
    if args.keep_ids:
        with open(args.keep_ids, "r", encoding="utf-8") as f:
            kd = json.load(f)
        keep_ids = kd["keep_ids"] if isinstance(kd, dict) else kd
        keep_ids = [int(i) for i in keep_ids]
        if len(set(keep_ids)) != len(keep_ids):
            raise ValueError("keep_ids contains duplicates")
        if max(keep_ids) >= old_vocab:
            raise ValueError(f"keep_ids max {max(keep_ids)} >= model vocab {old_vocab}")
        keep_t = torch.tensor(keep_ids, dtype=torch.long, device=device)
        teacher_w = head_weight.index_select(0, keep_t).to(torch.bfloat16).contiguous()
        print(f"[init] sliced lm_head: {old_vocab} -> {len(keep_ids)} rows "
              f"(keep_ids={args.keep_ids})", flush=True)
    else:
        teacher_w = head_weight.to(torch.bfloat16).contiguous()
        print(f"[init] full lm_head: {old_vocab} rows", flush=True)

    vocab_keep = int(teacher_w.shape[0])
    if hidden % QK_K != 0:
        raise RuntimeError(f"hidden_size {hidden} is not a multiple of {QK_K}")
    if args.keep_ids and vocab_keep % 256 != 0:
        print(f"[warn] V_keep={vocab_keep} is not a multiple of 256", flush=True)

    # FP32 master weights for lm_head only.
    master = teacher_w.float().clone().detach().requires_grad_(True)
    # Drop the frozen full head to free memory (we only call body(...)).
    model.lm_head = torch.nn.Identity()
    del head_weight

    optimizer = torch.optim.AdamW(
        [master], lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    max_steps = max(1, int(args.max_steps))
    warmup = max(0, int(args.warmup_steps))

    def lr_lambda(step_idx: int) -> float:
        if warmup > 0 and step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = min(1.0, max(0.0, (step_idx - warmup) / max(1, max_steps - warmup)))
        min_ratio = args.min_lr / args.lr if args.lr > 0 else 1.0
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Training state (restored from ckpt_latest.pt when resuming).
    step = 0
    tokens_seen = 0
    best_kl: Optional[float] = None
    best_metrics: Dict = {}
    history: List[dict] = []
    no_improve_evals = 0
    stream_samples_seen = 0

    if resume_path:
        print(f"[resume] loading checkpoint {resume_path}", flush=True)
        ck = load_checkpoint(resume_path)
        ck_vocab = int(ck.get("vocab_keep", vocab_keep))
        ck_hidden = int(ck.get("hidden", hidden))
        if ck_vocab != vocab_keep or ck_hidden != hidden:
            raise ValueError(
                f"checkpoint head shape {ck_vocab}x{ck_hidden} does not match "
                f"current {vocab_keep}x{hidden}"
            )
        ck_sha = ck.get("keep_ids_sha256")
        if ck_sha is not None and keep_ids is not None and ck_sha != _sha256_ids(keep_ids):
            raise ValueError("checkpoint keep_ids_sha256 does not match --keep-ids")
        with torch.no_grad():
            master.copy_(ck["lm_head_master"].to(device=device, dtype=torch.float32))
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        step = int(ck.get("step", 0))
        tokens_seen = int(ck.get("tokens_seen", 0))
        best_kl = ck.get("best_kl")
        if best_kl is not None:
            best_kl = float(best_kl)
        stream_samples_seen = int(ck.get("stream_samples_seen", 0))
        history = list(ck.get("history") or [])
        best_metrics = dict(ck.get("best_metrics") or {})
        no_improve_evals = int(ck.get("no_improve_evals", 0))
        del ck
        print(
            f"[resume] restored step={step} tokens_seen={tokens_seen} "
            f"best_kl={best_kl} stream_samples_seen={stream_samples_seen} "
            f"lr={scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        try:
            pad_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        except Exception:
            pad_id = None
        if pad_id is None or pad_id < 0:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 151643
    eval_batches = build_eval_batches(tokenizer, args.seq_len, int(pad_id), device)
    stream = MixedStream(args.seed, log=lambda s: print(s, flush=True))
    if stream_samples_seen > 0:
        print(f"[resume] replaying {stream_samples_seen} stream samples to restore "
              f"data position...", flush=True)
        try:
            stream.skip(stream_samples_seen)
        except Exception as e:
            print(f"[resume] warning: stream replay stopped early: {e}", flush=True)
    committed_samples = int(stream.samples_seen)
    start_tokens_seen = int(tokens_seen)
    prefetcher: Optional[BatchPrefetcher] = None

    # Signal handling: preemption (SIGTERM) or Ctrl-C (SIGINT) requests a clean
    # checkpoint + head export at the end of the current step.
    stop_requested = False

    def _handle_stop(signum, _frame):
        nonlocal stop_requested
        if not stop_requested:
            try:
                name = signal.Signals(signum).name
            except Exception:
                name = str(signum)
            print(f"[signal] {name} received; will checkpoint and exit after the "
                  f"current step", flush=True)
        stop_requested = True

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)
    prev_sigint = signal.signal(signal.SIGINT, _handle_stop)

    try:
        t_start = time.time()
        last_ckpt_mono = time.monotonic()
        running_kl = 0.0
        running_count = 0
        last_train_kl = 0.0

        print(f"[train] V_keep={vocab_keep} hidden={hidden} lr={args.lr}->{args.min_lr} "
              f"max_steps={max_steps} time_limit={args.max_minutes}min "
              f"batch_size={args.batch_size} seq_len={args.seq_len} "
              f"grad_accum={args.grad_accum} head_chunk_tokens={args.head_chunk_tokens} "
              f"prefetch_batches={args.prefetch_batches} "
              f"ckpt_every={args.ckpt_every} ckpt_seconds={args.ckpt_seconds} "
              f"early_stop_kl_delta={args.early_stop_kl_delta} "
              f"patience={args.patience}", flush=True)

        if args.prefetch_batches > 0:
            prefetcher = BatchPrefetcher(
                stream, tokenizer, args.batch_size, args.seq_len, int(pad_id),
                device, prefetch_batches=args.prefetch_batches,
            )
        optimizer.zero_grad(set_to_none=True)
        while step < max_steps:
            if stop_requested:
                print(f"[signal] stop requested before step {step + 1}; "
                      f"checkpointing and exiting", flush=True)
                break
            elapsed = time.time() - t_start
            if args.max_minutes and elapsed >= args.max_minutes * 60.0:
                print(f"[train] time limit reached at step {step}", flush=True)
                break

            accum_kl = 0.0
            for _ in range(args.grad_accum):
                if prefetcher is not None:
                    input_ids, attention_mask, batch_samples_seen = prefetcher.next()
                else:
                    input_ids, attention_mask = build_batch(
                        stream, tokenizer, args.batch_size, args.seq_len, int(pad_id), device
                    )
                    batch_samples_seen = int(stream.samples_seen)
                hidden = body_hidden(body, input_ids, attention_mask)
                q_w = tq1_0_ste_quantize(master).to(torch.bfloat16)
                batch_kl = kl_chunked_backward(
                    hidden, attention_mask, teacher_w, q_w,
                    args.head_chunk_tokens, 1.0 / args.grad_accum,
                )
                accum_kl += batch_kl
                tokens_seen += int(attention_mask.sum().item())
                committed_samples = int(batch_samples_seen)
                del hidden, q_w, input_ids, attention_mask

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([master], args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            train_kl = accum_kl / args.grad_accum
            last_train_kl = train_kl
            running_kl += train_kl
            running_count += 1
            if step % args.log_every == 0 or step == 1:
                elapsed = time.time() - t_start
                print(
                    f"[step {step}/{max_steps}] kl={train_kl:.4f} "
                    f"avg_kl={running_kl / running_count:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} "
                    f"tok/s={(tokens_seen - start_tokens_seen) / max(elapsed, 1e-6):.0f} "
                    f"samples={committed_samples} "
                    f"elapsed={elapsed:.0f}s",
                    flush=True,
                )

            if stop_requested:
                print(f"[signal] stop requested at step {step}; "
                      f"checkpointing and exporting head now", flush=True)
                break

            if step % args.eval_every == 0 or step == max_steps:
                metrics = evaluate(body, teacher_w, master, eval_batches)
                prev_best = best_kl
                if prev_best is None:
                    improved = True
                elif args.early_stop_kl_delta > 0:
                    improved = (prev_best - metrics["eval_kl"]) >= args.early_stop_kl_delta
                else:
                    improved = metrics["eval_kl"] < prev_best
                if prev_best is None or metrics["eval_kl"] < prev_best:
                    best_kl = metrics["eval_kl"]
                    best_metrics = metrics
                if improved:
                    no_improve_evals = 0
                else:
                    no_improve_evals += 1
                elapsed = time.time() - t_start
                history.append({"step": step, "train_kl": train_kl, **metrics})
                plateau = (f"best_kl={best_kl:.4f} "
                           f"plateau={no_improve_evals}/{max(1, args.patience)}")
                print(
                    f"[eval  {step}/{max_steps}] kl={metrics['eval_kl']:.4f} "
                    f"top1={metrics['eval_top1']:.4f} top5={metrics['eval_top5']:.4f} "
                    f"{plateau} tokens={metrics['eval_tokens']}",
                    flush=True,
                )
                if (args.early_stop_kl_delta > 0 and args.patience > 0
                        and no_improve_evals >= args.patience):
                    print(
                        f"[early-stop] eval KL did not improve by >= "
                        f"{args.early_stop_kl_delta} for {args.patience} evals "
                        f"(best_kl={best_kl:.4f}, "
                        f"top1={best_metrics.get('eval_top1', 0.0):.4f}); "
                        f"stopping at step {step}",
                        flush=True,
                    )
                    break

            if args.save_every > 0 and step % args.save_every == 0:
                save_tq1_head(
                    args.output, args.meta, master, args, keep_ids,
                    best_metrics, step, time.time() - t_start, history, old_vocab,
                )
                if args.save_master:
                    torch.save({"step": step, "master": master.detach().cpu().float()},
                               args.save_master)

            ckpt_due = (
                (args.ckpt_every > 0 and step % args.ckpt_every == 0)
                or (args.ckpt_seconds > 0
                    and (time.monotonic() - last_ckpt_mono) >= args.ckpt_seconds)
            )
            if ckpt_due:
                save_checkpoint(
                    ckpt_path,
                    step=step,
                    tokens_seen=tokens_seen,
                    best_kl=best_kl,
                    stream_samples_seen=committed_samples,
                    master=master,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    history=history,
                    best_metrics=best_metrics,
                    no_improve_evals=no_improve_evals,
                    keep_ids=keep_ids,
                    old_vocab=old_vocab,
                    elapsed=time.time() - t_start,
                    args=args,
                )
                last_ckpt_mono = time.monotonic()

        elapsed = time.time() - t_start
        if not best_metrics and not stop_requested:
            best_metrics = evaluate(body, teacher_w, master, eval_batches)
            if best_kl is None or best_metrics["eval_kl"] < best_kl:
                best_kl = best_metrics["eval_kl"]
            history.append({"step": step, **best_metrics})
            print(
                f"[eval  {step}/{max_steps}] kl={best_metrics['eval_kl']:.4f} "
                f"top1={best_metrics['eval_top1']:.4f} top5={best_metrics['eval_top5']:.4f}",
                flush=True,
            )
        if stop_requested or step > 0:
            save_checkpoint(
                ckpt_path,
                step=step,
                tokens_seen=tokens_seen,
                best_kl=best_kl,
                stream_samples_seen=committed_samples,
                master=master,
                optimizer=optimizer,
                scheduler=scheduler,
                history=history,
                best_metrics=best_metrics,
                no_improve_evals=no_improve_evals,
                keep_ids=keep_ids,
                old_vocab=old_vocab,
                elapsed=elapsed,
                args=args,
            )
        final_metrics = best_metrics if best_metrics else {"train_kl": last_train_kl}
        save_tq1_head(
            args.output, args.meta, master, args, keep_ids,
            final_metrics, step, elapsed, history, old_vocab,
        )
        if args.save_master:
            torch.save({"step": step, "master": master.detach().cpu().float()},
                       args.save_master)
        suffix = " (stopped by signal)" if stop_requested else ""
        print(f"[done] steps={step} elapsed={elapsed:.1f}s{suffix}", flush=True)
        return 0
    finally:
        if prefetcher is not None:
            prefetcher.close()
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--self-test", action="store_true",
                    help="run CPU-only TQ1_0 packing/dequantization self-test and exit")
    ap.add_argument("--model", default="deepgrove/maple-preview")
    ap.add_argument("--keep-ids", default=None,
                    help="keep_ids.json from prune_vocab.py (slice lm_head rows)")
    ap.add_argument("--output", default="lm_head_tq1.bin",
                    help="output raw packed block_tq1_0 file")
    ap.add_argument("--meta", default="lm_head_meta.json",
                    help="output metadata json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--head-chunk-tokens", type=int, default=4096,
                    help="token chunk size for LM-head/KL forward+backward "
                         "(0 or >= batch tokens = single chunk; default: 4096)")
    ap.add_argument("--prefetch-batches", type=int, default=2,
                    help="number of CPU-built batches to prefetch while the GPU "
                         "trains (0 disables the background prefetch thread; default: 2)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--max-minutes", type=float, default=45.0,
                    help="wall-clock training limit (0 = unlimited)")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-master", default=None,
                    help="optional path to also save FP32 master lm_head (.pt)")
    ap.add_argument("--ckpt-dir", default=None,
                    help="directory for rolling checkpoint ckpt_latest.pt "
                         "(default: directory of --output)")
    ap.add_argument("--ckpt-every", type=int, default=100,
                    help="write an atomic checkpoint every N steps "
                         "(default: 100; 0 disables)")
    ap.add_argument("--ckpt-seconds", type=float, default=120.0,
                    help="write an atomic checkpoint if this many seconds elapsed "
                         "since the last checkpoint, whichever comes first "
                         "(default: 120; 0 disables)")
    ap.add_argument("--resume", nargs="?", const="auto", default="auto",
                    help="resume from a checkpoint: 'auto' (default) restores "
                         "ckpt_latest.pt from --ckpt-dir when present; pass a path "
                         "for a specific checkpoint; 'off'/'none' disables resume")
    ap.add_argument("--early-stop-kl-delta", type=float, default=0.0,
                    help="stop early when eval KL fails to improve by at least this "
                         "much for --patience consecutive evals (default: 0 = disabled)")
    ap.add_argument("--patience", type=int, default=5,
                    help="number of non-improving evals before early stop "
                         "(used with --early-stop-kl-delta > 0; default: 5)")
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.self_test:
        return run_self_test()
    return run_training(args)


if __name__ == "__main__":
    sys.exit(main())
