#!/usr/bin/env python3
"""Compare engine and llama.cpp MPLOGv1 logits dumps (§11.2).

Both tests/bench_model.cpp --dump-engine and tests/llama_ref/llama_ref_dump
write the same binary layout:
  char magic[8]="MPLOGv1\\0"; u32 version; i32 n_vocab, n_prompt, steps,
  n_rows(=steps+1), reserved[2];
  per row: i32 top5[5], i32 greedy, f32 logits[n_vocab];
  i32 greedy_seq[steps].

Reports per row: top-1 match, top-5 overlap, greedy token match, max |d|,
mean |d|, cosine similarity, ref/engine top-1 margins. Applies the §11.2
acceptance gates selected from the prompt length (or --ctx) and router
format. Near-tie top-1 flips (margin < 0.2) are always listed explicitly.

Usage:
  compare_logits.py --engine eng.bin --ref ref.bin [--router f32|f16]
                    [--ctx N] [--accept/--no-accept] [--json out.json]
Exit status: 0 if format valid and all enabled gates pass, 1 otherwise.
"""
import argparse
import json
import math
import struct
import sys

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover
    sys.stderr.write("compare_logits.py: numpy is required: %s\n" % exc)
    sys.exit(2)

MAGIC = b"MPLOGv1\x00"
HEADER_FMT = "<8sIiiiiii"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 36

# §11.2 acceptance table. greedy is a fraction (1.0 = 100%). None = report only.
# mean/max are absolute logit deltas. Short-context FP16 router has its own row.
GATES = {
    ("short", "f32"): {"min_greedy": 1.00, "max_mean": 0.05, "max_max": 0.50,
                       "note": "0-512, 6 prompts"},
    ("short", "f16"): {"min_greedy": 1.00, "max_mean": 0.10, "max_max": 1.00,
                       "note": "0-512, FP16 router"},
    ("4096", "f32"): {"min_greedy": 1.00, "max_mean": 0.05, "max_max": 0.60,
                      "note": "4096"},
    ("16384", "f32"): {"min_greedy": 0.99, "max_mean": 0.06, "max_max": 0.75,
                       "note": "16384"},
    ("32768", "f32"): {"min_greedy": 0.99, "max_mean": 0.08, "max_max": 1.00,
                       "note": "32768"},
    ("65536", "f32"): {"min_greedy": None, "max_mean": 0.10, "max_max": 1.25,
                       "note": "65536, greedy report-only (expected >=98%)"},
    ("4096", "f16"): {"min_greedy": None, "max_mean": 0.10, "max_max": 1.00,
                      "note": "4096, FP16 report-only"},
    ("16384", "f16"): {"min_greedy": None, "max_mean": 0.10, "max_max": 1.25,
                       "note": "16384, FP16 report-only"},
    ("32768", "f16"): {"min_greedy": None, "max_mean": 0.12, "max_max": 1.50,
                       "note": "32768, FP16 report-only"},
    ("65536", "f16"): {"min_greedy": None, "max_mean": 0.15, "max_max": 1.75,
                       "note": "65536, FP16 report-only"},
}


def bucket_for(prompt_len, ctx_override):
    if ctx_override is not None:
        if ctx_override <= 512:
            return "short"
        if ctx_override <= 4096:
            return "4096"
        if ctx_override <= 16384:
            return "16384"
        if ctx_override <= 32768:
            return "32768"
        return "65536"
    if prompt_len <= 512:
        return "short"
    if prompt_len <= 4096:
        return "4096"
    if prompt_len <= 16384:
        return "16384"
    if prompt_len <= 32768:
        return "32768"
    return "65536"


def read_dump(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < HEADER_SIZE:
        raise ValueError("%s: file too short for MPLOGv1 header" % path)
    (magic, version, n_vocab, n_prompt, steps, n_rows, res0,
     res1) = struct.unpack_from(HEADER_FMT, data, 0)
    if magic != MAGIC:
        raise ValueError("%s: bad magic %r (expected %r)" % (path, magic, MAGIC))
    if version != 1:
        raise ValueError("%s: unsupported version %d" % (path, version))
    if n_vocab <= 0 or steps < 0 or n_rows != steps + 1:
        raise ValueError("%s: inconsistent header vocab=%d steps=%d rows=%d" %
                         (path, n_vocab, steps, n_rows))
    row_bytes = 24 + 4 * n_vocab
    expect = HEADER_SIZE + n_rows * row_bytes + 4 * steps
    if len(data) != expect:
        raise ValueError("%s: size mismatch: got %d expected %d" %
                         (path, len(data), expect))
    meta = np.empty((n_rows, 6), dtype=np.int32)
    logits = np.empty((n_rows, n_vocab), dtype=np.float32)
    pos = HEADER_SIZE
    for r in range(n_rows):
        meta[r] = np.frombuffer(data, dtype="<i4", count=6, offset=pos)
        pos += 24
        logits[r] = np.frombuffer(data, dtype="<f4", count=n_vocab, offset=pos)
        pos += 4 * n_vocab
    if steps:
        seq = np.frombuffer(data, dtype="<i4", count=steps, offset=pos).copy()
    else:
        seq = np.zeros(0, dtype=np.int32)
    return {
        "path": path,
        "n_vocab": int(n_vocab),
        "n_prompt": int(n_prompt),
        "steps": int(steps),
        "n_rows": int(n_rows),
        "meta": meta,       # [:,0:5]=top5, [:,5]=greedy
        "logits": logits,
        "seq": seq,
    }


def argmax_low(row):
    # np.argmax returns the first occurrence of the maximum -> lowest id on ties.
    return int(np.argmax(row))


def top5(row):
    # stable sort of -row: descending logits, ties lower id first.
    idx = np.argsort(-row, kind="stable")[:5]
    return [int(i) for i in idx]


def analyze(engine, ref):
    if engine["n_vocab"] != ref["n_vocab"]:
        raise ValueError("n_vocab mismatch: engine %d vs ref %d" %
                         (engine["n_vocab"], ref["n_vocab"]))
    if engine["steps"] != ref["steps"] or engine["n_rows"] != ref["n_rows"]:
        raise ValueError("rows/steps mismatch: engine steps=%d rows=%d vs ref steps=%d rows=%d" %
                         (engine["steps"], engine["n_rows"], ref["steps"], ref["n_rows"]))
    n_rows = ref["n_rows"]
    steps = ref["steps"]
    rows = []
    format_warnings = []
    total_abs = 0.0
    total_count = 0
    max_abs_all = 0.0
    min_cos = float("inf")
    min_overlap = 5
    sum_overlap = 0.0
    row_top1_matches = 0
    seq_matches = 0
    finite_ok = True
    near_tie_flips = []
    flips = []

    for r in range(n_rows):
        e = engine["logits"][r]
        rf = ref["logits"][r]
        finite = bool(np.all(np.isfinite(e)) and np.all(np.isfinite(rf)))
        if not finite:
            finite_ok = False
        e64 = e.astype(np.float64)
        r64 = rf.astype(np.float64)
        diff = np.abs(e64 - r64)
        max_abs = float(np.max(diff)) if diff.size else 0.0
        mean_abs = float(np.mean(diff)) if diff.size else 0.0
        ne = float(np.linalg.norm(e64))
        nr = float(np.linalg.norm(r64))
        denom = ne * nr
        cos = float(np.dot(e64, r64) / denom) if denom > 0.0 else (1.0 if np.array_equal(e64, r64) else 0.0)
        top1_e = argmax_low(e)
        top1_r = argmax_low(rf)
        t5_e = top5(e)
        t5_r = top5(rf)
        top1_match = (top1_e == top1_r)
        if top1_match:
            row_top1_matches += 1
        overlap = len(set(t5_e) & set(t5_r))
        margin_ref = float(rf[t5_r[0]] - rf[t5_r[1]])
        margin_eng = float(e[t5_e[0]] - e[t5_e[1]])
        # Format sanity: stored top5/greedy must match recomputed logits.
        stored_t5 = [int(x) for x in engine["meta"][r, :5]]
        stored_g = int(engine["meta"][r, 5])
        ref_t5 = [int(x) for x in ref["meta"][r, :5]]
        ref_g = int(ref["meta"][r, 5])
        if stored_t5 != t5_e or stored_g != top1_e:
            format_warnings.append("engine row %d: stored top5/greedy disagree with logits" % r)
        if ref_t5 != t5_r or ref_g != top1_r:
            format_warnings.append("ref row %d: stored top5/greedy disagree with logits" % r)
        if not top1_match:
            flips.append({
                "row": r,
                "engine_token": top1_e,
                "ref_token": top1_r,
                "ref_margin": margin_ref,
                "engine_margin": margin_eng,
                "max_abs": max_abs,
                "mean_abs": mean_abs,
            })
            if margin_ref < 0.2 or margin_eng < 0.2:
                near_tie_flips.append(flips[-1])
        rows.append({
            "row": r,
            "top1_match": top1_match,
            "top1_engine": top1_e,
            "top1_ref": top1_r,
            "top5_overlap": overlap,
            "top5_engine": t5_e,
            "top5_ref": t5_r,
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "cosine": cos,
            "margin_ref": margin_ref,
            "margin_eng": margin_eng,
            "finite": finite,
        })
        total_abs += float(np.sum(diff))
        total_count += int(diff.size)
        max_abs_all = max(max_abs_all, max_abs)
        min_cos = min(min_cos, cos)
        min_overlap = min(min_overlap, overlap)
        sum_overlap += overlap

    # Greedy sequence agreement over generated steps (from stored seq arrays).
    ops = []
    for s in range(steps):
        se = int(engine["seq"][s])
        sr = int(ref["seq"][s])
        if se == sr:
            seq_matches += 1
        else:
            ops.append({"step": s, "engine": se, "ref": sr})
    # Cross-check stored sequence against per-row argmax.
    for s in range(steps):
        if int(engine["seq"][s]) != rows[s]["top1_engine"]:
            format_warnings.append("engine greedy_seq[%d] != row argmax" % s)
        if int(ref["seq"][s]) != rows[s]["top1_ref"]:
            format_warnings.append("ref greedy_seq[%d] != row argmax" % s)

    # First row where top-1 differs (prefix-consistent rows before it).
    first_div = None
    for r in rows:
        if not r["top1_match"]:
            first_div = r["row"]
            break

    mean_abs_all = total_abs / total_count if total_count else 0.0
    greedy_frac = (seq_matches / steps) if steps > 0 else (row_top1_matches / n_rows)
    return {
        "n_vocab": ref["n_vocab"],
        "n_prompt": ref["n_prompt"],
        "steps": steps,
        "n_rows": n_rows,
        "rows": rows,
        "format_warnings": format_warnings,
        "finite_ok": finite_ok,
        "max_abs": max_abs_all,
        "mean_abs": mean_abs_all,
        "min_cosine": min_cos,
        "min_top5_overlap": min_overlap,
        "mean_top5_overlap": sum_overlap / n_rows if n_rows else 0.0,
        "row_top1_matches": row_top1_matches,
        "seq_matches": seq_matches,
        "greedy_agreement": greedy_frac,
        "flips": flips,
        "near_tie_flips": near_tie_flips,
        "seq_mismatches": ops,
        "first_divergence_row": first_div,
    }


def evaluate_gates(res, bucket, router):
    gate = GATES.get((bucket, router), GATES[(bucket, "f32")])
    checks = []
    finite_ok = bool(res["finite_ok"])
    checks.append(("finite logits", finite_ok, "all finite"))
    if gate["min_greedy"] is not None:
        checks.append(("greedy agreement",
                       res["greedy_agreement"] + 1e-12 >= gate["min_greedy"],
                       "%.4f >= %.2f" % (res["greedy_agreement"], gate["min_greedy"])))
    else:
        checks.append(("greedy agreement (report only)", True,
                       "%.4f (expected >= 0.98)" % res["greedy_agreement"]))
    checks.append(("mean abs delta", res["mean_abs"] <= gate["max_mean"],
                   "%.6f <= %.3f" % (res["mean_abs"], gate["max_mean"])))
    checks.append(("max abs delta", res["max_abs"] <= gate["max_max"],
                   "%.6f <= %.3f" % (res["max_abs"], gate["max_max"])))
    passed = all(ok for _, ok, _ in checks)
    return gate, checks, passed


def main():
    ap = argparse.ArgumentParser(description="Compare engine vs llama.cpp MPLOGv1 dumps")
    ap.add_argument("--engine", required=True, help="bench_model --dump-engine output")
    ap.add_argument("--ref", required=True, help="llama_ref_dump output")
    ap.add_argument("--router", choices=["f32", "f16"], default="f32")
    ap.add_argument("--ctx", type=int, default=None,
                    help="acceptance context bucket override (default: prompt length)")
    ap.add_argument("--no-accept", action="store_true", help="report only, always exit 0")
    ap.add_argument("--json", default="", help="write machine-readable report JSON")
    ap.add_argument("--quiet-rows", action="store_true", help="omit per-row table")
    args = ap.parse_args()

    try:
        engine = read_dump(args.engine)
        ref = read_dump(args.ref)
        res = analyze(engine, ref)
    except Exception as exc:
        sys.stderr.write("compare_logits.py: %s\n" % exc)
        return 1

    bucket = bucket_for(res["n_prompt"], args.ctx)
    gate, checks, passed = evaluate_gates(res, bucket, args.router)

    print("compare_logits: engine=%s ref=%s" % (args.engine, args.ref))
    print("  prompt=%d tokens, steps=%d, rows=%d, vocab=%d, bucket=%s, router=%s (%s)" %
          (res["n_prompt"], res["steps"], res["n_rows"], res["n_vocab"], bucket,
           args.router, gate["note"]))
    print("  summary: top1_rows=%d/%d greedy_seq=%d/%d (%.4f) min_top5_overlap=%d "
          "mean_top5_overlap=%.3f max_abs=%.6f mean_abs=%.6f min_cosine=%.6f" %
          (res["row_top1_matches"], res["n_rows"], res["seq_matches"], res["steps"],
           res["greedy_agreement"], res["min_top5_overlap"], res["mean_top5_overlap"],
           res["max_abs"], res["mean_abs"], res["min_cosine"]))
    if res["first_divergence_row"] is not None:
        print("  first top-1 divergence at row %d (row 0 = prompt logits; rows >=1 follow "
              "teacher-forced greedy tokens)" % res["first_divergence_row"])
    print("  acceptance gates (%s, %s):" % (bucket, args.router))
    for name, ok, detail in checks:
        print("    [%s] %-32s %s" % ("PASS" if ok else "FAIL", name, detail))

    if res["near_tie_flips"]:
        print("  NEAR-TIE TOP-1 FLIPS (ref margin < 0.2, listed explicitly):")
        for f in res["near_tie_flips"]:
            print("    row=%d ref=%d engine=%d ref_margin=%.4f engine_margin=%.4f" %
                  (f["row"], f["ref_token"], f["engine_token"], f["ref_margin"],
                   f["engine_margin"]))
    if res["flips"] and not res["near_tie_flips"]:
        print("  top-1 flips (margin >= 0.2): %d" % len(res["flips"]))
    elif len(res["flips"]) > len(res["near_tie_flips"]):
        print("  other top-1 flips (margin >= 0.2): %d" %
              (len(res["flips"]) - len(res["near_tie_flips"])))
    if res["format_warnings"]:
        print("  FORMAT WARNINGS:")
        for w in res["format_warnings"][:20]:
            print("    " + w)

    if not args.quiet_rows:
        print("  per-row metrics:")
        print("    %4s %5s %5s %5s %8s %9s %9s %9s %8s %8s" %
              ("row", "top1", "t5ov", "tok", "max|d|", "mean|d|", "cosine",
               "ref_marg", "eng_marg", "tokens"))
        for r in res["rows"]:
            print("    %4d %5s %5d %5s %8.4f %9.6f %9.6f %9.4f %8.4f  %d/%d" %
                  (r["row"], "yes" if r["top1_match"] else "NO", r["top5_overlap"],
                   "yes" if r["top1_match"] else "NO", r["max_abs"], r["mean_abs"],
                   r["cosine"], r["margin_ref"], r["margin_eng"],
                   r["top1_ref"], r["top1_engine"]))
        if res["seq_mismatches"]:
            print("  greedy sequence mismatches (first 16):")
            for m in res["seq_mismatches"][:16]:
                print("    step=%d ref=%d engine=%d" % (m["step"], m["ref"], m["engine"]))

    if args.json:
        out = {
            "engine": args.engine,
            "ref": args.ref,
            "bucket": bucket,
            "router": args.router,
            "gates": gate,
            "checks": [{"name": n, "passed": bool(ok), "detail": d} for n, ok, d in checks],
            "passed": bool(passed),
            "summary": {k: res[k] for k in (
                "n_vocab", "n_prompt", "steps", "n_rows", "finite_ok", "max_abs",
                "mean_abs", "min_cosine", "min_top5_overlap", "mean_top5_overlap",
                "row_top1_matches", "seq_matches", "greedy_agreement",
                "first_divergence_row")},
            "flips": res["flips"],
            "near_tie_flips": res["near_tie_flips"],
            "format_warnings": res["format_warnings"],
            "rows": res["rows"],
        }
        try:
            with open(args.json, "w") as f:
                json.dump(out, f, indent=2)
        except OSError as exc:
            sys.stderr.write("compare_logits.py: cannot write %s: %s\n" % (args.json, exc))
            return 1

    if args.no_accept:
        return 0
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
