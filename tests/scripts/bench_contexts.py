#!/usr/bin/env python3
"""Run the §11.3 context sweep and emit bench/results_<date>.md.

For each router format (f32, f16) this script:
  1. records `nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,
     temperature.gpu,power.draw,memory.used --format=csv`,
  2. runs `bench_model --router <fmt> --steps 64 --trials 3 --warmup 10`
     which sweeps ctx {0, 4096, 16384, 32768, 65536} (prefill, 64 decode
     steps with CUDA events + wall time, peak VRAM, effective GB/s),
  3. optionally parses `bench_kernels` (or an existing log via --kernels-log)
     to add FlashAttention time per token: 6 full layers x fa_ms(n_kv_full)
     + 18 sliding layers x fa_ms(1024),
  4. emits a markdown roofline table with context, n_kv pair, bytes/token,
     measured tok/s (CUDA events and wall), bandwidth-only ceiling at 144 and
     192 GB/s, effective GB/s, % of measured copy bandwidth, FA ms/token,
     router format, peak VRAM, and prefill throughput.

Existing sweep logs can be re-rendered without a GPU with
`--f32-log <file> --f16-log <file>` (or a single `--log <file>`).

Usage:
  bench_contexts.py [--bench build/bench_model] [--kernels build/bench_kernels]
                    [--out bench/results_2026-12-22.md]
                    [--skip-kernels] [--f32-log f32.log] [--f16-log f16.log]
                    [--steps 64] [--trials 3] [--warmup 10]
                    [--contexts 0,4096,16384,32768,65536]
                    [--model path.gguf] [--max-ctx 65536]
                    [--date YYYY-MM-DD] [--dry-run]
"""
import argparse
import datetime
import os
import re
import subprocess
import sys

MIB = 1048576.0
ROOFLINE_PEAK_GBS = 192.0
ROOFLINE_REAL_GBS = 144.0
DEFAULT_CONTEXTS = [0, 4096, 16384, 32768, 65536]
NVIDIA_SMI_QUERY = (
    "name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used"
)


def run_cmd(cmd, capture=True, tee_path=None):
    print("+ " + " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None,
            text=True,
            check=False,
        )
    except OSError as exc:
        sys.stderr.write("bench_contexts.py: failed to run %s: %s\n" % (cmd[0], exc))
        return "", 127
    out = proc.stdout or ""
    if tee_path:
        try:
            with open(tee_path, "w") as f:
                f.write(out)
        except OSError as exc:
            sys.stderr.write("bench_contexts.py: cannot write %s: %s\n" % (tee_path, exc))
    return out, proc.returncode


def query_nvidia_smi():
    cmd = [
        "nvidia-smi",
        "--query-gpu=" + NVIDIA_SMI_QUERY,
        "--format=csv",
    ]
    out, rc = run_cmd(cmd)
    lines = [ln.rstrip() for ln in out.splitlines() if ln.strip()]
    return {"cmd": " ".join(cmd), "rc": rc, "lines": lines, "raw": out}


def query_nvidia_smi_no_capture_note():
    return (
        "Run with the desktop/compositor idle and no other GPU work; clocks are "
        "not locked or overclocked."
    )


def parse_kv_tokens(tokens):
    out = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                out[k.strip()] = v
    return out


def parse_bench_log(text):
    """Parse bench_model stdout lines: RESULT/VRAM/VRAM_SUMMARY + headers."""
    results = []
    vram = []
    summary = {}
    header = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# bench_model:"):
            # "# bench_model: router=f32 steps=64 trials=3 warmup=10 max_ctx=65536"
            for tok in s.split(":", 1)[1].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    header[k] = v
        elif s.startswith("# copy_baseline_gbps="):
            m = re.search(r"copy_baseline_gbps=([0-9.]+)", s)
            if m:
                header["copy_baseline_gbps"] = float(m.group(1))
        elif s.startswith("MEMORY "):
            kv = parse_kv_tokens(s.split()[1:])
            header["memory"] = kv
            if "engine_total_mib" in kv:
                header["engine_total_mib"] = kv["engine_total_mib"]
            if "copy_gbps" in kv:
                header["copy_gbps"] = kv["copy_gbps"]
        elif s.startswith("RESULT "):
            results.append(parse_kv_tokens(s.split()[1:]))
        elif s.startswith("VRAM "):
            vram.append(parse_kv_tokens(s.split()[1:]))
        elif s.startswith("VRAM_SUMMARY "):
            summary = parse_kv_tokens(s.split()[1:])
    # Merge peak VRAM per context from VRAM lines into results.
    peak_by_ctx = {int(round(v["ctx"])): v for v in vram if "ctx" in v}
    for r in results:
        ctx = int(round(r.get("ctx", 0)))
        v = peak_by_ctx.get(ctx)
        if v:
            r["free_after_prefill_mib"] = v.get("free_after_prefill_mib")
            r["free_after_decode_mib"] = v.get("free_after_decode_mib")
            r["peak_used_mib"] = v.get("peak_used_mib")
        if "peak_used_mib" not in r:
            r["peak_used_mib"] = summary.get("peak_used_mib")
    return {
        "header": header,
        "results": results,
        "vram": vram,
        "summary": summary,
    }


def parse_kernels_log(text):
    """Extract FA vec timings from bench_kernels markdown output.

    Table rows look like:
      | vec | 1 | 65536 | 1.2345 | 56.7 | 89.0 | 132120576 |
    Returns {n_kv: ms_per_call} for vec T=1 and optionally tile rows.
    """
    fa_vec = {}
    fa_tile = {}
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) < 4:
            continue
        mode = cols[0]
        if mode not in ("vec", "tile"):
            continue
        try:
            t = int(cols[1])
            n_kv = int(cols[2])
            ms = float(cols[3])
        except (ValueError, IndexError):
            continue
        if mode == "vec" and t == 1:
            fa_vec[n_kv] = ms
        else:
            fa_tile[(t, n_kv)] = ms
    return {"vec": fa_vec, "tile": fa_tile}


def nearest_fa_ms(fa_vec, n_kv):
    if not fa_vec:
        return None, None
    if n_kv in fa_vec:
        return fa_vec[n_kv], n_kv
    key = min(fa_vec, key=lambda k: (abs(k - n_kv), k))
    return fa_vec[key], key


def estimate_fa_ms_per_token(result, fa_vec):
    """FA time/token estimate from bench_kernels vec timings.

    6 full layers attend n_kv_full slots (rounded to 256); 18 sliding layers
    attend min(n_kv, 1024) slots (window 512 + 512 lookahead). Uses the
    vec T=1 kernel so compute is isolated from HBM traffic; reported as an
    estimate in the notes.
    """
    if not fa_vec:
        return None, None
    n_full = float(result.get("n_kv_full", 0))
    n_slide = float(result.get("n_kv_slide", 0))
    full_round = max(256, int((int(round(n_full)) + 255) // 256 * 256))
    slide_round = max(256, int((int(round(n_slide)) + 255) // 256 * 256))
    full_ms, full_key = nearest_fa_ms(fa_vec, full_round)
    slide_ms, slide_key = nearest_fa_ms(fa_vec, min(slide_round, 1024))
    if full_ms is None or slide_ms is None:
        return None, None
    total = 6.0 * full_ms + 18.0 * slide_ms
    used = "full@%d=%.4fms x6, slide@%d=%.4fms x18" % (
        full_key, full_ms, slide_key, slide_ms)
    return total, used


def run_sweep(binary, router, args, log_path):
    cmd = [binary, "--router", router, "--steps", str(args.steps),
           "--trials", str(args.trials), "--warmup", str(args.warmup),
           "--max-ctx", str(args.max_ctx)]
    if args.model:
        cmd += ["--model", args.model]
    if args.contexts:
        # bench_model sweeps a fixed list unless --ctx selects a single point;
        # pass each context separately when a subset is requested.
        ctxs = [int(c) for c in args.contexts.split(",") if c.strip()]
        if ctxs != DEFAULT_CONTEXTS:
            combined = []
            cmd_used = []
            for c in ctxs:
                c_cmd = cmd + ["--ctx", str(c)]
                out, rc = run_cmd(c_cmd)
                combined.append(out)
                cmd_used.append(" ".join(c_cmd))
                if rc != 0:
                    sys.stderr.write("bench_contexts.py: router=%s ctx=%d exited %d\n" %
                                     (router, c, rc))
                    return {"log": "".join(combined), "cmds": cmd_used, "rc": rc,
                            "path": log_path}
            text = "".join(combined)
            try:
                with open(log_path, "w") as f:
                    f.write(text)
            except OSError as exc:
                sys.stderr.write("bench_contexts.py: cannot write %s: %s\n" % (log_path, exc))
            return {"log": text, "cmds": cmd_used, "rc": 0, "path": log_path}
    out, rc = run_cmd(cmd)
    try:
        with open(log_path, "w") as f:
            f.write(out)
    except OSError as exc:
        sys.stderr.write("bench_contexts.py: cannot write %s: %s\n" % (log_path, exc))
    if rc != 0:
        sys.stderr.write("bench_contexts.py: router=%s exited %d\n" % (router, rc))
    return {"log": out, "cmds": [" ".join(cmd)], "rc": rc, "path": log_path}


def fmt(v, spec="%.2f", missing="-"):
    if v is None:
        return missing
    try:
        return spec % float(v)
    except (TypeError, ValueError):
        return str(v)


def render_router_table(parsed, router, fa_vec):
    header = parsed["header"]
    copy_gbps = header.get("copy_baseline_gbps") or header.get("copy_gbps")
    rows = []
    for r in parsed["results"]:
        ctx = int(round(r.get("ctx", 0)))
        n_full = r.get("n_kv_full", 0.0)
        n_slide = r.get("n_kv_slide", 0.0)
        bytes_tok_mib = r.get("bytes_tok_mib")
        tok_s = r.get("tok_s")
        tok_wall = r.get("wall_tok_s")
        ms_tok = r.get("ms_tok")
        eff_gbps = r.get("eff_gbps")
        ceil_144 = r.get("ceil_144")
        ceil_192 = r.get("ceil_192")
        if ceil_144 is None and bytes_tok_mib is not None:
            ceil_144 = bytes_tok_mib * MIB / (ROOFLINE_REAL_GBS * 1e9)
        if ceil_192 is None and bytes_tok_mib is not None:
            ceil_192 = bytes_tok_mib * MIB / (ROOFLINE_PEAK_GBS * 1e9)
        pct_copy = None
        if eff_gbps is not None and copy_gbps:
            pct_copy = 100.0 * eff_gbps / copy_gbps
        fa_ms, fa_note = estimate_fa_ms_per_token(r, fa_vec)
        rows.append({
            "ctx": ctx,
            "n_kv_full": n_full,
            "n_kv_slide": n_slide,
            "bytes_tok_mib": bytes_tok_mib,
            "tok_s": tok_s,
            "tok_s_wall": tok_wall,
            "ms_tok": ms_tok,
            "ceil_144": ceil_144,
            "ceil_192": ceil_192,
            "eff_gbps": eff_gbps,
            "pct_copy": pct_copy,
            "fa_ms": fa_ms,
            "fa_note": fa_note,
            "router": router,
            "peak_vram_mib": r.get("peak_used_mib"),
            "prefill_ms": r.get("prefill_ms"),
            "prefill_tok_s": r.get("prefill_tok_s"),
            "trials": r.get("trials"),
            "steps": r.get("steps"),
            "ms_tok_min": r.get("ms_tok_min"),
            "ms_tok_max": r.get("ms_tok_max"),
        })
    return rows


def render_report(args, gpu, router_data):
    lines = []
    lines.append("# maple-engine context sweep benchmark (%s)" % args.date)
    lines.append("")
    lines.append("Generated by `tests/scripts/bench_contexts.py` (%s)." %
                 datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    lines.append("")
    lines.append("## GPU state")
    lines.append("")
    lines.append("Query: `%s`" % gpu["cmd"])
    lines.append("")
    if gpu["lines"]:
        lines.append("```")
        for ln in gpu["lines"]:
            lines.append(ln)
        lines.append("```")
    else:
        lines.append("_nvidia-smi unavailable or failed (rc=%d)_" % gpu["rc"])
    lines.append("")
    lines.append(query_nvidia_smi_no_capture_note())
    lines.append("")
    lines.append("## Commands")
    lines.append("")
    lines.append("```")
    for router in router_data:
        for cmd in router_data[router]["cmds"]:
            lines.append(cmd)
    if router_data.get("_kernels_cmd"):
        lines.append(router_data["_kernels_cmd"])
    lines.append("```")
    lines.append("")
    lines.append("Traffic model (§6.4): per-token bytes = short-context weights "
                 "(387.047 MiB FP32 router, 363.047 MiB FP16 router) + "
                 "6 x n_kv_full x 576 B + 18 x n_kv_slide x 576 B. "
                 "1 MiB = 1.048576 MB (decimal GB/s). Roofline ceilings at 144 GB/s "
                 "(realistic) and 192 GB/s (peak).")
    lines.append("")
    lines.append("FA ms/token is estimated from `bench_kernels` vec T=1 timings "
                 "(6 full layers at n_kv_full + 18 sliding layers at 1024 slots).")
    lines.append("")

    any_fail = False
    for router in ("f32", "f16"):
        if router not in router_data:
            continue
        parsed = router_data[router]["parsed"]
        rows = router_data[router]["rows"]
        header = parsed["header"]
        summary = parsed["summary"]
        if not rows:
            lines.append("## Router %s" % router)
            lines.append("")
            lines.append("_No RESULT rows parsed._")
            lines.append("")
            continue
        copy_gbps = header.get("copy_baseline_gbps") or header.get("copy_gbps")
        lines.append("## Router `%s`" % router)
        lines.append("")
        lines.append("- copy baseline: %s GB/s (128 MiB D2D cudaMemcpy, median of 5 trials)" %
                     fmt(copy_gbps, "%.2f"))
        if header.get("engine_total_mib") is not None:
            pm = header.get("memory", {}).get("plan_match", 1)
            try:
                plan_ok = int(round(float(pm))) == 1
            except (TypeError, ValueError):
                plan_ok = False
            lines.append("- engine-owned total: %.3f MiB (cap 5120.0 MiB; plan match: %s)" %
                         (header["engine_total_mib"], "yes" if plan_ok else "NO"))
        lines.append("- steps/trial: %s; decoded tokens/trial per context: %s" %
                     (header.get("steps", args.steps),
                      ", ".join("%d:%s" % (int(r.get("ctx", 0)), int(r.get("steps", 0)))
                                for r in parsed["results"])))
        lines.append("")
        lines.append("| ctx | n_kv full/slide | bytes/tok MiB | measured tok/s (events) | "
                     "tok/s (wall) | ms/tok | ceil@144 tok/s | ceil@192 tok/s | eff GB/s | "
                     "% of copy BW | FA ms/tok | router | peak VRAM MiB | "
                     "prefill ms | prefill tok/s |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
        for r in rows:
            lines.append(
                "| %d | %.0f / %.0f | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" %
                (r["ctx"], r["n_kv_full"], r["n_kv_slide"], fmt(r["bytes_tok_mib"], "%.3f"),
                 fmt(r["tok_s"], "%.2f"), fmt(r["tok_s_wall"], "%.2f"),
                 fmt(r["ms_tok"], "%.3f"), fmt(r["ceil_144"], "%.1f"),
                 fmt(r["ceil_192"], "%.1f"), fmt(r["eff_gbps"], "%.1f"),
                 fmt(r["pct_copy"], "%.1f"), fmt(r["fa_ms"], "%.3f"),
                 r["router"], fmt(r["peak_vram_mib"], "%.1f"),
                 fmt(r["prefill_ms"], "%.2f"), fmt(r["prefill_tok_s"], "%.1f")))
        lines.append("")
        # Median / min / max across trials per context.
        lines.append("Per-context decode time (ms/token): median of %s trials, min/max across trials:" %
                     fmt(rows[0].get("trials"), "%.0f"))
        lines.append("")
        lines.append("| ctx | ms/tok median | min | max | trials | prefill tokens |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for r, raw in zip(rows, parsed["results"]):
            lines.append("| %d | %s | %s | %s | %s | %s |" %
                         (r["ctx"], fmt(r["ms_tok"], "%.4f"), fmt(r["ms_tok_min"], "%.4f"),
                          fmt(r["ms_tok_max"], "%.4f"), fmt(r["trials"], "%.0f"),
                          fmt(raw.get("prefill_tokens"), "%.0f")))
        lines.append("")
        if summary:
            ok_engine = str(summary.get("engine_ok", "1")) == "1"
            ok_peak = str(summary.get("peak_ok", "1")) == "1"
            if not ok_engine or not ok_peak:
                any_fail = True
            lines.append("VRAM summary: total_gpu=%s MiB, free_before_init=%s MiB, "
                         "free_after_init=%s MiB, final_min_free=%s MiB, peak_used=%s MiB "
                         "(cap 5276.0; peak_ok=%s), engine_total=%s MiB (cap 5120.0; engine_ok=%s)" %
                         (fmt(summary.get("total_gpu_mib"), "%.1f"),
                          fmt(summary.get("free_before_init_mib"), "%.1f"),
                          fmt(summary.get("free_after_init_mib"), "%.1f"),
                          fmt(summary.get("final_min_free_mib"), "%.1f"),
                          fmt(summary.get("peak_used_mib"), "%.1f"),
                          "yes" if ok_peak else "NO",
                          fmt(summary.get("engine_total_mib"), "%.3f"),
                          "yes" if ok_engine else "NO"))
            lines.append("")
        fa_notes = [r["fa_note"] for r in rows if r["fa_note"]]
        if fa_notes:
            lines.append("FA estimate source: " + fa_notes[0])
            lines.append("")

    # Cross-router delta (f32 = reference).
    if "f32" in router_data and "f16" in router_data:
        by_f32 = {r["ctx"]: r for r in router_data["f32"]["rows"]}
        by_f16 = {r["ctx"]: r for r in router_data["f16"]["rows"]}
        lines.append("## Router FP16 delta vs FP32")
        lines.append("")
        lines.append("| ctx | f32 tok/s | f16 tok/s | speedup | f32 bytes/tok MiB | "
                     "f16 bytes/tok MiB | traffic delta | f32 peak VRAM | f16 peak VRAM |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ctx in sorted(set(by_f32) & set(by_f16)):
            a, b = by_f32[ctx], by_f16[ctx]
            sp = None
            if a["tok_s"] and b["tok_s"]:
                sp = b["tok_s"] / a["tok_s"]
            bd = None
            if a["bytes_tok_mib"] is not None and b["bytes_tok_mib"] is not None:
                bd = b["bytes_tok_mib"] - a["bytes_tok_mib"]
            lines.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s |" %
                         (ctx, fmt(a["tok_s"], "%.2f"), fmt(b["tok_s"], "%.2f"),
                          fmt(sp, "%.3fx"), fmt(a["bytes_tok_mib"], "%.3f"),
                          fmt(b["bytes_tok_mib"], "%.3f"), fmt(bd, "%.3f"),
                          fmt(a["peak_vram_mib"], "%.1f"), fmt(b["peak_vram_mib"], "%.1f")))
        lines.append("")

    # Notes / status.
    lines.append("## Notes")
    lines.append("")
    lines.append("- Decode tokens are teacher-forced fixed token IDs; host argmax/sampling "
                 "sync is included in the wall-clock column but not the CUDA-event column.")
    lines.append("- `tok/s = 64 / elapsed_s`, `ms/token = 1000 * elapsed_s / 64`; "
                 "`effective GB/s = bytes/token / (ms/token * 1e-3) / 1e9` with "
                 "1 MiB = 1.048576 MB.")
    lines.append("- Budget gates (§11.3): `engine_total <= 5120 MiB` and "
                 "`peak_used <= 5276 MiB` at ctx 65536 Q4_0; run "
                 "`tests/scripts/check_vram.py` on the saved logs to verify line by line.")
    lines.append("- Roofline ceilings are bandwidth-only (no compute, launch, or cache "
                 "effects); compute-bound TQ1 unpack and 64k FA lower the achievable rate.")
    lines.append("")
    if any_fail:
        lines.append("**WARNING: at least one budget gate failed in the parsed logs.**")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Run/collect the §11.3 context sweep")
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    default_bench = os.path.join(root, "build", "tests", "bench_model")
    if not os.path.exists(default_bench) and os.path.exists(
            os.path.join(root, "build", "bench_model")):
        default_bench = os.path.join(root, "build", "bench_model")
    default_kernels = os.path.join(root, "build", "tests", "bench_kernels")
    if not os.path.exists(default_kernels) and os.path.exists(
            os.path.join(root, "build", "bench_kernels")):
        default_kernels = os.path.join(root, "build", "bench_kernels")
    ap.add_argument("--bench", default=default_bench,
                    help="path to bench_model binary")
    ap.add_argument("--kernels", default=default_kernels,
                    help="path to bench_kernels binary (optional)")
    ap.add_argument("--kernels-log", default="", help="existing bench_kernels log to parse")
    ap.add_argument("--skip-kernels", action="store_true",
                    help="skip FA microbenchmark timing (FA ms/tok column shows '-')")
    ap.add_argument("--out", default="",
                    help="output markdown path (default bench/results_<date>.md)")
    ap.add_argument("--log-dir", default=os.path.join(root, "bench", "logs"),
                    help="directory for raw bench_model/bench_kernels logs")
    ap.add_argument("--f32-log", default="", help="parse existing f32 bench_model log")
    ap.add_argument("--f16-log", default="", help="parse existing f16 bench_model log")
    ap.add_argument("--log", default="", help="single existing bench_model log (router from header)")
    ap.add_argument("--model", default="", help="model path passed to bench_model")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--contexts", default=",".join(str(c) for c in DEFAULT_CONTEXTS),
                    help="comma-separated context sizes")
    ap.add_argument("--date", default=datetime.date.today().isoformat())
    ap.add_argument("--dry-run", action="store_true",
                    help="print the report to stdout without running binaries")
    args = ap.parse_args()

    if not args.out:
        args.out = os.path.join(root, "bench", "results_%s.md" % args.date)
    try:
        os.makedirs(args.log_dir, exist_ok=True)
    except OSError:
        pass

    gpu = query_nvidia_smi()

    router_data = {}
    logs = {}
    if args.f32_log:
        logs["f32"] = args.f32_log
    if args.f16_log:
        logs["f16"] = args.f16_log
    if args.log:
        try:
            with open(args.log, "r", errors="replace") as f:
                txt = f.read()
        except OSError as exc:
            sys.stderr.write("bench_contexts.py: cannot read %s: %s\n" % (args.log, exc))
            return 2
        m = re.search(r"router=(f32|f16)", txt)
        router = m.group(1) if m else "f32"
        logs[router] = args.log

    for router in ("f32", "f16"):
        if router in logs:
            try:
                with open(logs[router], "r", errors="replace") as f:
                    text = f.read()
            except OSError as exc:
                sys.stderr.write("bench_contexts.py: cannot read %s: %s\n" %
                                 (logs[router], exc))
                return 2
            parsed = parse_bench_log(text)
            cmds = ["# parsed from existing log: %s" % logs[router]]
        else:
            if args.dry_run:
                continue
            if not os.path.exists(args.bench):
                sys.stderr.write(
                    "bench_contexts.py: bench_model binary not found at %s "
                    "(build with MAPLE_BUILD_TESTS=ON or pass --f32-log/--f16-log)\n" %
                    args.bench)
                return 2
            log_path = os.path.join(args.log_dir, "bench_model_%s.log" % router)
            run = run_sweep(args.bench, router, args, log_path)
            text = run["log"]
            cmds = run["cmds"]
            parsed = parse_bench_log(text)
            if run["rc"] != 0:
                sys.stderr.write("bench_contexts.py: WARNING: bench_model router=%s exited %d; "
                                 "report will show parsed rows only\n" % (router, run["rc"]))
        router_data[router] = {"cmds": cmds, "parsed": parsed}

    # FA timings from bench_kernels.
    kernels_text = ""
    if args.kernels_log:
        try:
            with open(args.kernels_log, "r", errors="replace") as f:
                kernels_text = f.read()
        except OSError as exc:
            sys.stderr.write("bench_contexts.py: cannot read %s: %s\n" %
                             (args.kernels_log, exc))
        router_data["_kernels_cmd"] = "# parsed from existing log: %s" % args.kernels_log
    elif not args.skip_kernels:
        if args.dry_run:
            pass
        elif os.path.exists(args.kernels):
            klog = os.path.join(args.log_dir, "bench_kernels.log")
            kernels_text, krc = run_cmd([args.kernels], tee_path=klog)
            router_data["_kernels_cmd"] = "%s  # log: %s" % (args.kernels, klog)
            if krc != 0:
                sys.stderr.write("bench_contexts.py: bench_kernels exited %d\n" % krc)
        else:
            sys.stderr.write("bench_contexts.py: note: %s not found; FA ms/tok omitted "
                             "(use --kernels-log or --skip-kernels)\n" % args.kernels)
    kernels = parse_kernels_log(kernels_text)
    fa_vec = kernels["vec"]

    for router in ("f32", "f16"):
        if router in router_data:
            router_data[router]["rows"] = render_router_table(
                router_data[router]["parsed"], router, fa_vec)

    if not any(r in router_data for r in ("f32", "f16")):
        sys.stderr.write("bench_contexts.py: no router data collected (nothing run; "
                         "pass logs or omit --dry-run)\n")
        return 2

    report = render_report(args, gpu, router_data)
    if args.dry_run:
        sys.stdout.write(report)
        return 0
    try:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(report)
    except OSError as exc:
        sys.stderr.write("bench_contexts.py: cannot write %s: %s\n" % (args.out, exc))
        return 2
    print("bench_contexts.py: wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
