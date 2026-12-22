#!/usr/bin/env python3
"""Verify the §11.3 VRAM budget from bench_model logs.

Parses the machine-readable lines emitted by tests/bench_model.cpp:
  # memory_report: total_bytes=... (.. MiB) plan_total_bytes=... match=...
  MEMORY engine_total_mib=... engine_cap_mib=5120.0 engine_ok=.. plan_match=..
  VRAM ctx=<N> free_after_prefill_mib=.. free_after_decode_mib=.. peak_used_mib=..
  VRAM_SUMMARY total_gpu_mib=.. final_min_free_mib=.. peak_used_mib=..
               engine_total_mib=.. engine_ok=.. peak_ok=..

Gates (defaults):
  * Engine-owned total <= 5120.0 MiB (5.0 GiB), equal to MemoryPlan total.
  * Peak used VRAM at ctx=65536 (Q4_0 KV, §11.3) <= 5276.0 MiB.
  * Peak recomputed from total - min_free consistent with reported value.

Usage:
  check_vram.py bench_f32.log [bench_f16.log ...] [--ctx 65536]
               [--engine-cap 5120] [--peak-cap 5276]
               [--allow-missing-ctx] [--json out.json]
Exit: 0 all checks pass, 1 failures/missing evidence, 2 no parseable data.
"""
import argparse
import json
import sys

MIB = 1048576.0


def parse_kv(parts):
    out = {}
    for tok in parts:
        if "=" in tok:
            k, v = tok.split("=", 1)
            k = k.strip()
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def parse_text(text, source):
    rec = {
        "source": source,
        "memory_reports": [],
        "memory": [],
        "vram": [],
        "vram_summary": [],
        "notes": [],
    }
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# memory_report:"):
            kv = parse_kv(s.split())
            rec["memory_reports"].append(kv)
        elif s.startswith("MEMORY "):
            rec["memory"].append(parse_kv(s.split()[1:]))
        elif s.startswith("VRAM "):
            rec["vram"].append(parse_kv(s.split()[1:]))
        elif s.startswith("VRAM_SUMMARY "):
            rec["vram_summary"].append(parse_kv(s.split()[1:]))
    return rec


def record_checks(rec, ctx, engine_cap, peak_cap, allow_missing_ctx):
    checks = []

    def add(name, ok, detail):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    have_data = bool(rec["memory_reports"] or rec["memory"] or rec["vram"] or
                     rec["vram_summary"])
    if not have_data:
        add("parseable bench_model memory/VRAM data", False, "no MEMORY/VRAM lines found")
        return checks

    # ---- MemoryReport lines -------------------------------------------------
    mr_total_bytes = None
    for i, kv in enumerate(rec["memory_reports"]):
        tag = "memory_report[%d]" % i
        if "total_bytes" in kv:
            mr_total_bytes = kv["total_bytes"]
            mib = mr_total_bytes / MIB
            add("%s total_bytes/1MiB <= %.1f" % (tag, engine_cap),
                mib <= engine_cap + 1e-6,
                "%.3f MiB" % mib)
            if "plan_total_bytes" in kv:
                add("%s matches plan_memory" % tag,
                    int(round(kv["total_bytes"])) == int(round(kv["plan_total_bytes"])),
                    "total_bytes=%d plan=%d" %
                    (int(round(kv["total_bytes"])), int(round(kv["plan_total_bytes"]))))
            comps = ["weights", "kv", "scratch", "fa_pool", "state"]
            if all(c in kv for c in comps):
                s = sum(kv[c] for c in comps)
                add("%s component sum" % tag,
                    int(round(s)) == int(round(kv["total_bytes"])),
                    "sum=%d total=%d" % (int(round(s)), int(round(kv["total_bytes"]))))
        if "match" in kv:
            add("%s plan match flag" % tag, int(round(kv["match"])) == 1,
                "match=%s" % kv["match"])
        if "engine_total_mib" in kv and "total_bytes" in kv:
            add("%s MiB conversion" % tag,
                abs(kv["engine_total_mib"] - kv["total_bytes"] / MIB) <= 0.01,
                "%.3f vs %.3f" % (kv["engine_total_mib"], kv["total_bytes"] / MIB))

    engine_totals = []
    for i, kv in enumerate(rec["memory"]):
        tag = "MEMORY[%d]" % i
        if "engine_total_mib" in kv:
            et = kv["engine_total_mib"]
            engine_totals.append(et)
            add("%s engine_total_mib <= %.1f" % (tag, engine_cap),
                et <= engine_cap + 1e-6, "%.3f MiB" % et)
            if mr_total_bytes is not None:
                add("%s matches MemoryReport total_bytes" % tag,
                    abs(et - mr_total_bytes / MIB) <= 0.01,
                    "%.3f vs %.3f MiB" % (et, mr_total_bytes / MIB))
        if "engine_ok" in kv:
            add("%s engine_ok flag" % tag, int(round(kv["engine_ok"])) == 1,
                "engine_ok=%s" % kv["engine_ok"])
        if "plan_match" in kv:
            add("%s plan_match flag" % tag, int(round(kv["plan_match"])) == 1,
                "plan_match=%s" % kv["plan_match"])
        if "free_before_mib" in kv and "free_after_init_mib" in kv:
            add("%s free decreases after init or stays equal" % tag,
                kv["free_after_init_mib"] <= kv["free_before_mib"] + 0.01,
                "before=%.1f after=%.1f" % (kv["free_before_mib"], kv["free_after_init_mib"]))

    # ---- Per-context VRAM checkpoints --------------------------------------
    ctx_records = []
    for i, kv in enumerate(rec["vram"]):
        if "ctx" not in kv:
            continue
        if int(round(kv["ctx"])) == ctx:
            ctx_records.append((i, kv))
    if not ctx_records and not allow_missing_ctx:
        add("VRAM record for ctx=%d" % ctx, False,
            "found VRAM ctx values: %s" %
            ([int(v["ctx"]) for v in rec["vram"] if "ctx" in v] or "none"))
    for i, kv in ctx_records:
        tag = "VRAM ctx=%d[%d]" % (ctx, i)
        if "peak_used_mib" in kv:
            pu = kv["peak_used_mib"]
            add("%s peak_used_mib <= %.1f" % (tag, peak_cap),
                pu <= peak_cap + 1e-6, "%.1f MiB" % pu)
            for et in engine_totals:
                add("%s peak >= engine_total - 1 MiB" % tag,
                    pu >= et - 1.0, "peak=%.1f engine=%.3f" % (pu, et))
        for fk in ("free_after_prefill_mib", "free_after_decode_mib"):
            if fk in kv:
                add("%s %s >= 0" % (tag, fk), kv[fk] >= 0.0, "%.1f" % kv[fk])

    # ---- Summary line -------------------------------------------------------
    for i, kv in enumerate(rec["vram_summary"]):
        tag = "VRAM_SUMMARY[%d]" % i
        if "engine_total_mib" in kv:
            et = kv["engine_total_mib"]
            engine_totals.append(et)
            add("%s engine_total_mib <= %.1f" % (tag, engine_cap),
                et <= engine_cap + 1e-6, "%.3f MiB" % et)
        if "peak_used_mib" in kv:
            pu = kv["peak_used_mib"]
            add("%s peak_used_mib <= %.1f" % (tag, peak_cap),
                pu <= peak_cap + 1e-6, "%.1f MiB" % pu)
            if "total_gpu_mib" in kv and "final_min_free_mib" in kv:
                recomputed = kv["total_gpu_mib"] - kv["final_min_free_mib"]
                add("%s peak = total_gpu - min_free" % tag,
                    abs(recomputed - pu) <= 0.2,
                    "recomputed=%.1f reported=%.1f" % (recomputed, pu))
                add("%s min_free <= total_gpu" % tag,
                    kv["final_min_free_mib"] <= kv["total_gpu_mib"] + 0.01,
                    "min_free=%.1f total=%.1f" %
                    (kv["final_min_free_mib"], kv["total_gpu_mib"]))
        if "engine_ok" in kv:
            add("%s engine_ok flag" % tag, int(round(kv["engine_ok"])) == 1,
                "engine_ok=%s" % kv["engine_ok"])
        if "peak_ok" in kv:
            add("%s peak_ok flag" % tag, int(round(kv["peak_ok"])) == 1,
                "peak_ok=%s" % kv["peak_ok"])
        if "free_before_init_mib" in kv and "final_min_free_mib" in kv:
            add("%s final_min_free <= free_before_init" % tag,
                kv["final_min_free_mib"] <= kv["free_before_init_mib"] + 0.01,
                "before=%.1f min_free=%.1f" %
                (kv["free_before_init_mib"], kv["final_min_free_mib"]))
    return checks


def main():
    ap = argparse.ArgumentParser(description="Check bench_model VRAM against §11.3 caps")
    ap.add_argument("logs", nargs="+", help="bench_model log path(s), '-' for stdin")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--engine-cap", type=float, default=5120.0)
    ap.add_argument("--peak-cap", type=float, default=5276.0)
    ap.add_argument("--allow-missing-ctx", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    all_checks = []
    any_data = False
    for path in args.logs:
        try:
            if path == "-":
                text = sys.stdin.read()
            else:
                with open(path, "r", errors="replace") as f:
                    text = f.read()
        except OSError as exc:
            all_checks.append({"source": path, "name": "read log",
                               "passed": False, "detail": str(exc)})
            continue
        rec = parse_text(text, path)
        if rec["memory_reports"] or rec["memory"] or rec["vram"] or rec["vram_summary"]:
            any_data = True
        checks = record_checks(rec, args.ctx, args.engine_cap, args.peak_cap,
                               args.allow_missing_ctx)
        for c in checks:
            c["source"] = path
        all_checks.extend(checks)

    if not any_data:
        sys.stderr.write("check_vram.py: no parseable bench_model MEMORY/VRAM lines in %s\n" %
                         ", ".join(args.logs))
        return 2

    failures = [c for c in all_checks if not c["passed"]]
    for c in all_checks:
        print("[%s] %s: %s -- %s" % ("PASS" if c["passed"] else "FAIL",
                                     c.get("source", "?"), c["name"], c["detail"]))
    print("check_vram: %d checks, %d failures (ctx=%d, engine_cap=%.1f MiB, peak_cap=%.1f MiB)" %
          (len(all_checks), len(failures), args.ctx, args.engine_cap, args.peak_cap))
    if args.json:
        try:
            with open(args.json, "w") as f:
                json.dump({"checks": all_checks, "failures": len(failures),
                           "ctx": args.ctx, "engine_cap_mib": args.engine_cap,
                           "peak_cap_mib": args.peak_cap}, f, indent=2)
        except OSError as exc:
            sys.stderr.write("check_vram.py: cannot write %s: %s\n" % (args.json, exc))
            return 1
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
