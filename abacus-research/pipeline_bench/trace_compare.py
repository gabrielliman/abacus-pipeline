"""
Per-run summary of sampling traces, to compare arms on the same workload/seed:
sampling time, LLM calls, tokens, mean/peak LLM calls in flight, mean call latency (t_end - t_start) overall and per
model, and latency per 1k input tokens (a load-sensitivity proxy: if pipelining only raises concurrency on a saturated
GPU, calls get slower and the sampling time does not drop).

Usage: python -I trace_compare.py RUN_DIR [RUN_DIR...]   (each with trace.jsonl)
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict


def summarize(path):
    calls, done = [], {}
    with open(path, errors="replace") as f:
        for line in f:
            e = json.loads(line)
            if e.get("ev") == "call" and e.get("is_llm") and e.get("phase") != "exec":
                calls.append(e)
            elif e.get("name") == "sampling_done":
                done = e
    if not calls:
        return None
    t_end = done.get("t") or max(c["t_end"] for c in calls)
    # time-weighted LLM calls in flight (started, not finished) over the sampling phase
    evs = sorted([(c["t_start"], 1) for c in calls] + [(c["t_end"], -1) for c in calls])
    cur, peak, area, last = 0, 0, 0.0, evs[0][0]
    for t, d in evs:
        area += cur * (t - last)
        cur += d
        peak = max(peak, cur)
        last = t
    span = t_end
    lat = [c["t_end"] - c["t_start"] for c in calls]
    tok = [c.get("in_tok") or 0 for c in calls]
    per_model = defaultdict(list)
    for c in calls:
        per_model[(c.get("model") or "?").split("/")[-1]].append(c["t_end"] - c["t_start"])
    return {
        "sampling_s": span, "llm_calls": len(calls), "in_tok_k": sum(tok) / 1e3,
        "out_tok_k": sum(c.get("out_tok") or 0 for c in calls) / 1e3,
        "inflight_mean": area / span if span else 0, "inflight_peak": peak,
        "lat_mean": sum(lat) / len(lat), "s_per_ktok": sum(lat) / max(1e-9, sum(tok) / 1e3),
        "per_model": {m: (len(v), sum(v) / len(v)) for m, v in sorted(per_model.items())},
        "samples_drawn": done.get("samples_drawn"), "rounds": done.get("rounds"),
    }


def main():
    print(f"{'run':28s} {'samp_s':>7s} {'calls':>5s} {'in_kt':>7s} {'out_kt':>6s} {'infl':>5s} {'peak':>4s} {'lat':>6s} {'s/ktok':>6s} {'rounds':>6s}  per-model (n, mean lat)")
    for d in sys.argv[1:]:
        s = summarize(os.path.join(d, "trace.jsonl"))
        if s is None:
            continue
        pm = " ".join(f"{m}:{n},{v:.1f}" for m, (n, v) in s["per_model"].items())
        print(f"{os.path.basename(d.rstrip('/')):28s} {s['sampling_s']:7.1f} {s['llm_calls']:5d} {s['in_tok_k']:7.1f} {s['out_tok_k']:6.1f} "
              f"{s['inflight_mean']:5.1f} {s['inflight_peak']:4d} {s['lat_mean']:6.2f} {s['s_per_ktok']:6.3f} {str(s['rounds']):>6s}  {pm}")


if __name__ == "__main__":
    main()
