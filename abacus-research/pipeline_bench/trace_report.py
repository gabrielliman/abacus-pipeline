"""
Analyze a PZ_TRACE_PATH trace of sentinel (optimization) execution.

Reports (all times in seconds of the sampling phase):
  - sampling_time: first round_start -> sampling_done
  - exec/score/update time per phase type
  - tail_time: sum over exec barriers of (last call end - time when q% of the barrier's calls had finished);
    this is time spent waiting on stragglers while workers sit (partially) idle
  - mean / peak in-flight LLM calls (concurrency) and the fraction of time with in-flight < 50% of peak
  - lb_record_pipeline: lower bound with record-level pipelining inside each round (no cross-record barrier),
    i.e. sum over rounds of max over records of the chain of per-operator max call durations
  - lb_work: total LLM busy seconds / max_workers (resource bound)
  - speedup_bound = sampling_time / max(lb_record_pipeline, lb_work)
  - lb_rounds_overlapped / speedup_bound_overlapped: same, but rounds may fully overlap (unbounded staleness)

Usage: python -I trace_report.py trace.jsonl [--max-workers 32] [--q 0.5] [--json]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def report(events, max_workers: int, q: float) -> dict:
    calls = [e for e in events if e["ev"] == "call"]
    llm_calls = [c for c in calls if c.get("is_llm")]
    phases = [e for e in events if e["ev"] == "phase"]
    marks = [e for e in events if e["ev"] == "mark"]
    starts = [m["t"] for m in marks if m["name"] == "round_start"]
    done = [m["t"] for m in marks if m["name"] == "sampling_done"]
    if not starts:
        raise SystemExit("no round_start marks in trace (was tracing enabled during sentinel execution?)")
    t_begin, t_end = min(starts), (max(done) if done else max(c["t_end"] for c in calls))
    sampling_time = t_end - t_begin

    phase_time = defaultdict(float)
    for p in phases:
        phase_time[p["name"]] += p["t1"] - p["t0"]

    # tail time per exec barrier
    by_barrier = defaultdict(list)
    for c in llm_calls:
        by_barrier[(c.get("round"), c["lop"])].append(c)
    tail_time = 0.0
    for cs in by_barrier.values():
        ends = sorted(c["t_end"] for c in cs)
        idx = max(0, min(len(ends) - 1, int(q * len(ends)) - 1))
        tail_time += ends[-1] - ends[idx]

    # concurrency timeline (in-flight llm calls)
    deltas = sorted([(c["t_start"], 1) for c in llm_calls] + [(c["t_end"], -1) for c in llm_calls])
    inflight, peak, area, low_time, last_t = 0, 0, 0.0, 0.0, t_begin
    segments = []
    for t, d in deltas:
        segments.append((last_t, t, inflight))
        last_t = t
        inflight += d
        peak = max(peak, inflight)
    for a, b, n in segments:
        if b <= t_begin or a >= t_end:
            continue
        a, b = max(a, t_begin), min(b, t_end)
        area += n * (b - a)
        if n < 0.5 * peak:
            low_time += b - a
    mean_inflight = area / sampling_time if sampling_time > 0 else 0.0

    # lower bounds
    busy = sum(c["t_end"] - c["t_start"] for c in llm_calls)
    lb_work = busy / max_workers
    lop_order = []
    for c in sorted(calls, key=lambda c: c["t_start"]):
        if c["lop"] not in lop_order:
            lop_order.append(c["lop"])
    lb_pipe, lb_ssp_inf = 0.0, 0.0
    rounds = sorted({c.get("round") for c in calls if c.get("round") is not None})
    for r in rounds:
        rc = [c for c in calls if c.get("round") == r]
        # chain per record: sum over lops of the max call duration for that (record, lop)
        per = defaultdict(lambda: defaultdict(float))
        for c in rc:
            rec = c["src"]
            per[rec][c["lop"]] = max(per[rec][c["lop"]], c["t_end"] - c["t_start"])
        chains = [sum(d.values()) for d in per.values()]
        lb_pipe += max(chains) if chains else 0.0
        lb_ssp_inf = max(lb_ssp_inf, max(chains) if chains else 0.0)
    lb = max(lb_pipe, lb_work)

    pipelined = any(m["name"] == "pipelined_config" for m in marks)
    if pipelined:
        # barriers of different rounds overlap and call durations include contention, so the barrier-based
        # tail and lower-bound metrics are only meaningful for traces of the sequential MAB
        tail_time = lb_pipe = lb_ssp_inf = lb = float("nan")

    return {
        "trace_kind": "pipelined" if pipelined else "sequential",
        "n_calls": len(calls),
        "n_llm_calls": len(llm_calls),
        "rounds": len(rounds),
        "sampling_time": sampling_time,
        "phase_time": dict(phase_time),
        "tail_time": tail_time,
        "tail_frac": tail_time / sampling_time if sampling_time else float("nan"),
        "peak_inflight": peak,
        "mean_inflight": mean_inflight,
        "low_concurrency_frac": low_time / sampling_time if sampling_time else 0.0,
        "lb_record_pipeline": lb_pipe,
        "lb_work": lb_work,
        "lb_rounds_overlapped": lb_ssp_inf,
        "speedup_bound_overlapped": float("nan") if pipelined else (sampling_time / max(lb_ssp_inf, lb_work) if max(lb_ssp_inf, lb_work) > 0 else float("nan")),
        "speedup_bound": sampling_time / lb if lb > 0 else float("nan"),
        "lop_order": lop_order,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--max-workers", type=int, default=32)
    ap.add_argument("--q", type=float, default=0.5, help="quantile of calls finished defining the start of the tail")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = report(load(a.trace), a.max_workers, a.q)
    if a.json:
        print(json.dumps(r))
        return
    for k, v in r.items():
        print(f"{k:22s} {v:.3f}" if isinstance(v, float) else f"{k:22s} {v}")


if __name__ == "__main__":
    main()
