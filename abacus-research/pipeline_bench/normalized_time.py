"""
Token-normalized optimization (sampling) time.

Observed latencies mix the strategy's effect with GPU contention and LLM noise. Here every LLM call's latency is
replaced by a contention-free prediction from its tokens, and each run's timeline is replayed with the same
dependency structure:
  * latency model per key (model, operator name): lat = a + b * in_tok + c * out_tok (least squares, nonnegative
    coefficients clipped), fit on reference runs (default: the sequential MAB with one model per GPU, i.e. the
    lowest load we measured);
  * replay: a call is released by the call that completed (and was scored) last before its submit time (the event
    that let the strategy dispatch it: the end of a barrier for the sequential MAB, a record completion for the
    pipelined one); new_submit = new_release + observed orchestration gap; new_end = new_submit + predicted latency
    (non-LLM calls keep their observed duration). The normalized time is the last new_end.

Output: JSON lines like collect.py (optimization_time = normalized time, observed_time kept), for summarize.py.

Usage: python -I normalized_time.py --ref-glob 'RAW/camp1g3-*/bundle/*/mab-s*' RAW_DIR [RAW_DIR...] > norm.jsonl
"""
from __future__ import annotations

import argparse
import bisect
import glob
import json
import os
import re
import sys

import numpy as np

QUALITY = {"cuad": "f1", "biodex": "rp@5"}


def load_calls(trace):
    calls, done = [], {}
    with open(trace, errors="replace") as f:
        for line in f:
            e = json.loads(line)
            if e.get("ev") == "call":
                calls.append(e)
            elif e.get("name") == "sampling_done":
                done = e
    return calls, done


def key(c):
    return f"{c.get('op_name')}|{c.get('model') or '?'}"


def fit(ref_dirs):
    rows = {}
    for d in ref_dirs:
        calls, _ = load_calls(os.path.join(d, "trace.jsonl"))
        for c in calls:
            if c.get("is_llm") and (c.get("in_tok") or 0) > 0:
                rows.setdefault(key(c), []).append((c["in_tok"], c.get("out_tok") or 0, c["t_end"] - c["t_start"]))
    models = {}
    for k, v in rows.items():
        a = np.array(v, dtype=float)
        x = np.column_stack([np.ones(len(a)), a[:, 0] / 1e3, a[:, 1] / 1e3])
        if len(a) >= 6:
            coef, *_ = np.linalg.lstsq(x, a[:, 2], rcond=None)
            coef = np.clip(coef, 0, None)
        else:
            coef = np.array([a[:, 2].mean(), 0.0, 0.0])
        pred = x @ coef
        r2 = 1 - ((a[:, 2] - pred) ** 2).sum() / max(1e-9, ((a[:, 2] - a[:, 2].mean()) ** 2).sum())
        models[k] = (coef, len(a), r2)
    return models


def predict(models, c):
    m = models.get(key(c))
    if m is None or not (c.get("in_tok") or 0):
        return None
    coef = m[0]
    return coef[0] + coef[1] * c["in_tok"] / 1e3 + coef[2] * (c.get("out_tok") or 0) / 1e3


def replay(calls, models):
    """Returns (normalized makespan, observed makespan, fraction of LLM calls predicted)."""
    calls = sorted(calls, key=lambda c: c["t_submit"])
    done_t = lambda c: c.get("t_scored", c["t_end"])  # noqa: E731
    by_done = sorted(range(len(calls)), key=lambda i: done_t(calls[i]))
    done_times = [done_t(calls[i]) for i in by_done]
    new_end = {}
    n_llm = n_pred = 0
    order = sorted(range(len(calls)), key=lambda i: calls[i]["t_submit"])
    for i in order:
        c = calls[i]
        j = bisect.bisect_right(done_times, c["t_submit"] + 1e-6) - 1
        trig = by_done[j] if j >= 0 else None
        if trig is not None and trig in new_end:
            release = new_end[trig] + (done_t(calls[trig]) - calls[trig]["t_end"])  # keep scoring time
            submit = release + max(0.0, c["t_submit"] - done_t(calls[trig]))
        else:
            submit = c["t_submit"]
        dur = c["t_end"] - c["t_start"]
        if c.get("is_llm"):
            n_llm += 1
            p = predict(models, c)
            if p is not None:
                dur, n_pred = p, n_pred + 1
        new_end[i] = submit + dur
    obs = max(done_t(c) for c in calls)
    return max(new_end.values()), obs, (n_pred / n_llm if n_llm else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="+")
    ap.add_argument("--ref-glob", action="append", required=True)
    ap.add_argument("--min-pred", type=float, default=0.9, help="skip runs with fewer predicted LLM calls")
    a = ap.parse_args()
    ref = [d for g in a.ref_glob for d in glob.glob(g)]
    models = fit(ref)
    for k, (coef, n, r2) in sorted(models.items()):
        print(f"# {k:60s} n={n:4d} a={coef[0]:6.2f}s b={coef[1]:6.3f}s/ktok_in c={coef[2]:6.2f}s/ktok_out R2={r2:.2f}", file=sys.stderr)
    for raw in a.raw:
        for trace in sorted(glob.glob(os.path.join(raw, "**", "trace.jsonl"), recursive=True)):
            run_dir = os.path.dirname(trace)
            name, workload = os.path.basename(run_dir), os.path.basename(os.path.dirname(run_dir))
            m = re.fullmatch(r"(.+)-s(\d+)", name)
            if workload not in QUALITY or not m:
                continue
            calls, _ = load_calls(trace)
            if not calls:
                continue
            norm, obs, frac = replay(calls, models)
            if frac < a.min_pred:
                print(f"# skip {run_dir}: {frac:.0%} of LLM calls predicted", file=sys.stderr)
                continue
            mf = glob.glob(os.path.join(run_dir, "opt-profiling-data", "*-metrics.json"))
            q = json.load(open(mf[0])).get(QUALITY[workload]) if mf else None
            job = os.path.relpath(run_dir, raw).split(os.sep)[0]
            print(json.dumps({"workload": workload, "arm": m.group(1), "seed": int(m.group(2)), "job": job,
                              "optimization_time": norm, "observed_sampling_time": obs, "quality": q,
                              "pred_frac": frac}))


if __name__ == "__main__":
    main()
