"""
Token-normalized optimization (sampling) time.

Observed latencies mix the strategy's effect with GPU contention and LLM noise. Here every LLM call's latency is
replaced by a contention-free prediction from its tokens, and each run's timeline is replayed with the same
dependency structure:
  * latency model per LLM *request* and model: lat = a + b * in_tok + c * out_tok (least squares, negative
    coefficients refit without that term), fit on the `req` events of reference runs (e.g. the sequential MAB with
    one model per GPU, the lowest load we measured). Composite operators (mixture-of-agents, critique-and-refine)
    issue several sequential requests in the operator's thread; an operator call's predicted duration is its
    observed duration - its requests' observed latencies + their predicted latencies;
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
    """Operator calls (with their LLM requests attached as c['reqs']) and the sampling_done mark."""
    calls, reqs, done = [], [], {}
    with open(trace, errors="replace") as f:
        for line in f:
            e = json.loads(line)
            if e.get("ev") == "call":
                calls.append(e)
            elif e.get("ev") == "req":
                reqs.append(e)
            elif e.get("name") == "sampling_done":
                done = e
    by_thread = {}
    for r in reqs:
        by_thread.setdefault(r.get("thread"), []).append(r)
    for c in calls:
        cand = by_thread.get(c.get("thread"), [])
        c["reqs"] = [r for r in cand if r["t0"] >= c["t_start"] - 1e-3 and r["t1"] <= c["t_end"] + 1e-3]
    if done:
        # requests of the final plan execution (after sampling) are not part of the optimization
        calls = [c for c in calls if c["t_start"] <= done.get("t", float("inf"))]
    return calls, done


def _lstsq(x, y):
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    if (coef < 0).any():  # drop negative terms and refit (keeps the model monotone in tokens)
        keep = coef >= 0
        keep[0] = True
        sub, *_ = np.linalg.lstsq(x[:, keep], y, rcond=None)
        coef = np.zeros(x.shape[1])
        coef[keep] = np.clip(sub, 0, None)
    return coef


def fit(ref_dirs):
    rows = {}
    for d in ref_dirs:
        calls, _ = load_calls(os.path.join(d, "trace.jsonl"))
        for c in calls:
            for r in c["reqs"]:
                rows.setdefault(r.get("model") or "?", []).append((r.get("in_tok") or 0, r.get("out_tok") or 0, r["t1"] - r["t0"]))
    models = {}
    for k, v in rows.items():
        a = np.array(v, dtype=float)
        x = np.column_stack([np.ones(len(a)), a[:, 0] / 1e3, a[:, 1] / 1e3])
        coef = _lstsq(x, a[:, 2]) if len(a) >= 6 else np.array([a[:, 2].mean(), 0.0, 0.0])
        pred = x @ coef
        r2 = 1 - ((a[:, 2] - pred) ** 2).sum() / max(1e-9, ((a[:, 2] - a[:, 2].mean()) ** 2).sum())
        models[k] = (coef, len(a), r2)
    return models


def predict_req(models, r):
    m = models.get(r.get("model") or "?")
    if m is None:
        return None
    coef = m[0]
    return coef[0] + coef[1] * (r.get("in_tok") or 0) / 1e3 + coef[2] * (r.get("out_tok") or 0) / 1e3


def predict(models, c):
    """Predicted duration of an LLM operator call, or None (no traced requests / unknown model)."""
    if not c.get("reqs"):
        return None
    preds = [predict_req(models, r) for r in c["reqs"]]
    if any(p is None for p in preds):
        return None
    observed_reqs = sum(r["t1"] - r["t0"] for r in c["reqs"])
    return max(0.0, (c["t_end"] - c["t_start"]) - observed_reqs) + sum(preds)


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
        print(f"# {k:45s} n={n:5d} a={coef[0]:6.2f}s b={coef[1]:6.3f}s/ktok_in c={coef[2]:6.2f}s/ktok_out R2={r2:.2f}", file=sys.stderr)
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
