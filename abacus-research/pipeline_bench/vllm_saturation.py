"""
Saturation curve of locally served vLLM models: latency and throughput vs. concurrency.

For each model and each concurrency level c, keeps exactly c requests in flight for `--duration` seconds (closed
loop) with prompts of ~`--in-tokens` tokens and `max_tokens=--out-tokens` (ignore_eos so output length is fixed),
and records per-request latency, time-to-first-token is not measured (non-streaming, as palimpzest calls are).

Optionally runs all models *at the same time* (`--concurrent-models`), which is the relevant regime when several
models share one GPU.

Output: one JSON line per request in --out, plus a summary table on stdout.
Usage: python -I vllm_saturation.py --models id=url,id=url --levels 1,2,4,8,16,32,64 --out sat.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time

import requests


def one_request(api_base: str, model: str, prompt: str, out_tokens: int, timeout: float) -> tuple[float, dict]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": out_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
    }
    t0 = time.perf_counter()
    r = requests.post(f"{api_base}/chat/completions", json=body, timeout=timeout)
    dt = time.perf_counter() - t0
    r.raise_for_status()
    return dt, r.json().get("usage", {})


def run_level(api_base, model, level, duration, prompt, out_tokens, timeout, sink, tag):
    stop = time.perf_counter() + duration
    lock = threading.Lock()

    def worker():
        while time.perf_counter() < stop:
            t_start = time.time()
            try:
                dt, usage = one_request(api_base, model, prompt, out_tokens, timeout)
                rec = {"ok": True, "lat": dt, "in_tok": usage.get("prompt_tokens"), "out_tok": usage.get("completion_tokens")}
            except Exception as e:  # keep going; record failures
                rec = {"ok": False, "err": str(e)[:200], "lat": None}
            rec.update({"model": model, "level": level, "t_start": t_start, "tag": tag})
            with lock:
                sink.append(rec)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(level)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def summarize(recs, duration):
    ok = [r for r in recs if r["ok"]]
    lats = sorted(r["lat"] for r in ok)
    if not lats:
        return {"n": 0, "fail": len(recs)}
    q = lambda p: lats[min(len(lats) - 1, int(p * len(lats)))]  # noqa: E731
    out_tok = sum(r["out_tok"] or 0 for r in ok)
    return {"n": len(ok), "fail": len(recs) - len(ok), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99),
            "mean": statistics.mean(lats), "req_s": len(ok) / duration, "out_tok_s": out_tok / duration}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma-separated <served model name>=<api_base>")
    ap.add_argument("--levels", default="1,2,4,8,16,32,64")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--in-tokens", type=int, default=1500)
    ap.add_argument("--out-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--concurrent-models", action="store_true", help="drive all models at the same time per level")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    models = [m.split("=", 1) for m in a.models.split(",") if m.strip()]
    levels = [int(x) for x in a.levels.split(",")]
    # ~4 chars per token of plain English-like filler
    prompt = ("Summarize the following text in detail. " + "The quick brown fox jumps over the lazy dog. " * (a.in_tokens // 10))[: a.in_tokens * 4]

    with open(a.out, "a") as fout:
        print(f"{'model':45s} {'lvl':>4s} {'n':>5s} {'p50':>7s} {'p90':>7s} {'p99':>7s} {'req/s':>7s} {'otok/s':>8s}")
        for level in levels:
            groups = [models] if a.concurrent_models else [[m] for m in models]
            for group in groups:
                sinks = {name: [] for name, _ in group}
                tag = "concurrent" if a.concurrent_models else "isolated"
                threads = [threading.Thread(target=run_level, args=(base, name, level, a.duration, prompt, a.out_tokens, a.timeout, sinks[name], tag))
                           for name, base in group]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                for name, recs in sinks.items():
                    for r in recs:
                        fout.write(json.dumps(r) + "\n")
                    s = summarize(recs, a.duration)
                    if s.get("n"):
                        print(f"{name[-45:]:45s} {level:4d} {s['n']:5d} {s['p50']:7.2f} {s['p90']:7.2f} {s['p99']:7.2f} {s['req_s']:7.2f} {s['out_tok_s']:8.0f}", flush=True)
                    else:
                        print(f"{name[-45:]:45s} {level:4d} all {s['fail']} requests failed", flush=True)


if __name__ == "__main__":
    main()
