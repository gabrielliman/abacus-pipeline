"""
Paired comparison of sentinel strategies against a baseline (default: the sequential MAB), by seed.

Input: JSON lines with at least {variant fields..., seed, optimization_time, <quality metric>, plan_str}.
For each variant: mean optimization time, speedup = t_base / t_variant per seed (geometric mean + 95% bootstrap CI),
quality difference (variant - base) per seed (mean + 95% bootstrap CI), a one-sided non-inferiority verdict for a
margin delta (CI lower bound > -delta), and the fraction of seeds where the chosen plan equals the baseline's.

Usage: python -I summarize.py results.jsonl [--metric test_accuracy] [--delta 0.02] [--key sentinel_strategy,pipeline_mode,ssp_staleness]
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict


def boot_ci(xs, stat, n=4000, seed=0):
    rng = random.Random(seed)
    vals = sorted(stat([rng.choice(xs) for _ in xs]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def mean(xs):
    return sum(xs) / len(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--metric", default="test_accuracy")
    ap.add_argument("--delta", type=float, default=0.02)
    ap.add_argument("--key", default="sentinel_strategy,pipeline_mode,ssp_staleness")
    ap.add_argument("--baseline", default="mab,None,0", help="comma-joined key values of the baseline")
    a = ap.parse_args()
    keys = a.key.split(",")
    rows = [json.loads(line) for f in a.files for line in open(f) if line.strip()]
    groups = defaultdict(dict)
    for r in rows:
        groups[",".join(str(r.get(k)) for k in keys)][r["seed"]] = r
    base = groups.get(a.baseline)
    if not base:
        raise SystemExit(f"baseline {a.baseline} not found; groups: {list(groups)}")

    print(f"{'variant':34s} {'n':>3s} {'opt_time':>9s} {'speedup (95% CI)':>22s} {'d_' + a.metric + ' (95% CI)':>30s} {'NI':>4s} {'same plan':>9s}")
    for name, by_seed in groups.items():
        seeds = sorted(set(by_seed) & set(base))
        if not seeds:
            continue
        sp = [base[s]["optimization_time"] / by_seed[s]["optimization_time"] for s in seeds]
        dq = [by_seed[s][a.metric] - base[s][a.metric] for s in seeds]
        same = mean([float(by_seed[s].get("plan_str") == base[s].get("plan_str")) for s in seeds])
        sp_lo, sp_hi = boot_ci(sp, gmean) if len(seeds) > 1 else (sp[0], sp[0])
        dq_lo, dq_hi = boot_ci(dq, mean) if len(seeds) > 1 else (dq[0], dq[0])
        ni = "yes" if dq_lo > -a.delta else "no"
        t = mean([by_seed[s]["optimization_time"] for s in seeds])
        print(f"{name:34s} {len(seeds):3d} {t:9.2f} {gmean(sp):6.2f}x [{sp_lo:5.2f}, {sp_hi:5.2f}]   "
              f"{mean(dq):+7.3f} [{dq_lo:+6.3f}, {dq_hi:+6.3f}]       {ni:>4s} {same:9.2f}")


if __name__ == "__main__":
    main()
