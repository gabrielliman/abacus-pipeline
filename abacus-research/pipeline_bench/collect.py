"""
Collects real-workload runs (downloaded job bundles) into JSON lines for summarize.py.

Run directories are <job>/bundle/<workload>/<arm>-s<seed>/ (the suite line name), each with
opt-profiling-data/<name>-metrics.json and trace.jsonl. Output fields: workload, arm, seed, job, quality (f1 for CUAD,
rp@5 for BioDEX), optimization_time, plan_execution_time, optimization_cost, plan_str, samples_drawn, rounds, rollbacks.

Usage: python -I collect.py RAW_DIR [RAW_DIR...] > runs.jsonl
(the inputs are downloaded artifacts: run with python -I, never from inside the download directory)
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

QUALITY = {"cuad": "f1", "biodex": "rp@5"}


def last_mark(trace_path: str, name: str) -> dict:
    found = {}
    if not os.path.exists(trace_path):
        return found
    with open(trace_path, errors="replace") as f:
        for line in f:
            if f'"{name}"' in line:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("name") == name:
                    found = e
    return found


def main():
    for raw in sys.argv[1:]:
        for metrics in sorted(glob.glob(os.path.join(raw, "**", "opt-profiling-data", "*-metrics.json"), recursive=True)):
            run_dir = os.path.dirname(os.path.dirname(metrics))
            if f"{os.sep}outputs{os.sep}" in os.path.relpath(run_dir, raw):  # partial copy next to bundle/
                continue
            name = os.path.basename(run_dir)
            workload = os.path.basename(os.path.dirname(run_dir))
            m = re.fullmatch(r"(.+)-s(\d+)", name)
            if workload not in QUALITY or not m:
                continue
            with open(metrics) as f:
                d = json.load(f)
            done = last_mark(os.path.join(run_dir, "trace.jsonl"), "sampling_done")
            auto = last_mark(os.path.join(run_dir, "trace.jsonl"), "auto_choice")
            job = os.path.relpath(run_dir, raw).split(os.sep)[0]
            print(json.dumps({
                "workload": workload, "arm": m.group(1), "seed": int(m.group(2)), "job": job,
                "quality": d.get(QUALITY[workload]), "optimization_time": d.get("optimization_time"),
                "plan_execution_time": d.get("plan_execution_time"), "optimization_cost": d.get("optimization_cost"),
                "plan_str": d.get("plan_str"), "samples_drawn": done.get("samples_drawn"), "rounds": done.get("rounds"),
                "rollbacks": done.get("rollbacks"),
                "auto_choice": (auto.get("mode", "") + (str(auto["staleness"]) if auto.get("staleness") else "")) or None,
                "plan_depth": auto.get("depth"),
            }))


if __name__ == "__main__":
    main()
