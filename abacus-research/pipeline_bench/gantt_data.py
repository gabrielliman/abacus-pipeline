"""
Builds the data of the Gantt viewer (gantt.html): one JSON per (group, seed) with, for every arm, the optimization
(sampling) phase and, when traced, the final plan execution.

Rows are "logical operator · physical operator · model". Bars are LLM requests when the trace has `req` events
(composite operators such as mixture-of-agents issue one request per proposer/aggregator, each on its own model),
otherwise whole operator calls (model "mix" for operators that use several models). Overlapping bars of a row are
packed into lanes, so a row's height is its peak concurrency. Marks: round starts (optimization) and per-operator
spans (execution).

Usage: python -I gantt_data.py OUT_DIR RAW_DIR [RAW_DIR...]   (RAW_DIR = downloaded campaign results)
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import unicodedata

ARMS = ["mab", "mabw256", "rec", "rec1", "wave", "stream0", "stream1", "stream2", "spec1", "wave-stream", "wave-adaptive",
        "wave-stream-adaptive", "auto-exact", "auto-fast"]
OP_SHORT = {"MixtureOfAgentsConvert": "MoA", "MixtureOfAgentsFilter": "MoA", "CritiqueAndRefineConvert": "Critic",
            "CritiqueAndRefineFilter": "Critic", "LLMConvertBonded": "Bonded", "LLMFilter": "Filter",
            "MarshalAndScanDataOp": "Scan", "TopKOp": "TopK", "RAGConvert": "RAG", "SplitConvert": "Split"}


def group_of(job: str) -> str | None:
    camp = job.rsplit("-s", 1)[0]
    return {
        "camp1-cuad": "CUAD, orçamento 50, 1 GPU",
        "camp1c250-cuad": "CUAD, orçamento 250, 1 GPU",
        "camp1-bx": "BioDEX, 1 GPU", "camp2bx-bx": "BioDEX, 1 GPU",
        "camp1g3-cuad": "CUAD, orçamento 250, 3 GPUs", "camp2g3-cuad": "CUAD, orçamento 250, 3 GPUs",
        "camp1g3-bx": "BioDEX, 3 GPUs", "camp2g3-bx": "BioDEX, 3 GPUs",
        "camp3g3-cuad": "CUAD, orçamento 250, 3 GPUs", "camp3g3-bx": "BioDEX, 3 GPUs", "camp3bx-bx": "BioDEX, 1 GPU",
        "camp4c5-cuad": "CUAD, orçamento 250, 3 GPUs", "camp4c2-cuad": "CUAD 2 categorias, orçamento 250, 3 GPUs",
        "camp4bx-bx": "BioDEX, 3 GPUs",
    }.get(camp)


def model_short(m: str | None) -> str:
    if not m or m == "?":
        return "mix"
    mm = re.search(r"(\d+(?:\.\d+)?B)", m)
    return mm.group(1) if mm else m.split("/")[-1]


def lop_kind(op_names: set) -> str:
    if any("Scan" in o for o in op_names):
        return "scan"
    if any("TopK" in o for o in op_names):
        return "top-k"
    if any("Filter" in o for o in op_names):
        return "filter"
    return "map"


def build_phase(calls, reqs_by_thread, t_origin, lop_order):
    kinds = {}
    for c in calls:
        kinds.setdefault(c["lop"], set()).add(c.get("op_name") or "")
    bars = []  # (row_key, model, t0, t1)
    for c in calls:
        lop = c["lop"]
        li = lop_order.index(lop) if lop in lop_order else len(lop_order)
        lname = f"L{li} {lop_kind(kinds[lop])}"
        op = OP_SHORT.get(c.get("op_name"), c.get("op_name") or "?")
        reqs = [r for r in reqs_by_thread.get(c.get("thread"), [])
                if r["t0"] >= c["t_start"] - 1e-3 and r["t1"] <= c["t_end"] + 1e-3] if c.get("thread") else []
        if reqs:
            for r in reqs:
                ms = model_short(r.get("model"))
                bars.append(((li, lname, op, ms), ms, r["t0"] - t_origin, r["t1"] - t_origin))
        else:
            ms = model_short(c.get("model")) if c.get("is_llm") else "—"
            if op in ("MoA",) and not reqs:
                ms = "mix"
            bars.append(((li, lname, op, ms), ms, c["t_start"] - t_origin, c["t_end"] - t_origin))
    keys = sorted({b[0] for b in bars}, key=lambda k: (k[0], k[2], k[3]))
    index = {k: i for i, k in enumerate(keys)}
    lanes_end = {k: [] for k in keys}
    out_bars = []
    for key, ms, t0, t1 in sorted(bars, key=lambda b: b[2]):
        ends = lanes_end[key]
        lane = next((i for i, e in enumerate(ends) if e <= t0 + 1e-6), None)
        if lane is None:
            lane = len(ends)
            ends.append(t1)
        else:
            ends[lane] = t1
        out_bars.append([index[key], lane, round(t0, 3), round(max(t1, t0), 3)])
    rows = [{"lop": k[1], "op": k[2], "model": k[3], "lanes": len(lanes_end[k])} for k in keys]
    spans = {}
    for k, _, t0, t1 in bars:
        s = spans.setdefault(k[1], [t0, t1])
        s[0], s[1] = min(s[0], t0), max(s[1], t1)
    T = max((b[3] for b in out_bars), default=0.0)
    return {"T": round(T, 3), "rows": rows, "bars": out_bars,
            "spans": [[name, round(a, 3), round(b, 3)] for name, (a, b) in sorted(spans.items(), key=lambda x: x[1][0])]}


def run_data(trace_path):
    calls, reqs, marks = [], [], []
    with open(trace_path, errors="replace") as f:
        for line in f:
            e = json.loads(line)
            if e.get("ev") == "call":
                calls.append(e)
            elif e.get("ev") == "req":
                reqs.append(e)
            elif e.get("ev") == "mark":
                marks.append(e)
    if not calls:
        return None
    by_thread = {}
    for r in reqs:
        by_thread.setdefault(r.get("thread"), []).append(r)
    done = next((m["t"] for m in reversed(marks) if m.get("name") == "sampling_done"), None)
    opt_calls = [c for c in calls if c.get("phase") != "exec" and (done is None or c["t_start"] <= done)]
    exec_calls = [c for c in calls if c.get("phase") == "exec"]
    starts = [m for m in marks if m.get("name") == "round_start"]
    t0 = min([c["t_submit"] for c in opt_calls] + [m["t"] for m in starts]) if opt_calls else 0.0
    lop_order = sorted({c["lop"] for c in opt_calls}, key=lambda l: int(l.split("-")[0]))
    out = {"opt": build_phase(opt_calls, by_thread, t0, lop_order) if opt_calls else None, "exec": None}
    if out["opt"]:
        out["opt"]["marks"] = [[round(m["t"] - t0, 3), f"R{m['round']}"] for m in starts]
        if done is not None:
            out["opt"]["T"] = round(max(out["opt"]["T"], done - t0), 3)
    if exec_calls:
        es = next((m["t"] for m in marks if m.get("name") == "exec_start"), min(c["t_submit"] for c in exec_calls))
        ed = next((m["t"] for m in marks if m.get("name") == "exec_done"), None)
        order = sorted({c["lop"] for c in exec_calls}, key=lambda l: int(l.split("-")[0]))
        out["exec"] = build_phase(exec_calls, by_thread, es, order)
        if ed is not None:
            out["exec"]["T"] = round(max(out["exec"]["T"], ed - es), 3)
    return out


def config_staleness(trace: str) -> int:
    with open(trace, errors="replace") as f:
        for line in f:
            if '"pipelined_config"' in line:
                return int(json.loads(line).get("staleness", 0))
    return 0


def main():
    out_dir, raws = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    for raw in raws:
        for trace in glob.glob(os.path.join(raw, "*", "bundle", "*", "*", "trace.jsonl")):
            run_dir = os.path.dirname(trace)
            job = os.path.relpath(run_dir, raw).split(os.sep)[0]
            g = group_of(job.rsplit("-", 1)[0])
            m = re.fullmatch(r"(.+)-s(\d+)", os.path.basename(run_dir))
            if g is None or not m or m.group(1) not in ARMS:
                continue
            d = run_data(trace)
            if d is None:
                continue
            arm = m.group(1)
            if arm == "rec" and config_staleness(trace) >= 1:  # CLI default was staleness 1 until 2026-12-02
                arm = f"rec{config_staleness(trace)}"
            mf = glob.glob(os.path.join(run_dir, "opt-profiling-data", "*-metrics.json"))
            met = json.load(open(mf[0])) if mf else {}
            q = met.get("f1", met.get("rp@5"))
            seed = int(m.group(2))
            key = (g, seed)
            files.setdefault(key, {"group": g, "seed": seed, "runs": {}})
            files[key]["runs"][arm] = {"opt_time": met.get("optimization_time"),
                                              "exec_time": met.get("plan_execution_time"), "quality": q,
                                              "quality_name": "F1" if "f1" in met else "rp@5", **d}
    index = []
    for (g, seed), v in sorted(files.items()):
        ascii_g = unicodedata.normalize("NFKD", g).encode("ascii", "ignore").decode()
        slug = re.sub(r"[^a-z0-9]+", "-", ascii_g.lower()).strip("-") + f"-s{seed}"
        with open(os.path.join(out_dir, f"{slug}.json"), "w") as f:
            json.dump(v, f, separators=(",", ":"))
        index.append({"group": g, "seed": seed, "file": f"data/{slug}.json", "arms": sorted(v["runs"], key=ARMS.index),
                      "has_exec": any(r["exec"] for r in v["runs"].values())})
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, separators=(",", ":"))
    print(f"{len(index)} files, {sum(len(v['runs']) for v in files.values())} runs", file=sys.stderr)


if __name__ == "__main__":
    main()
