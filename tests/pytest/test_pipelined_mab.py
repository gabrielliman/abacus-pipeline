"""
Tests for the pipelined MAB sentinel strategy, using the synthetic map -> filter -> map workload with a patched
LLM (abacus-research/pipeline_bench/synthetic.py): real optimizer / MAB / validator, simulated LLM calls.
"""
import json
import os
import sys
from types import SimpleNamespace

import pytest

BENCH = os.path.join(os.path.dirname(__file__), "..", "..", "abacus-research", "pipeline_bench")
sys.path.insert(0, os.path.abspath(BENCH))
import synthetic  # noqa: E402

BUDGET = 40


def run(tmp_path, name, strategy="mab", mode=None, staleness=0, seed=0, budget=BUDGET, extra=()):
    trace = tmp_path / f"{name}.jsonl"
    os.environ["PZ_TRACE_PATH"] = str(trace)
    try:
        args = synthetic.parse_args([
            "--sentinel-strategy", strategy, "--budget", str(budget), "--seed", str(seed),
            "--latency-scale", "0.02", "--val-examples", "12", "--test-examples", "12", "--max-workers", "16",
        ] + (["--pipeline-mode", mode, "--ssp-staleness", str(staleness)] if mode else []) + list(extra))
        res = synthetic.run(args)
    finally:
        os.environ.pop("PZ_TRACE_PATH", None)
    events = [json.loads(line) for line in open(trace)]
    return SimpleNamespace(res=res, events=events)


def frontier_updates(events):
    """Per-operator sequence of frontier states. Updates of different operators may interleave differently in the
    pipelined version (an operator can finish its round before an upstream one), but each operator's own sequence
    of decisions must match."""
    per_lop = {}
    for e in events:
        if e.get("name") == "frontier":
            per_lop.setdefault(e["lop"], []).append(tuple(e["frontier"]))
    return per_lop


def sampling_done(events):
    return [e for e in events if e.get("name") == "sampling_done"][-1]


@pytest.mark.parametrize("mode", ["rec", "wave", "wave-adaptive"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exact_modes_match_sequential_mab(tmp_path, seed, mode):
    seq = run(tmp_path, f"seq{seed}", seed=seed)
    rec = run(tmp_path, f"{mode}{seed}", strategy="pipelined", mode=mode, seed=seed)
    # same bandit decisions, same final plan, same number of samples
    assert frontier_updates(rec.events) == frontier_updates(seq.events)
    assert rec.res["plan_str"] == seq.res["plan_str"]
    assert rec.res["test_accuracy"] == seq.res["test_accuracy"]
    assert sampling_done(rec.events)["samples_drawn"] == sampling_done(seq.events)["samples_drawn"]


@pytest.mark.parametrize("mode,staleness", [("rec", 0), ("rec", 2), ("wave", 0), ("wave-stream", 0), ("wave-adaptive", 0), ("wave-stream-adaptive", 0), ("stream", 0), ("stream", 2), ("spec", 0), ("spec", 1)])
def test_budget_is_respected(tmp_path, mode, staleness):
    out = run(tmp_path, f"{mode}{staleness}", strategy="pipelined", mode=mode, staleness=staleness)
    drawn = sampling_done(out.events)["samples_drawn"]
    # like the sequential MAB (which checks the budget between rounds), a round is only launched while
    # drawn + planned in-flight calls < budget, so the overshoot is bounded by the LLM calls of the last round
    last_round = max(e["round"] for e in out.events if e.get("name") == "round_start")
    last_round_calls = sum(1 for e in out.events if e["ev"] == "call" and e.get("is_llm") and e.get("round") == last_round)
    assert drawn < BUDGET + last_round_calls
    assert drawn >= BUDGET  # and it actually used the budget


def test_spec_rollbacks_only_reexecute_downstream(tmp_path):
    out = run(tmp_path, "spec", strategy="pipelined", mode="spec")
    rollbacks = [e for e in out.events if e.get("name") == "rollback"]
    lops = [e for e in out.events if e.get("name") == "frontier"]
    first_lop = lops[0]["lop"] if lops else None
    # a rollback is triggered by an upstream operator and re-executes the next one: never the scan
    assert all(e["lop"] != first_lop for e in rollbacks)
    # superseded calls carry an older generation, and every round finished
    gens = [e.get("gen", 0) for e in out.events if e["ev"] == "call"]
    assert max(gens, default=0) >= (1 if rollbacks else 0)
    starts = {e["round"] for e in out.events if e.get("name") == "round_start"}
    dones = {e["round"] for e in out.events if e.get("name") == "round_done"}
    assert starts == dones


def test_staleness_overlaps_rounds(tmp_path):
    out = run(tmp_path, "ssp", strategy="pipelined", mode="rec", staleness=2)
    t_start = {e["round"]: e["t"] for e in out.events if e.get("name") == "round_start"}
    t_done = {e["round"]: e["t"] for e in out.events if e.get("name") == "round_done"}
    overlaps = sum(1 for r in t_start if r - 1 in t_done and t_start[r] < t_done[r - 1])
    assert overlaps >= 1


def test_wave_overlaps_rounds(tmp_path):
    out = run(tmp_path, "wave", strategy="pipelined", mode="wave")
    early = [e for e in out.events if e.get("name") == "round_start" and e.get("early")]
    assert len(early) >= 1


@pytest.mark.parametrize("mode", [None, "rec", "wave", "stream"])
def test_terminates_when_sample_space_is_exhausted(tmp_path, mode):
    # budget far above the (operator, record) space: an LLM filter drops records that downstream operators keep
    # requesting, so rounds stop drawing samples; the MAB used to loop forever here
    seq = run(tmp_path, "seq-big", budget=10_000)
    out = run(tmp_path, f"big-{mode}", strategy="pipelined" if mode else "mab", mode=mode, budget=10_000)
    assert sampling_done(out.events)["samples_drawn"] < 10_000
    if mode in ("rec", "wave"):
        assert frontier_updates(out.events) == frontier_updates(seq.events)
        assert out.res["plan_str"] == seq.res["plan_str"]


CONTENTION = ["--contention", "1.0", "--contention-scope", "global"]


def test_adaptive_keeps_wave_exact_under_contention(tmp_path):
    # admission control only delays early calls: the bandit still makes the sequential MAB's decisions
    seq = run(tmp_path, "seq-c", extra=CONTENTION)
    ad = run(tmp_path, "wave-ad-c", strategy="pipelined", mode="wave-adaptive", extra=CONTENTION)
    assert frontier_updates(ad.events) == frontier_updates(seq.events)
    assert ad.res["plan_str"] == seq.res["plan_str"]


def test_adaptive_limits_shrink_only_under_contention(tmp_path):
    big = ["--val-examples", "40"]
    calm = sampling_done(run(tmp_path, "ad-calm", strategy="pipelined", mode="wave-stream-adaptive", budget=120, extra=big).events)
    busy = sampling_done(run(tmp_path, "ad-busy", strategy="pipelined", mode="wave-stream-adaptive", budget=120,
                             extra=big + CONTENTION).events)
    mean = lambda d: sum(d.values()) / len(d)  # noqa: E731
    assert mean(busy["limits"]) < mean(calm["limits"])
    assert busy["deferred"] >= calm["deferred"]


def auto_choice(events):
    return [e for e in events if e.get("name") == "auto_choice"][-1]


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("shallow", [False, True])
def test_auto_exact_picks_by_depth_and_matches_sequential_mab(tmp_path, seed, shallow):
    extra = ["--no-filter"] if shallow else []
    seq = run(tmp_path, f"seq{seed}{shallow}", seed=seed, extra=extra)
    auto = run(tmp_path, f"auto{seed}{shallow}", strategy="pipelined", mode="auto-exact", seed=seed, extra=extra)
    choice = auto_choice(auto.events)
    assert choice["depth"] == (2 if shallow else 3)
    assert choice["mode"] == ("rec" if shallow else "wave") and choice["staleness"] == 0
    assert frontier_updates(auto.events) == frontier_updates(seq.events)
    assert auto.res["plan_str"] == seq.res["plan_str"]
    assert sampling_done(auto.events)["samples_drawn"] == sampling_done(seq.events)["samples_drawn"]


@pytest.mark.parametrize("shallow", [False, True])
def test_auto_fast_picks_by_depth_and_respects_budget(tmp_path, shallow):
    out = run(tmp_path, f"autofast{shallow}", strategy="pipelined", mode="auto-fast",
              extra=["--no-filter"] if shallow else [])
    choice = auto_choice(out.events)
    assert (choice["mode"], choice["staleness"]) == (("stream", 1) if shallow else ("wave-stream", 0))
    drawn = sampling_done(out.events)["samples_drawn"]
    last_round = max(e["round"] for e in out.events if e.get("name") == "round_start")
    last_round_calls = sum(1 for e in out.events if e["ev"] == "call" and e.get("is_llm") and e.get("round") == last_round)
    assert BUDGET <= drawn < BUDGET + last_round_calls


def test_auto_depth_threshold_is_configurable(tmp_path, monkeypatch):
    from palimpzest.query.execution import pipelined_mab_execution_strategy as pm
    monkeypatch.setattr(pm, "AUTO_DEPTH", 4)
    out = run(tmp_path, "auto-thr", strategy="pipelined", mode="auto-exact")
    assert auto_choice(out.events)["mode"] == "rec"


def test_plan_depth_ignores_embedding_topk():
    from unittest import mock

    from palimpzest.query.execution.pipelined_mab_execution_strategy import PipelinedMABExecutionStrategy as S
    from palimpzest.query.operators.convert import LLMConvert
    from palimpzest.query.operators.filter import LLMFilter
    from palimpzest.query.operators.topk import TopKOp

    def ops(cls):
        return [mock.MagicMock(spec=cls)]
    scan = [mock.MagicMock()]
    # BioDEX-like: scan -> map -> top-k (embedding index) -> map
    assert S._plan_depth([("s", scan), ("m1", ops(LLMConvert)), ("k", ops(TopKOp)), ("m2", ops(LLMConvert))]) == 2
    assert S._plan_depth([("s", scan), ("m1", ops(LLMConvert)), ("f", ops(LLMFilter)), ("m2", ops(LLMConvert))]) == 3
