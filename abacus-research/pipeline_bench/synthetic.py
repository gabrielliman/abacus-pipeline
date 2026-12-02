"""
Synthetic map -> filter -> map workload with simulated LLM latency/quality, for testing and profiling
sentinel (optimization) execution strategies without GPUs or API keys.

All of palimpzest runs for real (optimizer, physical operators, MAB, validator, Pareto-Cascades) except the
LLM call itself: `Generator.__call__` is patched to sleep for a heavy-tailed (lognormal) latency that depends on
the model, and to return an answer whose correctness depends on the model's accuracy *and on the correctness of
the upstream input* (so operator dependencies, i.e. Abacus' independence assumption, are exercised).

Pipeline (records carry a hidden `rid`; ground truth: a* = (7*rid) % 10):
  map1:   compute `a`                    label: a == a*
  filter: keep records with a >= 3       label: (a >= 3) == (a* >= 3)
  map2:   compute `b` = 2 * a            label: b == 2 * a*   (only reachable if the upstream `a` was correct)

With --no-filter the plan is map1 -> map2 (2 LLM operators, a shallow plan).

Usage (standalone):
  PZ_TRACE_PATH=trace.jsonl python -I synthetic.py --sentinel-strategy mab --budget 60 --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from unittest import mock

import palimpzest as pz
from palimpzest.constants import Model
from palimpzest.core.models import GenerationStats
from palimpzest.utils.load_monitor import get_load_monitor
from palimpzest.query.generators.generators import Generator

# model_id -> (accuracy, median latency seconds, lognormal sigma, proxy usd per output token)
DEFAULT_MODEL_PROFILES = {
    "openai/synth-small": (0.60, 0.20, 0.6, 1e-7),
    "openai/synth-medium": (0.80, 0.45, 0.8, 4e-7),
    "openai/synth-large": (0.93, 0.90, 1.0, 1.2e-6),
}

N_RECORDS = 200


def true_a(rid: int) -> int:
    return (7 * rid) % 10


def _u01(*key) -> float:
    """Deterministic uniform(0,1) from a key (so cached / repeated calls agree)."""
    h = hashlib.sha256(json.dumps(key, default=str).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


class SyntheticLLM:
    def __init__(self, profiles: dict, latency_scale: float = 1.0, seed: int = 0, contention: float = 0.0,
                 contention_scope: str = "model"):
        self.profiles = profiles
        self.latency_scale = latency_scale
        # contention: a request's latency is multiplied by (1 + contention * (other requests in flight)), counting the
        # requests of the same model ("model": one GPU per model) or of every model ("global": one shared GPU)
        self.contention = contention
        self.contention_scope = contention_scope
        self._inflight: dict[str, int] = {}
        self.seed = seed
        self._rng_lock = __import__("threading").Lock()
        self._rng = random.Random(seed)
        self.n_calls = 0

    def latency(self, model_id: str) -> float:
        _, median, sigma, _ = self.profiles[model_id]
        with self._rng_lock:
            self.n_calls += 1
            z = self._rng.gauss(0.0, 1.0)
        return self.latency_scale * median * math.exp(sigma * z)

    def __call__(self, generator: Generator, candidate, fields, right_candidate=None, json_output=True, **kwargs):
        model_id = generator.model.model_id
        acc, _, _, usd_per_out = self.profiles[model_id]
        t0 = time.perf_counter()
        key = model_id if self.contention_scope == "model" else "*"
        load_k = get_load_monitor().begin(model_id)
        with self._rng_lock:
            others = self._inflight.get(key, 0)
            self._inflight[key] = others + 1
        try:
            time.sleep(self.latency(model_id) * (1.0 + self.contention * others))
        finally:
            with self._rng_lock:
                self._inflight[key] -= 1
            get_load_monitor().end(model_id)
        get_load_monitor().record(model_id, time.perf_counter() - t0, k=load_k)
        strategy = generator.prompt_strategy
        cand = candidate[0] if isinstance(candidate, list) else candidate
        rid = int(cand["rid"])
        correct = _u01(self.seed, model_id, str(strategy), rid, sorted(fields or {})) < acc

        if strategy.is_filter_prompt():
            a_in = cand["a"]
            truth = a_in is not None and int(a_in) >= 3
            answers = {"passed_operator": truth if correct else (not truth)}
        else:
            answers = {}
            for field in fields:
                if field == "a":
                    truth = true_a(rid)
                elif field == "b":
                    a_in = cand["a"]
                    truth = 2 * int(a_in) if a_in is not None else -1
                else:
                    truth = None
                wrong = (truth + 1 + int(_u01(self.seed, "wrong", model_id, rid, field) * 8)) % 10 if isinstance(truth, int) else None
                answers[field] = [truth if correct else wrong]

        out_tok = 20.0
        stats = GenerationStats(
            model_name=model_id,
            input_text_tokens=200.0,
            output_text_tokens=out_tok,
            cost_per_record=usd_per_out * out_tok,
            llm_call_duration_secs=time.perf_counter() - t0,
            total_llm_calls=1,
        )
        return answers, None, stats, []


class SyntheticValidator(pz.Validator):
    def map_score_fn(self, fields, input_record, output):
        rid = int(input_record["rid"])
        if fields == ["a"]:
            return float(output.get("a") == true_a(rid))
        if fields == ["b"]:
            return float(output.get("b") == 2 * true_a(rid))
        return None

    def filter_score_fn(self, filter_str, input_record, output):
        rid = int(input_record["rid"])
        return float(bool(output) == (true_a(rid) >= 3))


def make_models(profiles: dict) -> list[Model]:
    models = []
    for i, (model_id, (_, median, _, usd_per_out)) in enumerate(profiles.items()):
        models.append(Model(
            model_id,
            api_base=f"http://synthetic-{i}.invalid/v1",
            specs_overrides={
                "usd_per_input_token": usd_per_out / 4,
                "usd_per_output_token": usd_per_out,
                "seconds_per_output_token": median / 20.0,
            },
        ))
    return models


def make_dataset(dataset_id: str, rids: list[int]):
    vals = [{"rid": rid, "text": f"record {rid}"} for rid in rids]
    schema = [
        {"name": "rid", "type": int, "desc": "The record id"},
        {"name": "text", "type": str, "desc": "The record text"},
    ]
    return pz.MemoryDataset(id=dataset_id, vals=vals, schema=schema)


def build_plan(dataset, use_filter: bool = True):
    plan = dataset.sem_map([{"name": "a", "type": int, "desc": "The digit a derived from the text"}])
    if use_filter:
        plan = plan.sem_filter("The value of a is at least 3", depends_on=["a"])
    plan = plan.sem_map([{"name": "b", "type": int, "desc": "Twice the value of a"}], depends_on=["a"])
    return plan


@contextmanager
def patched_llm(llm: SyntheticLLM):
    def fake_call(self, candidate, fields, right_candidate=None, json_output=True, **kwargs):
        return llm(self, candidate, fields, right_candidate, json_output, **kwargs)

    with mock.patch.object(Generator, "__call__", fake_call):
        yield llm


def run(args) -> dict:
    profiles = DEFAULT_MODEL_PROFILES
    get_load_monitor().reset()
    llm = SyntheticLLM(profiles, latency_scale=args.latency_scale, seed=args.seed, contention=args.contention,
                       contention_scope=args.contention_scope)
    rng = random.Random(args.seed)
    rids = list(range(N_RECORDS))
    rng.shuffle(rids)
    val_rids, test_rids = rids[: args.val_examples], rids[args.val_examples: args.val_examples + args.test_examples]

    train_dataset = make_dataset("synthetic", val_rids)
    use_filter = not getattr(args, "no_filter", False)
    plan = build_plan(make_dataset("synthetic", test_rids), use_filter=use_filter)
    config_kwargs = dict(
        policy=pz.MaxQuality(),
        optimizer_strategy="pareto",
        sentinel_execution_strategy=args.sentinel_strategy,
        execution_strategy="parallel",
        use_final_op_quality=True,
        max_workers=args.max_workers,
        available_models=make_models(profiles),
        allow_bonded_query=True,
        allow_critic=args.allow_critic,
        allow_mixtures=args.allow_mixtures,
        allow_rag_reduction=False,
        allow_split_merge=False,
        progress=False,
        k=args.k,
        j=args.j,
        sample_budget=args.budget,
        seed=args.seed,
    )
    if args.pipeline_mode is not None:
        config_kwargs.update(pipeline_mode=args.pipeline_mode, ssp_staleness=args.ssp_staleness)
    config_kwargs.update(getattr(args, "extra_config", {}) or {})
    config = pz.QueryProcessorConfig(**config_kwargs)
    with patched_llm(llm):
        t0 = time.perf_counter()
        out = plan.optimize_and_run(config=config, train_dataset={"synthetic": train_dataset}, validator=SyntheticValidator())
        wall = time.perf_counter() - t0

    # end-to-end test quality: fraction of test records handled correctly (kept with correct b, or correctly dropped)
    kept = {int(r["rid"]): r["b"] for r in out}
    correct = 0
    for rid in test_rids:
        should_keep = true_a(rid) >= 3 or not use_filter
        if should_keep:
            correct += int(kept.get(rid) == 2 * true_a(rid))
        else:
            correct += int(rid not in kept)
    stats = out.execution_stats
    final_plan_id = list(stats.plan_stats.keys())[0]
    return {
        "sentinel_strategy": args.sentinel_strategy,
        "pipeline_mode": args.pipeline_mode,
        "ssp_staleness": args.ssp_staleness,
        "seed": args.seed,
        "budget": args.budget,
        "optimization_time": stats.optimization_time,
        "optimization_cost": stats.optimization_cost,
        "plan_execution_time": stats.plan_execution_time,
        "test_accuracy": correct / len(test_rids),
        "llm_calls": llm.n_calls,
        "wall": wall,
        "plan_str": stats.plan_strs[final_plan_id],
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sentinel-strategy", default="mab")
    p.add_argument("--budget", type=int, default=60)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--j", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-workers", type=int, default=32)
    p.add_argument("--val-examples", type=int, default=20)
    p.add_argument("--test-examples", type=int, default=40)
    p.add_argument("--latency-scale", type=float, default=1.0)
    p.add_argument("--contention", type=float, default=0.0,
                   help="latency x (1 + contention * other requests in flight); 0 = unlimited headroom")
    p.add_argument("--contention-scope", default="model", choices=["model", "global"])
    p.add_argument("--allow-critic", action="store_true")
    p.add_argument("--allow-mixtures", action="store_true")
    p.add_argument("--pipeline-mode", default=None, help="rec | stream | spec | wave | ssp (with --sentinel-strategy pipelined)")
    p.add_argument("--ssp-staleness", type=int, default=0)
    p.add_argument("--no-filter", action="store_true", help="map -> map plan (2 LLM operators) instead of map -> filter -> map")
    p.add_argument("--out", default=None, help="append the result as a JSON line to this file")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    res = run(args)
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(res) + "\n")
    sys.exit(0)
