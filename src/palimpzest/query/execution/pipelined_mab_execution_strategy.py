"""
Pipelined / asynchronous variant of Abacus' MAB sentinel execution.

The sequential MAB (`MABExecutionStrategy._execute_sentinel_plan`) processes logical operators in topological order
with a barrier per operator and per round: every (frontier operator, record) call of operator i must finish and be
scored before operator i+1 starts. Stragglers (the latency tail) therefore block downstream optimization.

This strategy removes those barriers with a single event loop over individual calls:

* Rounds keep the MAB's structure. At round start, the set of sampled records S and every operator's
  (physical operator, record) pairs are computed. This is exactly what the sequential version would compute,
  because an operator's frontier is only updated after its own round finishes.
* A record s is forwarded from operator i to operator i+1 according to `pipeline_mode`:
    - "rec":    when all of operator i's calls on s have finished and been scored. The downstream input is the
                highest-quality output (`pick_highest_quality_output`), i.e. the same input as the sequential
                version, so with `ssp_staleness=0` the MAB makes the *same decisions*; only the cross-record barrier
                is removed.
    - "stream": as soon as the current champion (max-quality operator) of i finishes s, or the first call on s if
                the champion did not run on s. Later outputs only feed the bandit statistics.
    - "spec":   like "stream", but when all calls on s finish and the best output differs from the forwarded one,
                the downstream work on s is invalidated and re-executed on the best input. Re-execution spends
                sample budget.
* `ssp_staleness` = s lets up to s+1 rounds be in flight: round r+1 may start before round r finished
  (stale-synchronous parallel). New rounds are planned from the frontiers as they are at launch time, and
  (operator, record) pairs already planned are reserved so they are not sampled twice.
* Each operator's frontier is updated when that operator finishes a round, as in the sequential version.
* Planning and forwarding are independent: "wave-stream" / "wave-spec" combine wave planning with stream / spec
  forwarding (approximate, like stream / spec).
* "-adaptive" (suffix on any mode): early work, i.e. calls of rounds newer than the oldest active round and calls
  released by a provisional (stream/spec) forward, is admitted only while every model it uses has fewer requests in
  flight than its limit. Limits follow the models' latency inflation (palimpzest.utils.load_monitor): additive
  increase while latency is near its least-loaded level, multiplicative decrease when it inflates (AIMD, as in TCP
  congestion control). Base work (what "rec" does in the oldest round) is never held back, so under contention the
  strategy degrades towards "rec" and with headroom it overlaps fully. Admission only changes timing, not which
  calls run, so it keeps the exactness of "wave".
* "wave" (exact overlapping rounds): forwarding as in "rec", but operator i plans round r+1 as soon as operators
  0..i have finished round r, instead of waiting for the whole round. Its own (operator, record) samples only depend
  on its own frontier, which is already final for round r; the records requested by other operators (which the
  sequential MAB runs through the max-quality operator) are added incrementally as those operators finish round r.
  Round r+1 is only started early when an upper bound on the samples drawn by the end of round r is below the
  budget (otherwise it waits for round r to finish and decides exactly), so the bandit makes the same decisions
  as the sequential MAB while upstream operators run ahead of slow downstream ones (a software pipeline).
* "auto-exact" / "auto-fast": choose by plan depth (LLM map/filter logical operators, threshold AUTO_DEPTH, env PZ_AUTO_DEPTH):
  deep plans use "wave" / "wave-stream", shallow ones "rec" / "stream" with ssp_staleness=1. The choice is logged
  and traced as an "auto_choice" mark.

Only linear plans of scan / convert / filter / top-k (and other single-input operators) are pipelined; plans with
joins or aggregates fall back to the sequential MAB.
"""
from __future__ import annotations

import logging
import os
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from palimpzest.core.elements.records import DataRecordSet
from palimpzest.core.models import SentinelPlanStats
from palimpzest.query.execution.mab_execution_strategy import MABExecutionStrategy, OpFrontier
from palimpzest.query.operators.aggregate import AggregateOp
from palimpzest.query.operators.convert import LLMConvert
from palimpzest.query.operators.filter import LLMFilter, NonLLMFilter
from palimpzest.query.operators.join import JoinOp
from palimpzest.query.operators.physical import PhysicalOperator
from palimpzest.query.optimizer.plan import SentinelPlan
from palimpzest.utils.load_monitor import get_load_monitor
from palimpzest.utils.trace import get_tracer
from palimpzest.validator.validator import Validator

logger = logging.getLogger(__name__)

PIPELINE_MODES = ("rec", "stream", "spec", "wave", "wave-stream", "wave-spec")
# "auto-*" modes pick a concrete mode from the plan depth (number of LLM logical operators): deep plans gain from
# wave planning (overlapping rounds across many operators), shallow plans from record-level forwarding alone.
#   auto-exact: wave if depth >= AUTO_DEPTH else rec           (both make the sequential MAB's decisions)
#   auto-fast:  wave-stream if depth >= AUTO_DEPTH else stream with ssp_staleness=1
AUTO_MODES = ("auto-exact", "auto-fast")
AUTO_DEPTH = int(os.environ.get("PZ_AUTO_DEPTH", "3"))
# adaptive overlap control (suffix "-adaptive" on any mode)
ADAPTIVE_INIT_LIMIT = 8.0      # initial concurrent requests per model admitted for early work
ADAPTIVE_HIGH = 1.5            # latency inflation above which the limit shrinks
ADAPTIVE_LOW = 1.2             # ... and below which it grows
ADAPTIVE_DECREASE = 0.85       # multiplicative decrease per completion while inflated
ADAPTIVE_INCREASE = 0.5        # additive increase per completion while not inflated


class PipelinedOpFrontier(OpFrontier):
    """OpFrontier that can reserve (operator, source_indices) pairs planned by in-flight rounds."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reserved: dict[str, set] = {full_op_id: set() for full_op_id in self.full_op_id_to_sources_processed}

    def _get_op_source_indices_pairs(self):
        # identical to OpFrontier._get_op_source_indices_pairs, except that reserved pairs count as sampled
        if not self.is_llm_op and len(self.frontier_ops) == 1:
            return [(self.frontier_ops[0], None)]

        op_source_indices_pairs = []
        for op in self.frontier_ops:
            full_op_id = op.get_full_op_id()
            reserved = self.reserved.get(full_op_id, set())
            new_operator = self.full_op_id_to_sources_processed[full_op_id] == set() and not reserved
            samples_per_root_dataset = self.j if new_operator else 1
            num_samples = samples_per_root_dataset ** len(self.root_dataset_ids)
            candidates = [s for s in self.full_op_id_to_sources_not_processed[full_op_id] if s not in reserved]
            for source_indices in candidates[:num_samples]:
                op_source_indices_pairs.append((op, source_indices))

        return op_source_indices_pairs

    def reserve(self, op: PhysicalOperator, source_indices) -> None:
        self.reserved.setdefault(op.get_full_op_id(), set()).add(source_indices)

    def unreserve(self, op: PhysicalOperator, source_indices) -> None:
        self.reserved.get(op.get_full_op_id(), set()).discard(source_indices)


@dataclass
class _RoundState:
    r: int
    source_indices: set
    # per topo idx: source_indices -> list of operators planned on it
    pairs: list[dict] = field(default_factory=list)
    max_quality_op: list[PhysicalOperator | None] = field(default_factory=list)
    # per topo idx: source_indices -> generation counter (bumped when spec invalidates downstream work)
    gen: list[dict] = field(default_factory=list)
    outstanding: list[dict] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)
    forwarded: list[dict] = field(default_factory=list)
    resolved: list[set] = field(default_factory=list)
    # per topo idx: source_indices whose planned calls have been dispatched (current generation)
    dispatched: list[set] = field(default_factory=list)
    # per topo idx: full_op_id -> source_indices processed since the last frontier update
    processed_pending: list[dict] = field(default_factory=list)
    executed_any: list[bool] = field(default_factory=list)
    lop_done: list[bool] = field(default_factory=list)
    done: bool = False
    # wave mode: per topo idx, whether the operator's pairs for this round have been planned
    planned: list[bool] = field(default_factory=list)
    own_sources: list[set] = field(default_factory=list)
    fully_planned: bool = True
    new_samples: int = 0


class PipelinedMABExecutionStrategy(MABExecutionStrategy):
    op_frontier_cls = PipelinedOpFrontier

    def __init__(self, *args, pipeline_mode: str | None = None, ssp_staleness: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        mode = pipeline_mode or "rec"
        self.adaptive = mode.endswith("-adaptive")
        if self.adaptive:
            mode = mode[: -len("-adaptive")]
        if mode == "ssp":  # alias: record-level forwarding with overlapping rounds
            mode = "rec"
            ssp_staleness = max(1, ssp_staleness)
        if mode not in PIPELINE_MODES + AUTO_MODES:
            raise ValueError(f"pipeline_mode must be one of {PIPELINE_MODES + AUTO_MODES} (or 'ssp'), optionally "
                             f"with suffix '-adaptive'; got {pipeline_mode}")
        self.pipeline_mode = mode + ("-adaptive" if self.adaptive else "")
        self.auto = mode if mode in AUTO_MODES else None
        self.ssp_staleness = max(0, int(ssp_staleness))
        self._set_mode(mode if self.auto is None else "rec", self.ssp_staleness)
        self.auto_choice: str | None = None
        self.num_rollbacks = 0

    def _set_mode(self, mode: str, staleness: int) -> None:
        self.wave = mode.startswith("wave")
        self.forwarding = "stream" if mode.endswith("stream") else "spec" if mode.endswith("spec") else "rec"
        self.ssp_staleness = max(0, int(staleness))

    @staticmethod
    def _plan_depth(plan: SentinelPlan) -> int:
        """Number of logical operators that issue LLM generation requests (semantic maps / filters). Scans and
        embedding-index top-k (which _is_llm_op counts, but which never queues on the model servers) do not count."""
        return sum(1 for _, op_set in plan if any(isinstance(op, (LLMConvert, LLMFilter)) for op in op_set))

    def _resolve_auto(self, plan: SentinelPlan) -> None:
        depth = self._plan_depth(plan)
        deep = depth >= AUTO_DEPTH
        if self.auto == "auto-exact":
            mode, staleness = ("wave", 0) if deep else ("rec", 0)
        else:
            mode, staleness = ("wave-stream", 0) if deep else ("stream", 1)
        self._set_mode(mode, staleness)
        self.auto_choice = mode if staleness == 0 else f"{mode}{staleness}"
        logger.info(f"{self.auto}: plan depth {depth} (threshold {AUTO_DEPTH}) -> {self.auto_choice}")
        get_tracer().emit("mark", name="auto_choice", t=get_tracer().now(), auto=self.auto, depth=depth,
                          threshold=AUTO_DEPTH, mode=mode, staleness=staleness)

    # ------------------------------------------------------------------ plan support
    def _is_pipelinable(self, plan: SentinelPlan, lops: list[str]) -> bool:
        for (_, op_set), lop in zip(plan, lops):
            if isinstance(op_set[0], (JoinOp, AggregateOp)):
                return False
            if len(plan.get_source_unique_logical_op_ids(lop)) > 1:
                return False
        return True

    # ------------------------------------------------------------------ main loop
    def _execute_sentinel_plan(
            self,
            plan: SentinelPlan,
            op_frontiers: dict[str, OpFrontier],
            validator: Validator,
            plan_stats: SentinelPlanStats,
        ) -> SentinelPlanStats:
        lops = [f"{topo_idx}-{logical_op_id}" for topo_idx, (logical_op_id, _) in enumerate(plan)]
        if not self._is_pipelinable(plan, lops):
            logger.warning("Plan has joins/aggregates or multiple inputs; falling back to sequential MAB sampling")
            return super()._execute_sentinel_plan(plan, op_frontiers, validator, plan_stats)
        if self.auto is not None:
            self._resolve_auto(plan)

        self._plan, self._lops, self._frontiers = plan, lops, op_frontiers
        self._validator, self._plan_stats = validator, plan_stats
        self._op_sets = [op_set for _, op_set in plan]
        self._samples_drawn = 0
        self._inflight_llm = 0
        self._rounds: dict[int, _RoundState] = {}
        self._next_round = 0
        self._ready: deque = deque()
        self._futures: set[Future] = set()
        self._stop = False
        # adaptive admission state: deferred early calls, requests in flight and limit per model
        self._deferred: list = []
        self._deferred_seq = 0
        self._running: dict[str, int] = defaultdict(int)
        self._limit: dict[str, float] = defaultdict(lambda: ADAPTIVE_INIT_LIMIT)
        self._n_deferred = 0
        self._monitor = get_load_monitor()
        self._tracer = get_tracer()
        self._tracer.emit("mark", name="pipelined_config", t=self._tracer.now(), mode=self.pipeline_mode, staleness=self.ssp_staleness)

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            self._pool = pool
            self._maybe_launch_rounds()
            while self._futures or self._ready or self._deferred:
                while self._ready:
                    self._on_call_done(*self._ready.popleft())
                    self._maybe_launch_rounds()
                self._admit_deferred(force=not self._futures and not self._ready)
                if not self._futures:
                    continue
                done, _ = wait(self._futures, return_when=FIRST_COMPLETED)
                for future in done:
                    self._futures.discard(future)
                    self._on_call_done(*future.result())
                self._maybe_launch_rounds()

        sampling_cost = plan_stats.get_total_cost_so_far()
        self._tracer.emit("mark", name="sampling_done", t=self._tracer.now(), rounds=self._next_round,
                          samples_drawn=self._samples_drawn, sampling_cost=sampling_cost, rollbacks=self.num_rollbacks,
                          deferred=self._n_deferred, limits={m: round(v, 1) for m, v in self._limit.items()})
        plan_stats.finish()
        return plan_stats

    # ------------------------------------------------------------------ rounds
    def _active_rounds(self) -> list[int]:
        return [r for r, rs in self._rounds.items() if not rs.done]

    def _maybe_launch_rounds(self) -> None:
        if self._stop:
            return
        if self.wave:
            self._wave_advance()
            return
        while True:
            active = self._active_rounds()
            if active and self._next_round - min(active) > self.ssp_staleness:
                return
            # account for LLM calls submitted *and* planned-but-not-yet-dispatched by in-flight rounds, so that
            # overlapping rounds do not overshoot the budget by more than the sequential MAB would
            sampling_cost = self._plan_stats.get_total_cost_so_far()
            if self._compute_termination_condition(self._samples_drawn + self._inflight_llm + self._planned_llm_calls(), sampling_cost):
                return
            if not self._launch_round():
                return

    def _planned_llm_calls(self) -> int:
        planned = 0
        for r in self._active_rounds():
            rs = self._rounds[r]
            for topo_idx, by_source in enumerate(rs.pairs):
                for source_indices, ops in by_source.items():
                    if source_indices not in rs.dispatched[topo_idx]:
                        planned += sum(1 for op in ops if self._is_llm_op(op))
        return planned

    def _launch_round(self) -> bool:
        source_indices_to_sample = set()
        for frontier in self._frontiers.values():
            source_indices_to_sample.update(frontier.get_source_indices_for_next_iteration())

        r = self._next_round
        rs = self._new_round_state(r, source_indices_to_sample)
        for topo_idx, lop in enumerate(self._lops):
            frontier = self._frontiers[lop]
            max_quality_op = self._get_max_quality_op(lop, self._frontiers, self._plan_stats)
            pairs = frontier.get_round_op_source_indices_pairs(source_indices_to_sample, max_quality_op)
            self._add_pairs(rs, topo_idx, pairs)
            rs.max_quality_op[topo_idx] = max_quality_op
            rs.planned[topo_idx] = True

        if all(len(p) == 0 for p in rs.pairs):
            return False  # nothing left to sample

        self._rounds[r] = rs
        self._next_round += 1
        self._tracer.emit("mark", name="round_start", round=r, t=self._tracer.now(), samples_drawn=self._samples_drawn,
                          n_sources=len(source_indices_to_sample))

        # dispatch every (topo_idx, source) whose input does not come from an upstream operator in this round
        for topo_idx in range(len(self._lops)):
            for source_indices in list(rs.pairs[topo_idx]):
                if topo_idx == 0 or source_indices not in rs.pairs[topo_idx - 1]:
                    self._dispatch(rs, topo_idx, source_indices)
        for topo_idx in range(len(self._lops)):
            self._check_lop_done(rs, topo_idx)
        return True

    def _new_round_state(self, r: int, source_indices: set) -> _RoundState:
        n = len(self._lops)
        return _RoundState(
            r=r, source_indices=set(source_indices), pairs=[{} for _ in range(n)], max_quality_op=[None] * n,
            gen=[defaultdict(int) for _ in range(n)], outstanding=[defaultdict(int) for _ in range(n)],
            results=[defaultdict(list) for _ in range(n)], forwarded=[{} for _ in range(n)],
            resolved=[set() for _ in range(n)], dispatched=[set() for _ in range(n)],
            processed_pending=[defaultdict(set) for _ in range(n)], executed_any=[False] * n,
            lop_done=[False] * n, planned=[False] * n, own_sources=[set() for _ in range(n)],
        )

    def _add_pairs(self, rs: _RoundState, topo_idx: int, pairs) -> list:
        """Adds (op, source_indices) pairs to the round; returns the source indices that got new pairs."""
        frontier = self._frontiers[self._lops[topo_idx]]
        added = []
        for op, source_indices in pairs:
            if source_indices is None:
                continue
            ops = rs.pairs[topo_idx].setdefault(source_indices, [])
            if op not in ops:
                ops.append(op)
                frontier.reserve(op, source_indices)
                if source_indices not in added:
                    added.append(source_indices)
        return added

    # ------------------------------------------------------------------ wave mode (exact overlapping rounds)
    def _wave_advance(self) -> None:
        n = len(self._lops)
        while not self._stop:
            if not self._rounds:
                if self._compute_termination_condition(0, 0.0) or not self._launch_round():
                    self._stop = True
                continue
            cur = self._rounds[self._next_round - 1]
            if cur.fully_planned:
                if not cur.done and not cur.lop_done[0]:
                    return
                if self._plan_has_no_pairs(cur):
                    self._stop = True
                    return
                # does the sequential MAB start round cur.r + 1? Upper bound on the samples drawn at the end of cur
                sampling_cost = self._plan_stats.get_total_cost_so_far()
                bound = self._samples_drawn + self._inflight_llm + self._planned_llm_calls()
                if self.sample_cost_budget is not None or self._compute_termination_condition(bound, sampling_cost):
                    if not cur.done:
                        return  # cannot decide yet: wait for the end of the round (as the sequential MAB)
                    if self._compute_termination_condition(self._samples_drawn, sampling_cost):
                        self._stop = True
                        return
                nxt = self._new_round_state(self._next_round, set())
                nxt.fully_planned = False
                self._rounds[nxt.r] = nxt
                self._next_round += 1
                self._tracer.emit("mark", name="round_start", round=nxt.r, t=self._tracer.now(),
                                  samples_drawn=self._samples_drawn, early=not cur.done)
                continue

            prev = self._rounds[cur.r - 1]
            progressed = False
            for topo_idx in range(n):
                if cur.planned[topo_idx]:
                    continue
                if not all(prev.lop_done[: topo_idx + 1]):
                    break
                self._wave_plan_op(cur, topo_idx)
                progressed = True
            if all(cur.planned):
                # every operator finished the previous round, so the round's record set is final
                cur.fully_planned = True
                for topo_idx in range(n):
                    self._check_lop_done(cur, topo_idx)
                continue
            if not progressed:
                return

    def _plan_has_no_pairs(self, rs: _RoundState) -> bool:
        return all(len(p) == 0 for p in rs.pairs)

    def _wave_feeding_pairs(self, rs: _RoundState, topo_idx: int, sources) -> list:
        """Pairs the sequential MAB adds for records sampled by other operators (cf.
        OpFrontier.get_round_op_source_indices_pairs): the max quality op plus frontier ops without samples."""
        frontier = self._frontiers[self._lops[topo_idx]]
        max_quality_op = rs.max_quality_op[topo_idx]
        pairs = []
        for source_indices in sorted(sources, key=str):
            if source_indices in rs.pairs[topo_idx] and source_indices in rs.own_sources[topo_idx]:
                continue
            pairs.append((max_quality_op, source_indices))
            for op in frontier.frontier_ops:
                if frontier.full_op_id_to_sources_processed[op.get_full_op_id()] == set() and op.get_full_op_id() != max_quality_op.get_full_op_id():
                    pairs.append((op, source_indices))
        return pairs

    def _wave_plan_op(self, rs: _RoundState, topo_idx: int) -> None:
        lop = self._lops[topo_idx]
        frontier = self._frontiers[lop]
        rs.max_quality_op[topo_idx] = self._get_max_quality_op(lop, self._frontiers, self._plan_stats)
        own = frontier._get_op_source_indices_pairs()
        own_sources = {s for _, s in own if s is not None}
        rs.own_sources[topo_idx] = own_sources
        rs.planned[topo_idx] = True
        added: dict[int, list] = defaultdict(list)
        added[topo_idx] += self._add_pairs(rs, topo_idx, own)
        # records already requested this round by upstream operators
        added[topo_idx] += self._add_pairs(rs, topo_idx, self._wave_feeding_pairs(rs, topo_idx, rs.source_indices - own_sources))
        # records newly requested by this operator must be produced by the (already planned) upstream operators
        new_sources = own_sources - rs.source_indices
        rs.source_indices |= new_sources
        for up in range(topo_idx):
            added[up] += self._add_pairs(rs, up, self._wave_feeding_pairs(rs, up, new_sources - rs.own_sources[up]))
        # dispatch in topological order: a pair runs once its input is available
        for k in sorted(added):
            for source_indices in added[k]:
                if k == 0 or source_indices not in rs.pairs[k - 1] or source_indices in rs.forwarded[k - 1]:
                    if source_indices not in rs.dispatched[k]:
                        self._dispatch(rs, k, source_indices)

    # ------------------------------------------------------------------ calls
    def _dispatch(self, rs: _RoundState, topo_idx: int, source_indices, provisional: bool = False) -> None:
        if source_indices not in rs.pairs[topo_idx]:
            return
        lop = self._lops[topo_idx]
        frontier = self._frontiers[lop]
        source_key = list(frontier.source_indices_to_inputs)[0]
        inputs = [x for x in frontier.source_indices_to_inputs[source_key].get(source_indices, []) if x is not None]
        ops = rs.pairs[topo_idx][source_indices]
        gen = rs.gen[topo_idx][source_indices]
        rs.outstanding[topo_idx][source_indices] = 0
        rs.dispatched[topo_idx].add(source_indices)
        if not inputs:
            # upstream filtered the record out (or produced nothing): release the reservation, resolve as empty
            for op in ops:
                frontier.unreserve(op, source_indices)
            self._resolve(rs, topo_idx, source_indices)
            return

        for op in ops:
            for input in inputs:
                rs.outstanding[topo_idx][source_indices] += 1
                key = self._cache_key(op, input)
                if key in self.cache:
                    record_set, _ = self.cache[key]
                    self._ready.append((rs.r, topo_idx, source_indices, op, input, record_set, None, gen, False))
                    continue
                if not self._is_llm_op(op):
                    self._submit(rs.r, topo_idx, source_indices, op, input, gen)
                    continue
                self._inflight_llm += 1  # committed: counts towards the budget bound even while deferred
                if self.adaptive and self._is_early(rs.r, provisional) and not self._has_room(op):
                    self._deferred.append((rs.r, topo_idx, self._deferred_seq, source_indices, op, input, gen, provisional))
                    self._deferred_seq += 1
                    self._n_deferred += 1
                    continue
                self._submit(rs.r, topo_idx, source_indices, op, input, gen)

    # ------------------------------------------------------------------ adaptive admission
    @staticmethod
    def _op_models(op: PhysicalOperator) -> list[str]:
        models = []
        for attr in ("model", "aggregator_model", "critic_model", "refine_model"):
            m = getattr(op, attr, None)
            if m is not None and hasattr(m, "model_id"):
                models.append(m.model_id)
        for m in getattr(op, "proposer_models", None) or []:
            if hasattr(m, "model_id"):
                models.append(m.model_id)
        return sorted(set(models))

    def _is_early(self, r: int, provisional: bool) -> bool:
        active = self._active_rounds()
        return provisional or (bool(active) and r > min(active))

    def _has_room(self, op: PhysicalOperator) -> bool:
        return all(self._running[m] < self._limit[m] for m in self._op_models(op))

    def _submit(self, r, topo_idx, source_indices, op, input, gen) -> None:
        if self._is_llm_op(op):
            for m in self._op_models(op):
                self._running[m] += 1
        t_submit = self._tracer.now()
        self._futures.add(self._pool.submit(self._run_call, r, topo_idx, source_indices, op, input, gen, t_submit))

    def _admit_deferred(self, force: bool = False) -> None:
        """Submit deferred early calls that have room (oldest round, most upstream first); stale ones are dropped."""
        if not self._deferred:
            return
        self._deferred.sort(key=lambda d: (d[0], d[1], d[2]))
        keep = []
        for d in self._deferred:
            r, topo_idx, _, source_indices, op, input, gen, provisional = d
            rs = self._rounds[r]
            if gen != rs.gen[topo_idx][source_indices]:
                self._inflight_llm -= 1  # superseded by a spec rollback before it ran
                continue
            if force or not self._is_early(r, provisional) or self._has_room(op):
                self._submit(r, topo_idx, source_indices, op, input, gen)
                force = False
            else:
                keep.append(d)
        self._deferred = keep

    def _update_limits(self, op: PhysicalOperator) -> None:
        for m in self._op_models(op):
            infl = self._monitor.inflation(m)
            if infl is None:
                continue
            if infl > ADAPTIVE_HIGH:
                self._limit[m] = max(1.0, self._limit[m] * ADAPTIVE_DECREASE)
            elif infl < ADAPTIVE_LOW:
                self._limit[m] = min(float(self.max_workers), self._limit[m] + ADAPTIVE_INCREASE)

    @staticmethod
    def _cache_key(op: PhysicalOperator, input) -> int:
        if isinstance(input, list):
            input = tuple(input)
        return hash(f"{op.get_full_op_id()}{hash(input)}")

    def _run_call(self, r, topo_idx, source_indices, op, input, gen, t_submit):
        """Runs in a worker thread: execute the operator on one input and score the output."""
        tracer = self._tracer
        t_start = tracer.now()
        record_set = op(input)
        t_end = tracer.now()
        record_set.input = input
        _, val_gen_stats = self._score_quality(self._validator, {source_indices: [(record_set, op)]})
        if tracer.enabled:
            tracer.call(t_submit=t_submit, t_start=t_start, t_end=t_end, record_set=record_set,
                        lop=self._lops[topo_idx], op=op.get_full_op_id(), op_name=op.op_name(), src=str(source_indices),
                        round=r, gen=gen, is_llm=self._is_llm_op(op), t_scored=tracer.now())
        return r, topo_idx, source_indices, op, input, record_set, val_gen_stats, gen, True

    def _on_call_done(self, r, topo_idx, source_indices, op, input, record_set: DataRecordSet, val_gen_stats, gen, is_new):
        rs = self._rounds[r]
        lop = self._lops[topo_idx]
        is_llm = self._is_llm_op(op)

        if is_new:
            if is_llm:
                for m in self._op_models(op):
                    self._running[m] -= 1
                if self.adaptive:
                    self._update_limits(op)
                self._inflight_llm -= 1
                self._samples_drawn += 1
                rs.new_samples += 1
                self.progress_manager.incr(lop, num_samples=1, total_cost=record_set.get_total_cost())
            self.cache[self._cache_key(op, input)] = (record_set, op)
            self._plan_stats.add_record_op_stats(lop, record_set.record_op_stats)
            if val_gen_stats is not None:
                self._plan_stats.add_validation_gen_stats(lop, val_gen_stats)
                self.progress_manager.incr_overall_progress_cost(val_gen_stats.cost_per_record)

        # every execution counts as a processed sample for the bandit, even if superseded
        rs.processed_pending[topo_idx][op.get_full_op_id()].add(source_indices)
        rs.executed_any[topo_idx] = True

        if gen != rs.gen[topo_idx][source_indices]:
            return  # superseded by a spec rollback: statistics kept, output not forwarded

        rs.results[topo_idx][source_indices].append((record_set, op))
        rs.outstanding[topo_idx][source_indices] -= 1

        if self.forwarding in ("stream", "spec") and source_indices not in rs.forwarded[topo_idx]:
            champion = rs.max_quality_op[topo_idx]
            ops = rs.pairs[topo_idx][source_indices]
            single_input = len(rs.results[topo_idx][source_indices]) + rs.outstanding[topo_idx][source_indices] == len(ops)
            champion_ran = champion is not None and any(o.get_full_op_id() == champion.get_full_op_id() for o in ops)
            is_champion = champion is not None and op.get_full_op_id() == champion.get_full_op_id()
            if single_input and (is_champion or not champion_ran) and rs.outstanding[topo_idx][source_indices] > 0:
                self._forward(rs, topo_idx, source_indices, [record_set], provisional=True)

        if rs.outstanding[topo_idx][source_indices] == 0:
            self._resolve(rs, topo_idx, source_indices)

    # ------------------------------------------------------------------ forwarding
    def _forward(self, rs: _RoundState, topo_idx: int, source_indices, record_sets: list[DataRecordSet], provisional: bool) -> None:
        rs.forwarded[topo_idx][source_indices] = record_sets[0] if len(record_sets) == 1 else None
        nxt = topo_idx + 1
        if nxt >= len(self._lops):
            return
        if record_sets:
            self._frontiers[self._lops[nxt]].update_inputs(self._lops[topo_idx], {source_indices: record_sets})
        self._tracer.emit("mark", name="forward", t=self._tracer.now(), round=rs.r, lop=self._lops[topo_idx],
                          src=str(source_indices), provisional=provisional)
        self._dispatch(rs, nxt, source_indices, provisional=provisional)

    def _resolve(self, rs: _RoundState, topo_idx: int, source_indices) -> None:
        """All calls of topo_idx on source_indices (current generation) are done."""
        record_sets = [record_set for record_set, _ in rs.results[topo_idx][source_indices]]
        nxt = topo_idx + 1
        already = source_indices in rs.forwarded[topo_idx]
        if not already:
            self._forward(rs, topo_idx, source_indices, record_sets, provisional=False)
        elif nxt < len(self._lops) and record_sets:
            best = self._frontiers[self._lops[topo_idx]].pick_highest_quality_output(record_sets)
            forwarded = rs.forwarded[topo_idx][source_indices]
            # keep the downstream input state consistent with the sequential version (best output) for later rounds
            self._frontiers[self._lops[nxt]].update_inputs(self._lops[topo_idx], {source_indices: record_sets})
            if self.forwarding == "spec" and not self._same_output(best, forwarded):
                self._rollback(rs, nxt, source_indices)
                self._dispatch(rs, nxt, source_indices)
        rs.resolved[topo_idx].add(source_indices)
        self._check_lop_done(rs, topo_idx)

    @staticmethod
    def _same_output(a: DataRecordSet | None, b: DataRecordSet | None) -> bool:
        if a is None or b is None:
            return a is b
        if len(a) != len(b):
            return False
        for ra, rb in zip(a, b):
            if ra._passed_operator != rb._passed_operator:
                return False
            if ra.to_json_str(bytes_to_str=True, sorted=True) != rb.to_json_str(bytes_to_str=True, sorted=True):
                return False
        return True

    def _rollback(self, rs: _RoundState, topo_idx: int, source_indices) -> None:
        """Invalidate the work on source_indices at topo_idx and every downstream operator (spec mode)."""
        self.num_rollbacks += 1
        self._tracer.emit("mark", name="rollback", t=self._tracer.now(), round=rs.r, lop=self._lops[topo_idx], src=str(source_indices))
        for k in range(topo_idx, len(self._lops)):
            if source_indices not in rs.pairs[k]:
                break
            rs.gen[k][source_indices] += 1
            rs.results[k][source_indices] = []
            rs.outstanding[k][source_indices] = 0
            rs.forwarded[k].pop(source_indices, None)
            rs.resolved[k].discard(source_indices)
            rs.dispatched[k].discard(source_indices)
            if rs.lop_done[k]:
                rs.lop_done[k] = False  # the operator gets another frontier update once the re-execution is done
        rs.done = False

    # ------------------------------------------------------------------ frontier updates
    def _check_lop_done(self, rs: _RoundState, topo_idx: int) -> None:
        if not rs.fully_planned or rs.lop_done[topo_idx] or not set(rs.pairs[topo_idx]).issubset(rs.resolved[topo_idx]):
            return
        rs.lop_done[topo_idx] = True
        lop = self._lops[topo_idx]
        if rs.executed_any[topo_idx]:
            processed = {op_id: set(srcs) for op_id, srcs in rs.processed_pending[topo_idx].items()}
            rs.processed_pending[topo_idx] = defaultdict(set)
            with self._tracer.phase("update_frontier", lop=lop, round=rs.r):
                self._frontiers[lop].update_frontier(lop, self._plan_stats, processed)
            self._tracer.emit("mark", name="frontier", lop=lop, round=rs.r, t=self._tracer.now(),
                              frontier=[op.get_full_op_id() for op in self._frontiers[lop].get_frontier_ops()])
            if isinstance(self._op_sets[topo_idx][0], NonLLMFilter) and topo_idx + 1 < len(self._lops):
                source_indices_to_record_sets = {
                    s: [rset for rset, _ in tuples] for s, tuples in rs.results[topo_idx].items() if tuples
                }
                self._remove_filtered_records_from_downstream_ops(topo_idx, self._plan, self._frontiers, source_indices_to_record_sets)
        if all(rs.lop_done):
            rs.done = True
            # as in the sequential MAB: a round without new samples leaves the state unchanged, stop launching rounds
            # (wave mode starts the next round early, so the empty round need not be the latest one; that next round
            # sees the same state and draws nothing either)
            if rs.new_samples == 0 and (self.wave or rs.r == self._next_round - 1):
                self._stop = True
            self._tracer.emit("mark", name="round_done", round=rs.r, t=self._tracer.now(), samples_drawn=self._samples_drawn)
