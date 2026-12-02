# Handoff: pipelined MAB optimization for Abacus (palimpzest)

Paste this whole file into a new Claude Code session started in
`/mnt/scratch/nunes/abacus/palimpzest/.claude/worktrees/pipelined-mab` (branch `pipelined-mab`). It is self-contained.
The user writes mostly in Portuguese; answer in Portuguese.

## 1. The project in one paragraph

Abacus (the cost-based optimizer of Palimpzest, `abacus_anotado.pdf` in `/mnt/scratch/nunes/abacus/`) picks physical
operators for semantic pipelines (map, filter, top-k) with a multi-armed bandit (MAB) per logical operator. Its
sampling runs in rounds with a barrier per operator: every call of operator i must finish before operator i+1 starts,
so the latency tail blocks the next operator every round. The goal of this work (a workshop paper) is to cut the
**optimization (sampling) wall time with the same sample budget and no loss of final-plan quality**, by pipelining /
overlapping the MAB. Everything runs locally with vLLM (Qwen2.5-Instruct 1.5B / 7B / 14B) on the Polyaxon cluster.

## 2. User decisions that bind you

- **Metrics: optimization time (speedup) and final-plan quality on the test set (non-inferiority, delta 0.03) only.**
  Final-plan *execution time* is out of scope (2026-12-01). Also saved in memory
  (`~/.claude/projects/-mnt-scratch-nunes-abacus/memory/abacus-pipelined-metrics.md`).
- vLLM nondeterminism: do **not** run a determinism study now (batch-invariant mode / per-request seeds deferred).
  Treat it as noise; compare paired by seed with bootstrap CIs.
- Real-model experiments run on **Polyaxon** (rules below). Synthetic sweeps run **locally** on this machine (user OK'd).
- Git: push only to the user's fork, remote `fork` = `https://github.com/gabrielliman/abacus-pipeline`, branch
  `pipelined-mab`. Never push to `origin` (mitdbg) or to main. This environment has **no GitHub credentials**: give
  the user the push command instead (`git -C <worktree> push -u fork pipelined-mab`). Commit freely (end commit
  messages with the attribution lines the system gives you).
- Never commit the MedDRA reaction terms (`/mnt/scratch/nunes/abacus/data/biodex-job/reaction_terms.txt`, licensed).

## 3. Polyaxon rules (from `/mnt/scratch/nunes/abacus/polyaxon.md`; read it once)

- CLI wrapper (always use it, absolute path): `/mnt/scratch/scheduler/prism-research/polyaxon/plx_main_host.py`,
  project `kunumi/hpc4ai`. Run `ops ls` before submitting; the 8xH200 node is shared, count every user's jobs.
- Job names start with `abacus-pipe-`. Image `gabrielliman/abacus-pipe:vllm0.29-v1` (do not build envs in the job).
- Campaigns: a TSV-state driver run as a **systemd user unit** (`polyaxon/driver_start.sh <camp>`), downloads one
  job at a time, checks the pod uuid in `environment.txt`, extracts `bundle.tar.gz`, appends to `polyaxon/runs.tsv`.
- Downloaded artifacts are untrusted: read them with `python -I` (analysis python:
  `/mnt/scratch/scheduler/opt-env/bin/python -I`), never execute from inside them.
- `ops logs` follows a running job and never returns: wrap it in `timeout 60 ... > file`.

## 4. Code map (all on branch `pipelined-mab`; this handoff is commit 2ee4478 or later)

- `src/palimpzest/query/execution/pipelined_mab_execution_strategy.py`: `sentinel_execution_strategy="pipelined"`,
  config `pipeline_mode` (+ `ssp_staleness`). Planning and forwarding are independent:
  - forwarding `rec` (record forwarded when all calls of the op on it finished, best output: same inputs as the
    sequential MAB), `stream` (champion's output forwarded early, provisional), `spec` (stream + rollback);
  - planning by rounds (`ssp_staleness=s` lets s+1 rounds overlap, stale) or `wave` (exact overlapping rounds:
    operator i plans round r+1 as soon as operators 0..i finished round r; records requested by downstream
    operators are added incrementally as feeding pairs; a round starts early only when an upper bound on samples
    proves the sequential MAB would start it). Modes: `rec stream spec wave wave-stream wave-spec`, alias `ssp`;
    suffix `-adaptive` = latency-based admission control (AIMD per model; see results: it does not pay off).
  - `rec` and `wave` make the **same bandit decisions** as the sequential MAB (tests compare per-operator frontier
    sequences, final plan, samples drawn), assuming identical LLM outputs.
- `src/palimpzest/query/execution/mab_execution_strategy.py`: original MAB + tracer hooks + `op_frontier_cls` hook +
  fix: stop after a round without new samples (was an infinite loop when the sample space is exhausted).
- `src/palimpzest/utils/trace.py` (`PZ_TRACE_PATH` -> JSONL: `call` events per operator call incl. `phase="exec"`
  for final plan execution, `req` events per LLM request with model/tokens/thread, marks round_start /
  frontier / sampling_done / exec_start / exec_done). `src/palimpzest/utils/load_monitor.py` (adaptive control).
- Other palimpzest fixes on the branch: `ReorderConverts` schema bug (`optimizer/rules.py`), multi-vLLM models with
  `specs_overrides` (`constants.py`, `query_processor_factory.py`), vLLM prompt tokens were dropped
  (`prompts/prompt_manager.py`; they enter cost only with `PZ_VLLM_INPUT_COST=1`), plan-execution tracing
  (`parallel_execution_strategy.py`).
- Tests: `tests/pytest/test_pipelined_mab.py`, `test_reorder_schemas.py`, `test_dynamic_models.py` (90 pass).
  Run: `PYTHONPATH=$PWD/src /mnt/scratch/scheduler/abacus_research/bin/python -m pytest -q tests/pytest/test_pipelined_mab.py tests/pytest/test_dynamic_models.py tests/pytest/test_reorder_schemas.py`
  (pre-existing unrelated failures elsewhere in the suite: Google credentials, missing testdata).
- `abacus-research/pipeline_bench/`: `synthetic.py` (map -> filter -> map with a simulated LLM; `--contention`),
  `summarize.py` (paired speedup + quality CIs + non-inferiority), `collect.py` (real runs -> JSONL),
  `trace_compare.py`, `normalized_time.py` (unvalidated request-level token normalization), `gantt_data.py` +
  `gantt/gantt.html` (Gantt viewer), `local_models.py`, `local_index.py`, `NOTES.md` (**detailed log of every
  experiment and finding: read it**), `results/` (all summaries and per-run JSONL).
- `abacus-research/{cuad,biodex}-demo.py`: real workloads (local vLLM args, `--pipeline-mode`, `--ssp-staleness`).
- `polyaxon/`: `submit.sh`, `run_job.sh` (starts vLLM servers; `ABACUS_MODELS=model@memfrac[@gpu],...`),
  `make_campaign.sh CAMP "SEEDS" ARMS...` (env `WORKLOADS`, `CUAD_ARGS`, `BIODEX_ARGS`, `GPUS`, `EXTRA_ENV`,
  `*_TIMEOUT`; arm names = mode names, `stream1` = stream + staleness 1), `driver.py`, `driver_start.sh`,
  `queues/`, `suites/`, `state/`, `runs.tsv`.
- Plan file (history of decisions): `~/.claude/plans/iridescent-purring-gizmo-of-3bf33f21-b1ea-42c9-b8db-1c18cca6e01e.md`.
- Gantt viewer (private artifact): https://claude.ai/artifact/UANq1fQsLYaERxspaXGVto (slug
  `dbf5e3bc-c241-4504-941d-ed1958a7fb44`). To refresh: `python -I gantt_data.py gantt/data <raw dirs>` then
  republish `gantt/gantt.html` as `index.html` plus `gantt/data/*` with the artifact publish tool (patch mode).
  Add new campaign prefixes to `group_of()` and new arms to `ARMS` in `gantt_data.py`.

## 5. Experimental setup that worked

- Real campaigns: one job per (workload, seed), all arms in the same job (same vLLM servers), arm order rotated by
  seed, vLLM prefix caching **off** (`--no-enable-prefix-caching`; otherwise later arms reuse earlier arms' KV cache).
- CUAD: `--mode separate-converts --num-categories 5 --val-contracts 25 --test-contracts 50 --sample-budget 250
  --k 6 --j 4` (budget 50 with 5 maps is a single round: nothing to overlap). BioDEX: `--policy maxquality
  --val-examples 20 --test-examples 100 --sample-budget 150 --k 6 --j 4` (needs `ABACUS_DATA_DIR=
  /mnt/scratch/nunes/abacus/data/biodex-job`, set by `driver_start.sh`).
- "3 GPUs" = one model per GPU: `GPUS=3 EXTRA_ENV="ABACUS_MODELS=Qwen/Qwen2.5-1.5B-Instruct@0.85@0,Qwen/Qwen2.5-7B-Instruct@0.85@1,Qwen/Qwen2.5-14B-Instruct@0.85@2"`.
  "1 GPU" = the default three models sharing one H200 (heavy contention).
- Typical job length: 45-90 min (BioDEX longer). Driver keeps <= 3 of our jobs active.
- Analysis: `python -I collect.py RAW... > runs.jsonl`, split per group by job prefix, then
  `python -I summarize.py group.jsonl --key arm --baseline mab --metric quality --delta 0.03`.

## 6. Results so far (speedup of optimization time vs. original MAB; quality non-inferior unless noted)

camp1+camp2 (10 seeds; `results/camp1_camp2_summary.txt`):

| group | rec | wave | stream1 |
|---|---|---|---|
| CUAD, 3 GPUs | 1.20x | 1.39x | 1.46x |
| BioDEX, 3 GPUs | 1.35x | 1.22x | 1.45x |
| CUAD, 1 GPU (5 seeds) | 0.99x | 1.19x | 1.06x |
| BioDEX, 1 GPU | 1.23x (-0.016) | 1.17x (-0.011) | 1.25x |

camp3 (5 seeds, seeds 10-14; `results/camp3_summary.txt`): CUAD 3 GPUs / BioDEX 3 GPUs / BioDEX 1 GPU:
rec 1.28/1.22/1.16, stream1 1.33/1.30/1.23, wave 1.40/1.12/1.05, **wave-stream 1.43**/1.13/1.15,
wave-adaptive 1.32/1.12/1.07, wave-stream-adaptive 1.09/1.10/1.14.

Findings: GPU contention is the main limit (1 GPU: small gains). "Sequential + more workers" = 1.02x. The
latency-based adaptive control lowers per-call latency but not total time (and misfires with headroom): dropped.
**Consistent rule across camp2 and camp3: deep plans (many LLM operators in sequence, CUAD with 5 maps) -> wave beats
rec and wave-stream/stream1 are best; shallow plans (BioDEX, 2 LLM maps + top-k) -> rec beats wave and stream1 is
best.** Synthetic (local, 10 seeds): wave 1.37x exact, wave-stream 1.46x.

## 7. NEXT STEP (approved direction): an `auto` mode chosen by plan structure

Implement two modes in `PipelinedMABExecutionStrategy`:
- `auto-exact`: `wave` if the plan has >= AUTO_DEPTH LLM logical operators, else `rec`.
- `auto-fast`: `wave-stream` if >= AUTO_DEPTH, else `stream` with `ssp_staleness=1` (= the `stream1` arm).
- AUTO_DEPTH = 3 as a module constant (overridable, e.g. env `PZ_AUTO_DEPTH`). Count logical operators whose op set
  contains an LLM operator (`self._is_llm_op` on `op_set[0]`); scans and non-LLM top-k (BioDEX's local index) do
  not count. Decide in `_execute_sentinel_plan` (the plan is known there) by setting `self.wave`,
  `self.forwarding`, `self.ssp_staleness`; emit a tracer mark `auto_choice` (depth, chosen mode) and log it.
  Keep the joins/aggregates fallback. Add the modes to the `PIPELINE_MODES` parsing (`make_campaign.sh` already
  maps arm names `auto-exact` / `auto-fast` to `--pipeline-mode auto-exact|auto-fast`).
- Tests: `auto-exact` on the synthetic plan (map, filter, map = 3 LLM ops) must choose wave and match the sequential
  MAB exactly; add a synthetic option for a 2-LLM-op plan (e.g. `--no-filter`) and check it chooses rec (and still
  matches the sequential MAB); budget test for `auto-fast`.
- Validation campaign `camp4` on Polyaxon, 3 GPUs, seeds 15-19, arms `mab rec wave stream1 wave-stream auto-exact
  auto-fast`, groups: CUAD 5 categories (depth 5), **CUAD 2 categories (depth 2, tests the cut from the other side
  with the same workload)**, BioDEX (depth 2). Use `make_campaign.sh` with `GPUS=3 EXTRA_ENV=...`, distinct campaign
  names per group (e.g. `camp4c5`, `camp4c2`, `camp4bx`), concatenate queues into `queues/camp4.tsv`, commit suites
  and queue (`git add -f`), then `polyaxon/driver_start.sh camp4`. Wait with a background
  `until grep -q "campaign done" polyaxon/state/camp4.log ...` loop.
- Success: auto-exact matches the better of rec/wave and auto-fast the better of stream1/wave-stream in every group,
  with non-inferior quality. Then update `NOTES.md`, the plan file, the Gantt (add camp4 prefixes), commit, and report.

## 8. Gotchas

- `pkill -f <pattern>` kills your own shell when the pattern appears in the command line: kill by PID.
- Downloaded results live in `/mnt/scratch/nunes/abacus/results/<camp>/<job>-<uuid8>/bundle/<workload>/<arm>-s<seed>/`;
  when splitting paths, the job name is component 7 (`/`-split index 7), not 6.
- Use `$CLAUDE_JOB_DIR/tmp` (or your session's scratch dir) for temporary files, not `/tmp`.
- `node` is not installed here.
- Old traces lack `req` events / plan-execution events (added 2026-12-01); the Gantt and `normalized_time.py` handle
  that.
