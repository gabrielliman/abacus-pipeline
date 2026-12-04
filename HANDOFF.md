# Handoff: pipelined MAB optimization for Abacus (palimpzest)

Paste this whole file into a new Claude Code session started in
`/mnt/scratch/nunes/abacus/palimpzest/.claude/worktrees/pipelined-mab` (branch `pipelined-mab`). It is self-contained.
The user writes mostly in Portuguese; answer in Portuguese. Section 8 is the operation plan to execute.

## 1. The project in one paragraph

Abacus (the cost-based optimizer of Palimpzest, `abacus_anotado.pdf` in `/mnt/scratch/nunes/abacus/`) picks physical
operators for semantic pipelines (map, filter, top-k) with a multi-armed bandit (MAB) per logical operator. Its
sampling runs in rounds with a barrier per operator: every call of operator i must finish before operator i+1 starts,
so the latency tail blocks the next operator every round. The goal (a workshop paper) is to cut the
**optimization (sampling) wall time with the same sample budget and no loss of final-plan quality**, by pipelining /
overlapping the MAB. Everything runs locally with vLLM (Qwen2.5-Instruct 1.5B / 7B / 14B) on the Polyaxon cluster.

## 2. User decisions that bind you

- **Metrics: optimization time (speedup) and final-plan quality on the test set (non-inferiority, delta 0.03) only.**
  Final-plan *execution time* is out of scope. Also in memory
  (`~/.claude/projects/-mnt-scratch-nunes-abacus/memory/abacus-pipelined-metrics.md`).
- vLLM nondeterminism: no determinism study (batch-invariant mode / per-request seeds deferred). Treat it as noise;
  compare paired by seed with bootstrap CIs. The record/replay of phase 1 below is a different thing (vLLM is taken
  out of the loop) and was approved as part of the plan.
- Real-model experiments run on **Polyaxon** (rules below). Synthetic sweeps run **locally** (user OK'd).
- Git: push only to the user's fork, remote `fork` = `https://github.com/gabrielliman/abacus-pipeline`, branch
  `pipelined-mab`. Never push to `origin` (mitdbg) or to main. This environment has **no GitHub credentials**: give
  the user the push command (`git -C <worktree> push -u fork pipelined-mab`). Commit freely (end commit messages
  with the attribution lines the system gives you).
- Never commit the MedDRA reaction terms (`/mnt/scratch/nunes/abacus/data/biodex-job/reaction_terms.txt`, licensed).
- The user wants plans and handoffs **without time estimates**.

## 3. Why only CUAD and BioDEX

The Abacus paper has three workloads with labeled validators (no LLM judge needed): CUAD, BioDEX and MMQA.
- **MMQA-complex** (`abacus-research/mmqa-complex-demo.py:543-585`) has `sem_join`s and relational joins; the
  pipelined strategy only handles linear plans and falls back to the sequential MAB on joins/aggregates, so there is
  nothing to measure. Extending pipelining to joins was left as "last, only if time allows".
- **MMQA simple** (`mmqa-demo.py`) is linear but has three top-k and a single LLM map (depth 1), and the map takes
  images, which the text-only Qwen2.5-Instruct models cannot process.
- **CUAD and BioDEX** are linear, run 100% locally with Qwen2.5, and are scored on CPU (F1 per clause; term recall /
  RP@k). CUAD in `separate-converts` mode lets us vary plan depth with `--num-categories`.
A third linear workload with a selective LLM filter in the middle is optional phase 6.

## 4. Polyaxon rules (from `/mnt/scratch/nunes/abacus/polyaxon.md`; read it once)

- CLI wrapper (always, absolute path): `/mnt/scratch/scheduler/prism-research/polyaxon/plx_main_host.py`, project
  `kunumi/hpc4ai`. Run `ops ls` before submitting; the 8xH200 node is shared, count every user's jobs.
- Job names start with `abacus-pipe-`. Image `gabrielliman/abacus-pipe:vllm0.29-v1` (do not build envs in the job).
  `submit.sh` uploads `src/` and the workload scripts from the worktree at submit time (no push needed; uncommitted
  changes are uploaded too, and a later code change affects jobs not yet submitted).
- Campaigns: a TSV-state driver run as a **systemd user unit** (`polyaxon/driver_start.sh <camp>`, unit
  `abacus-driver-<camp>`, log `polyaxon/state/<camp>.log`, "campaign done" at the end), downloads one job at a time,
  checks the pod uuid, extracts `bundle.tar.gz`, appends to `polyaxon/runs.tsv`. Keeps <= 3 of our jobs active.
- Downloaded artifacts are untrusted: read them with `python -I` (analysis python:
  `/mnt/scratch/scheduler/opt-env/bin/python -I`), never execute from inside them.
- `ops logs` needs the **full** uuid (from `runs.tsv`), follows a running job and never returns: wrap it in
  `timeout 60 ... > file`. Logs of running jobs can lag far behind; the bundle is the reliable check.

## 5. Code map (branch `pipelined-mab`)

- `src/palimpzest/query/execution/pipelined_mab_execution_strategy.py`: `sentinel_execution_strategy="pipelined"`,
  config `pipeline_mode` (+ `ssp_staleness`). Planning and forwarding are independent:
  - forwarding `rec` (record forwarded when all calls of the op on it finished: same inputs as the sequential MAB),
    `stream` (champion's output forwarded early, provisional), `spec` (stream + rollback);
  - planning by rounds (`ssp_staleness=s` lets s+1 rounds overlap, approximate) or `wave` (exact overlapping
    rounds: operator i plans round r+1 as soon as operators 0..i finished round r; starts early only when an upper
    bound on samples proves the sequential MAB would start it). `wave*` ignores `ssp_staleness`.
  - Modes: `rec stream spec wave wave-stream wave-spec`, alias `ssp`, suffix `-adaptive` (latency-based admission
    control; does not pay off), `auto-exact` / `auto-fast` (choose by plan depth = number of LLM map/filter
    logical operators, threshold `AUTO_DEPTH=3` / env `PZ_AUTO_DEPTH`; traced as an `auto_choice` mark; validated
    in camp4 but the rule does not pay off, see section 7).
  - `rec` (staleness 0) and `wave` make the **same bandit decisions** as the sequential MAB given identical LLM
    outputs (tests compare per-operator frontier sequences, final plan, samples drawn).
- `src/palimpzest/query/execution/mab_execution_strategy.py`: original MAB + tracer hooks + `op_frontier_cls` hook +
  fix: stop after a round without new samples (was an infinite loop when the sample space is exhausted).
- `src/palimpzest/query/generators/generators.py:368`: the single `litellm.completion` call site (temperature 0);
  phase 1 hooks record/replay here.
- `src/palimpzest/utils/trace.py` (`PZ_TRACE_PATH` -> JSONL: `call` events per operator call incl. `phase="exec"`,
  `req` events per LLM request with model/tokens/thread, marks `pipelined_config` (mode + real staleness),
  `auto_choice`, round_start / frontier / sampling_done / exec_start / exec_done). `utils/load_monitor.py`.
- Other palimpzest fixes: `ReorderConverts` schema bug (`optimizer/rules.py`), multi-vLLM models with
  `specs_overrides`, vLLM prompt tokens were dropped (`prompts/prompt_manager.py`; cost only with
  `PZ_VLLM_INPUT_COST=1`), plan-execution tracing (`parallel_execution_strategy.py`).
- Tests: `tests/pytest/test_pipelined_mab.py` (incl. auto modes, `--no-filter` depth-2 plan),
  `test_reorder_schemas.py`, `test_dynamic_models.py` (98 pass, 3 skipped). Run:
  `PYTHONPATH=$PWD/src /mnt/scratch/scheduler/abacus_research/bin/python -m pytest -q tests/pytest/test_pipelined_mab.py tests/pytest/test_dynamic_models.py tests/pytest/test_reorder_schemas.py`
- `abacus-research/pipeline_bench/`: `synthetic.py` (map -> filter -> map with a simulated LLM; `--contention`,
  `--no-filter`), `summarize.py` (paired speedup + quality CIs + non-inferiority), `collect.py` (real runs -> JSONL,
  incl. `auto_choice` / `plan_depth`; skips partial `outputs/` copies), `budget_usage.py` (samples, overshoot,
  rounds, cost and samples vs mab), `local_models.py` (**`--ssp-staleness` default is now 0**), `trace_compare.py`,
  `normalized_time.py`, `gantt_data.py` + `gantt/gantt.html`, `local_index.py`, `NOTES.md` (**detailed log of every
  experiment and finding: read it**), `results/` (summaries and per-run JSONL of camp1-camp4 and synthetic sweeps).
- `abacus-research/{cuad,biodex}-demo.py`: real workloads (local vLLM args, `--pipeline-mode`, `--ssp-staleness`).
- `polyaxon/`: `submit.sh`, `run_job.sh` (`ABACUS_MODELS=model@memfrac[@gpu],...`), `make_campaign.sh CAMP "SEEDS"
  ARMS...` (env `WORKLOADS`, `CUAD_ARGS`, `BIODEX_ARGS`, `GPUS`, `EXTRA_ENV`, `*_TIMEOUT`; arm names: `mab`,
  `mabw256`, any mode name, `<mode><s>` = mode + staleness s, e.g. `stream1`, `rec1`), `driver.py`,
  `driver_start.sh`, `queues/`, `suites/`, `state/`, `runs.tsv` (git revision of every job).
- Plan history: `~/.claude/plans/iridescent-purring-gizmo-of-3bf33f21-b1ea-42c9-b8db-1c18cca6e01e.md`.
- Gantt viewer (private artifact): https://claude.ai/artifact/UANq1fQsLYaERxspaXGVto (slug
  `dbf5e3bc-c241-4504-941d-ed1958a7fb44`). Refresh: `python -I gantt_data.py <new dir> <campaign dirs...>` (it
  rebuilds `index.json` from the dirs given, so pass all campaigns), replace `gantt/data`, republish
  `gantt/gantt.html` as `index.html` plus `data/*` with the artifact publish tool (patch mode). Add new campaign
  prefixes to `group_of()` and new arms to `ARMS`. Real-campaign `rec` runs are labeled `rec1` from the trace.

## 6. Experimental setup that worked

- One job per (workload, seed), all arms in the same job (same vLLM servers), arm order rotated by seed, vLLM
  prefix caching **off** (`--no-enable-prefix-caching`).
- CUAD: `--mode separate-converts --num-categories 5 --val-contracts 25 --test-contracts 50 --sample-budget 250
  --k 6 --j 4 --vllm-max-tokens 1024` (budget 50 with 5 maps is a single round). BioDEX: `--policy maxquality
  --val-examples 20 --test-examples 100 --sample-budget 150 --k 6 --j 4 --vllm-max-tokens 1024` (needs
  `ABACUS_DATA_DIR=/mnt/scratch/nunes/abacus/data/biodex-job`, set by `driver_start.sh`).
- "3 GPUs" = one model per GPU: `GPUS=3 EXTRA_ENV="ABACUS_MODELS=Qwen/Qwen2.5-1.5B-Instruct@0.85@0,Qwen/Qwen2.5-7B-Instruct@0.85@1,Qwen/Qwen2.5-14B-Instruct@0.85@2"`,
  timeouts `CUAD_TIMEOUT=14400 BIODEX_TIMEOUT=18000`. "1 GPU" = the three models sharing one H200.
- Several groups in one campaign: one `make_campaign.sh` call per group (distinct names), then interleave the
  queues by seed (`paste -d'\n' a.tsv b.tsv c.tsv > queues/<camp>.tsv`), `git add -f` suites and queue, commit,
  `polyaxon/driver_start.sh <camp>`. Wait with a background `until grep -q "campaign done" ...` loop.
- Analysis: `python -I collect.py <results dir> > runs.jsonl`, split per group by job prefix, then
  `python -I summarize.py group.jsonl --key arm --baseline mab --metric quality --delta 0.03`.

## 7. Results so far (speedup of optimization time vs. original MAB)

**Label error found on 2026-12-02:** `local_models.py` had `--ssp-staleness` default 1 and the demos pass it whenever
`--pipeline-mode` is set, so the arm called `rec` in **every** real campaign (camp1-camp4) ran as `rec1` (rec +
staleness 1, overlapping rounds, approximate). `wave`, `wave-stream` (ignore staleness) and `stream1` (asks for 1)
are correct. The default is now 0. Read old "rec" as `rec1`; the summary files carry a note.

camp4 (3 GPUs, seeds 15-19; `results/camp4_summary.txt`):

| group (depth) | exact rec (auto-exact) | wave | rec1 | stream1 | wave-stream | auto-fast |
|---|---|---|---|---|---|---|
| CUAD 5 cat. (5) | (auto-exact = wave) 1.29x | 1.33x | 1.29x | 1.38x | 1.39x | 1.35x |
| CUAD 2 cat. (2) | 1.07x | 1.29x | 1.57x | 1.68x | 1.31x | 1.55x |
| BioDEX (2) | 0.96x | 1.24x | 1.29x | 1.52x | 1.22x | 1.31x |

Findings:
- Exact `rec` gives no speedup; among exact modes `wave` wins at every depth (also synthetic: rec 1.03x, wave
  1.35x). `stream1` is best or tied everywhere. The depth-based `auto` rule does not pay off.
- Contention is the main limit: with 1 GPU for 3 models the gains shrink (camp1-camp3). "Sequential + 256
  workers" (`mabw256`) = 1.02-1.03x (only measured with 1 GPU). Latency-based adaptive control dropped.
- Noise floor: identical configurations (`auto-fast` vs `stream1` on shallow plans) differ by up to ~1.3x on one
  seed because vLLM nondeterminism sends the bandit down different paths (different model mix).
- Budget usage (`budget_usage.py`): with the same budget all strategies draw the same samples and cost as `mab`
  (+/-5% mostly, +/-10% worst), except `spec` (rollbacks count: +6% BioDEX, +72% CUAD budget 50). On CUAD 5 cat.,
  `rec1`/`stream1` overshoot ~6-8% more (one extra round already started). The original MAB itself overshoots
  2-15%, and with CUAD budget 50 everyone drew 120 samples (round 0 alone exceeds it).
- Speedup vs budget size: partial evidence only. Budget 50 (one round): wave 0.89x, rec1 0.92x, stream 1.20x.
  Synthetic budgets 60 vs 150: flat (wave 1.34 -> 1.37x, stream1 1.75 -> 1.74x).
- Quality: no mean loss above 0.015; with n=5 some arms fail non-inferiority on CI width alone.

## 8. Operation plan (approved; execute in order, respecting the gates)

Thesis to support: overlapping the Abacus MAB cuts optimization time by 1.2-1.7x **with the same sample budget** and
no quality loss; there is an exact variant (`wave`) and a faster approximate one (`stream1`); the gain grows with plan
depth and latency tail and shrinks when the GPU saturates.

| claim | evidence | phase |
|---|---|---|
| speedup with non-inferior quality | main table, >= 10 seeds per group | 0, 5 |
| `wave` is exact with real models | replay: same decisions as the MAB | 1, 4 |
| how far `stream1` / `rec1` drift from the MAB, separate from noise | replay | 1, 4 |
| same budget: same samples and cost; bounded overshoot | budget usage table | 0, 3 |
| how the gain varies with the budget; how much more quality in the same time | budget sweep (iso-time) | 3 |
| where the gain comes from (depth, tail, contention) | synthetic sweep + critical-path model | 2 |
| not just concurrency | `mabw256` baseline | 5 |

Arm names going forward: `mab`, `mabw256`, `rec` (exact), `rec1`, `wave`, `stream1`. The others (`spec`,
`wave-stream`, adaptive, `auto`) are "variants that do not pay off".

### Phase 0: consolidate existing data (local)

camp1g3 to camp4 can be pooled: between those revisions the code of `mab`, `wave`, `stream1` and `rec` did not
change (151690a only renamed `pipeline_mode` to `wave`/`forwarding` and added the load monitor, same in every arm;
6c2405a and 75c01fe only add tracing; the auto modes do not touch the others).
1. `pool.py`: merge `results/camp*_runs.jsonl`, rename `rec` -> `rec1` (and `auto-exact` on shallow groups ->
   `rec`), map jobs to identical-configuration groups: CUAD 5 cat./3 GPUs, CUAD 2 cat./3 GPUs, BioDEX/3 GPUs,
   BioDEX/1 GPU, CUAD 5 cat./1 GPU, CUAD budget 50/1 GPU. Check first: some camp1-bx (1 GPU) jobs ran at revisions
   before 1b13543 (stop without new samples) and e6c96fc (prompt tokens); exclude any run affected.
2. `summarize.py` per group and `budget_usage.py`.
3. Seeds after pooling (to confirm): CUAD5/3GPU 20, BioDEX/3GPU 20, BioDEX/1GPU 15, CUAD2/3GPU 5, CUAD5/1GPU 5;
   exact `rec` only 5 seeds and only in shallow groups; `mabw256` only with 1 GPU.
- Output: `results/pooled_summary.txt`, `results/budget_usage.txt`.
- Gate: decides which groups phase 5 completes (target >= 10 seeds per group for `mab rec rec1 wave stream1`).

### Phase 1: record and replay of LLM responses (local + one smoke job)

Goal: take vLLM nondeterminism out of decision comparisons.
1. Hook at `generators.py:368`:
   - `PZ_LLM_RECORD=<dir>`: per request `{key, model, response, latency, in_tok, out_tok}` with
     `key = sha256(model, messages, completion_kwargs)`, JSONL, one file per arm; store only the hash, not the
     prompt.
   - `PZ_LLM_REPLAY=<file(s)>`: serve the recorded response (optionally sleep the recorded latency times
     `PZ_REPLAY_TIME_SCALE`, default 0); a missing key is a "miss", counted in the trace and answered by vLLM if a
     server is configured, otherwise an error.
2. Tests: record and replay the synthetic workload; replaying `mab` reproduces `mab` exactly (frontiers, plan,
   samples).
3. Turn `PZ_LLM_RECORD` on in every arm of the phase 3 and phase 5 campaigns (via `EXTRA_ENV`; check that
   `run_job.sh` puts the record dir inside the bundle).
- Gate: tests pass and one Polyaxon smoke job with recording on succeeds (files in the bundle, timing unchanged)
  before launching phase 3.

### Phase 2: synthetic sweep, depth x latency tail (local; can run during phase 3)

1. `synthetic.py`: `--depth N` (chain of N maps, each depending on the previous; filter optional),
   `--sigma-scale` (multiplies the lognormal sigma); `--contention` exists.
2. Main grid (budget 150, no contention): depth {2, 3, 5, 8} x sigma {0.3, 0.6, 1.0, 1.5} x arms
   `mab rec rec1 wave stream1` x 10 seeds.
3. Slices: contention {0, 0.5, 1.0} at depth 5 / sigma 1.0; budget {30, 60, 150, 300, 600} at depth 3 and 5.
4. Critical-path model: the sequential MAB pays, per round, the sum over operators of the max latency of the
   round; `wave` pays roughly the slowest operator plus pipeline fill; `stream1` also removes the per-record
   barrier. Predict speedup from trace latencies and compare with the measured one.
- Output: speedup heat map (depth, sigma) per arm; speedup vs contention; predicted vs measured.
- Criterion: the model follows the trend (median error < 15%); otherwise report the measurements without it.

### Phase 3: budget sweep on real models (cluster, camp5)

- CUAD 5 cat., 3 GPUs: budgets 100, 500, 1000 (250 comes from the pool), arms `mab wave stream1 rec1`, seeds
  20-24; campaigns `camp5c100`, `camp5c500`, `camp5c1000` (set `--sample-budget` in `CUAD_ARGS`).
- BioDEX, 3 GPUs: budgets 75 and 300 (150 from the pool), same arms and seeds; `camp5bx75`, `camp5bx300`.
- Recording on (phase 1). Add the new prefixes to `gantt_data.py` `group_of()`.
- Analyses:
  1. Speedup vs budget per arm, with CIs.
  2. **Iso-time:** from time(budget) of each arm and quality(budget) of `mab`, how much budget each strategy gets
     in the time `mab` spends at 250, and the corresponding quality (interpolating over 100/250/500/1000).
  3. Budget usage per budget: samples and cost vs `mab`, overshoot, including the original MAB's overshoot at small
     budgets.
- Gate: if the speedup at 1000 equals the one at 500, no larger budgets are needed.

### Phase 4: replay analyses (local, after phase 3)

With the phase 3 recordings (all arms of one job together form that seed's cache):
1. **Exactness:** `wave` in replay makes exactly the decisions of `mab` in replay (per-operator frontier sequence,
   final plan, samples) in 100% of jobs; zero misses expected.
2. **Approximation:** `stream1` and `rec1` in replay: fraction of final plans equal to `mab`'s, quality difference,
   misses (requests `mab` never made).
3. **Noise:** quality variance between identical arms in real runs vs zero in replay, to estimate how much of the
   observed differences comes from vLLM.
- Criterion: `wave` exact in 100% of cases; if not, it is a bug and takes priority over everything else.

### Phase 5: complementary campaign (cluster, camp6)

Arms `mab mabw256 rec rec1 wave stream1`, seeds 20-24, default budget, recording on:
- CUAD 2 cat./3 GPUs (5 -> 10 seeds);
- CUAD 5 cat./1 GPU (5 -> 10 seeds);
- CUAD 5 cat./3 GPUs and BioDEX/3 GPUs: to measure `mabw256` and exact `rec` at depth 5 (the other arms anchor the
  job).
Final group list depends on the phase 0 gate. Can be queued right after camp5.

### Phase 6 (optional): third workload

A linear pipeline with a selective LLM filter in the middle (e.g. a Palimpzest demo with a filter); not MMQA (see
section 3). Only if phases 0-5 are done.

After each phase: update `NOTES.md` and the plan history file, refresh the Gantt when there are new campaigns,
commit, and report to the user.

## 9. Gotchas

- `pkill -f <pattern>` kills your own shell when the pattern appears in the command line: kill by PID.
- Downloaded results: `/mnt/scratch/nunes/abacus/results/<camp>/<job>-<uuid8>/bundle/<workload>/<arm>-s<seed>/`;
  the job dir may also contain a partial `outputs/` copy (ignore it; `collect.py` does).
- Before pooling or comparing campaigns, check the code revision per job in `polyaxon/runs.tsv` and the real
  configuration in each trace's `pipelined_config` mark (this is how the `rec1` label error was found).
- Changing code while a campaign is still submitting changes the jobs not yet submitted.
- Use `$CLAUDE_JOB_DIR/tmp` (or your session's scratch dir) for temporary files, not `/tmp`.
- `node` is not installed here.
- Old traces lack `req` / plan-execution events (added 2026-12-01); the Gantt and `normalized_time.py` handle that.
