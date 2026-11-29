#!/bin/bash
# Runs inside the abacus-pipe image (polyaxon/abacus.yaml): starts the vLLM servers, then the requested steps.
#
# Env:
#   ABACUS_MODELS     comma list of <hf id>@<gpu mem fraction>[@<gpu index>]
#                     (default: Qwen2.5-Instruct 1.5B/7B/14B on GPU 0)
#   ABACUS_MAX_LEN    vLLM --max-model-len (default 32768)
#   ABACUS_STEPS      comma list of: synthetic, sat, cuad (default "synthetic,sat")
#   ABACUS_SUITE      TSV for the cuad step: <name><TAB><extra cuad-demo.py args>; one run per line, sequential
#   ABACUS_SAT_LEVELS concurrency levels for the sat step (default 1,2,4,8,16,32,64,128)
#   ABACUS_SAT_DURATION seconds per level (default 30)
#   ABACUS_DOWNLOAD_MISSING=1  download missing (ungated) models into the shared cache
# Results go to $ABACUS_RESULTS (the run's outputs); environment.txt carries the run uuid.
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
RESULTS="${ABACUS_RESULTS:-$ROOT/results}"; mkdir -p "$RESULTS"
exec > >(tee -a "$RESULTS/run.log") 2>&1
echo "start $(date -u +%FT%TZ) run_uuid=${ABACUS_RUN_UUID:-?} results=$RESULTS"

pip install -q -e . --no-deps 2>&1 | grep -v "notice" || true
python -c "import palimpzest, palimpzest.core.lib.schemas, palimpzest.query.execution.pipelined_mab_execution_strategy" \
  || { echo "palimpzest import failed (incomplete upload?)"; exit 2; }
ulimit -Sn 65535 2>/dev/null || ulimit -Sn "$(ulimit -Hn)" 2>/dev/null || true

# Private HF_HOME of symlinks to the shared cluster cache (read-only use), as in prism-research/polyaxon.
SHARED_CACHE="${HF_HOME:-/scratch/hpc4ai/hf_cache}"
SHARED_HUB="$SHARED_CACHE/hub"
export HF_HOME=/tmp/hf_home
mkdir -p "$HF_HOME/hub" && echo 1 > "$HF_HOME/hub/version.txt"
link_models() { for d in "$SHARED_HUB"/models--*; do ln -sfn "$d" "$HF_HOME/hub/$(basename "$d")"; done; }
link_models
echo "models in shared cache: $(ls "$SHARED_HUB" | grep models-- | sed 's/^models--//; s/--/\//' | tr '\n' ' ')"

MODELS="${ABACUS_MODELS:-Qwen/Qwen2.5-1.5B-Instruct@0.10,Qwen/Qwen2.5-7B-Instruct@0.22,Qwen/Qwen2.5-14B-Instruct@0.35}"
IFS=',' read -r -a MODEL_SPECS <<< "$MODELS"

# Download missing (ungated) models into the *shared* cache, never into the job directory.
for spec in "${MODEL_SPECS[@]}"; do
  m="${spec%%@*}"; d="$SHARED_HUB/models--${m//\//--}"
  if [ ! -d "$d/snapshots" ]; then
    if [ "${ABACUS_DOWNLOAD_MISSING:-1}" = 1 ]; then
      echo "downloading missing model $m into $SHARED_CACHE"
      HF_HOME="$SHARED_CACHE" HF_HUB_OFFLINE=0 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 -c "
import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.tiktoken','tokenizer*'])" "$m" \
        || { echo "FAILED to download $m"; exit 3; }
      link_models
    else
      echo "model $m missing from $SHARED_HUB"; exit 3
    fi
  fi
done

{ echo "run_uuid: ${ABACUS_RUN_UUID:-?}"; echo "host: $(hostname) $(date -u +%FT%TZ)"; echo "models: $MODELS";
  echo "git: $(cat "$ROOT/GIT_REV" 2>/dev/null || echo n/a)"; nvidia-smi;
  pip freeze | grep -iE "^(vllm|torch|transformers|litellm|palimpzest|chromadb|datasets)"; } > "$RESULTS/environment.txt" 2>&1
cat "$RESULTS/environment.txt"

# ---------------------------------------------------------------- vLLM servers
PIDS=(); BASES=(); NAMES=()
cleanup() {
  for p in "${PIDS[@]}"; do kill -TERM -- "-$p" 2>/dev/null; done
  sleep 5
  for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null; done
  [ -n "${COLLECTOR_PID:-}" ] && kill "$COLLECTOR_PID" 2>/dev/null
  [ -n "${SMI_PID:-}" ] && kill "$SMI_PID" 2>/dev/null
}
trap cleanup EXIT

port=8101
for spec in "${MODEL_SPECS[@]}"; do
  IFS='@' read -r m frac gpu <<< "$spec"
  gpu="${gpu:-0}"
  log="$RESULTS/vllm_$(echo "$m" | tr '/' '_').log"
  echo "starting vLLM $m on GPU $gpu port $port mem $frac"
  CUDA_VISIBLE_DEVICES="$gpu" setsid vllm serve "$m" --port "$port" --host 127.0.0.1 \
    --gpu-memory-utilization "$frac" --max-model-len "${ABACUS_MAX_LEN:-32768}" \
    --served-model-name "$m" ${ABACUS_VLLM_ARGS:-} > "$log" 2>&1 &
  pid=$!
  PIDS+=("$pid"); BASES+=("http://127.0.0.1:$port/v1"); NAMES+=("$m")
  # start sequentially: concurrent start-up on one GPU races vLLM's memory profiling
  ok=0
  for _ in $(seq 1 "${ABACUS_STARTUP_TIMEOUT:-900}"); do
    if curl -sf "http://127.0.0.1:$port/health" > /dev/null; then ok=1; break; fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if [ "$ok" != 1 ]; then echo "vLLM $m failed to start; tail of log:"; tail -40 "$log"; exit 4; fi
  echo "vLLM $m ready ($(date -u +%T))"
  port=$((port + 1))
done
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

# metrics collector: vLLM /metrics every 2 s (running/waiting requests, KV usage, generated tokens) + GPU util
(
  echo -e "t\tmodel\trunning\twaiting\tkv_usage\tgen_tokens_total\tprompt_tokens_total" > "$RESULTS/vllm_metrics.tsv"
  while true; do
    t=$(date +%s.%N)
    for i in "${!BASES[@]}"; do
      base="${BASES[$i]%/v1}"
      curl -s "$base/metrics" | awk -v t="$t" -v m="${NAMES[$i]}" '
        /^vllm:num_requests_running/ {r=$NF} /^vllm:num_requests_waiting/ {w=$NF}
        /^vllm:(gpu_cache_usage_perc|kv_cache_usage_perc)/ {k=$NF}
        /^vllm:generation_tokens_total/ {g=$NF} /^vllm:prompt_tokens_total/ {p=$NF}
        END {printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", t, m, r, w, k, g, p}'
    done >> "$RESULTS/vllm_metrics.tsv"
    sleep 2
  done
) &
COLLECTOR_PID=$!
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 1 > "$RESULTS/gpu_util.csv" 2>&1 &
SMI_PID=$!

VLLM_MODELS_ARG=""
for i in "${!BASES[@]}"; do VLLM_MODELS_ARG+="${VLLM_MODELS_ARG:+,}hosted_vllm/${NAMES[$i]}=${BASES[$i]}"; done
SAT_MODELS_ARG=""
for i in "${!BASES[@]}"; do SAT_MODELS_ARG+="${SAT_MODELS_ARG:+,}${NAMES[$i]}=${BASES[$i]}"; done
echo "palimpzest models: $VLLM_MODELS_ARG"

# ---------------------------------------------------------------- steps
WORK=/tmp/abacus-work; mkdir -p "$WORK"
STEPS="${ABACUS_STEPS:-synthetic,sat}"
for step in ${STEPS//,/ }; do
  echo; echo "======== step $step $(date -u +%T) ========"
  case "$step" in
    synthetic)
      mkdir -p "$RESULTS/synthetic"
      PZ_TRACE_PATH="$RESULTS/synthetic/trace.jsonl" python abacus-research/pipeline_bench/synthetic.py \
        --budget 30 --latency-scale 0.1 --out "$RESULTS/synthetic/result.jsonl" | grep -v plan_str
      ;;
    sat)
      python abacus-research/pipeline_bench/vllm_saturation.py --models "$SAT_MODELS_ARG" \
        --levels "${ABACUS_SAT_LEVELS:-1,2,4,8,16,32,64,128}" --duration "${ABACUS_SAT_DURATION:-30}" \
        --out "$RESULTS/saturation_isolated.jsonl"
      python abacus-research/pipeline_bench/vllm_saturation.py --models "$SAT_MODELS_ARG" --concurrent-models \
        --levels "${ABACUS_SAT_LEVELS:-1,2,4,8,16,32,64,128}" --duration "${ABACUS_SAT_DURATION:-30}" \
        --out "$RESULTS/saturation_concurrent.jsonl"
      ;;
    cuad)
      [ -d "$WORK/cuad-data" ] || (cd "$WORK" && python "$ROOT/abacus-research/setup_cuad_data.py") || { echo "CUAD setup failed"; exit 5; }
      SUITE="${ABACUS_SUITE:?ABACUS_SUITE required for the cuad step}"
      while IFS=$'\t' read -r name args; do
        [ -z "$name" ] || [[ $name = \#* ]] && continue
        out="$RESULTS/cuad/$name"; mkdir -p "$out"; ln -sfn "$WORK/cuad-data" "$out/cuad-data"
        echo "---- cuad run $name: $args ($(date -u +%T))"
        t0=$(date +%s)
        ( cd "$out" && eval "PZ_PRINT_FINAL_PLAN=1 PZ_TRACE_PATH='$out/trace.jsonl' python '$ROOT/abacus-research/cuad-demo.py' \
            --vllm-models '$VLLM_MODELS_ARG' --exp-name '$name' $args" ) > "$out/stdout.log" 2>&1 < /dev/null
        rc=$?
        rm -f "$out/cuad-data"
        echo "---- cuad run $name exit=$rc wall=$(( $(date +%s) - t0 ))s"
        tail -12 "$out/stdout.log"
      done < "$SUITE"
      ;;
    biodex)
      # datasets go to the shared cache (downloaded once), models stay offline
      export HF_DATASETS_CACHE="$SHARED_CACHE/datasets"
      # download BioDEX once into the shared datasets cache (online), then run the demo offline
      HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python -c "import datasets; [datasets.load_dataset('BioDEX/BioDEX-Reactions', split=s) for s in ('train', 'test')]" \
        || { echo "BioDEX download failed"; exit 5; }
      export HF_DATASETS_OFFLINE=1
      [ -f "$ROOT/data/reaction_terms.txt" ] || { echo "data/reaction_terms.txt missing (submit with ABACUS_DATA_DIR)"; exit 5; }
      SUITE="${ABACUS_BIODEX_SUITE:?ABACUS_BIODEX_SUITE required for the biodex step}"
      while IFS=$'\t' read -r name args; do
        [ -z "$name" ] || [[ $name = \#* ]] && continue
        out="$RESULTS/biodex/$name"; mkdir -p "$out"
        echo "---- biodex run $name: $args ($(date -u +%T))"
        t0=$(date +%s)
        ( cd "$out" && eval "PZ_PRINT_FINAL_PLAN=1 PZ_TRACE_PATH='$out/trace.jsonl' python '$ROOT/abacus-research/biodex-demo.py' \
            --vllm-models '$VLLM_MODELS_ARG' --local-index '$ROOT/data/reaction_terms.txt:$WORK/chroma-biodex-local' \
            --exp-name '$name' $args" ) > "$out/stdout.log" 2>&1 < /dev/null
        echo "---- biodex run $name exit=$? wall=$(( $(date +%s) - t0 ))s"
        tail -12 "$out/stdout.log"
      done < "$SUITE"
      ;;
    *) echo "unknown step $step" ;;
  esac
done
# single bundle: per-file artifact downloads have dropped run directories (smoke2, smoke3)
( cd "$RESULTS" && tar -czf bundle.tar.gz --exclude=bundle.tar.gz $(ls -d cuad biodex synthetic saturation_*.jsonl vllm_metrics.tsv gpu_util.csv environment.txt 2>/dev/null) \
  && echo "bundle: $(du -h bundle.tar.gz | cut -f1), $(tar -tzf bundle.tar.gz | wc -l) entries" )
echo "end $(date -u +%FT%TZ)"
