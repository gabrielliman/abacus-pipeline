#!/bin/bash
# Generates the suites and the driver queue of a real-workload campaign: one job per (workload, seed), every arm in
# the same job (same vLLM servers), arm order rotated by seed (position effects), vLLM prefix caching off (otherwise
# later arms reuse the KV cache of the earlier arms' identical prompts and look faster).
#
# Usage: polyaxon/make_campaign.sh CAMPAIGN SEEDS ARMS...      e.g. make_campaign.sh camp1 "0 1 2 3 4" mab rec wave stream1
# Arm names: mab | mabw256 | rec | wave | stream<s> | spec<s> | rec<s>   (<s> = staleness, e.g. stream1)
#            | any pipeline mode name with a dash, e.g. wave-stream, wave-adaptive, wave-stream-adaptive
# Env: CUAD_ARGS / BIODEX_ARGS override the workload settings; WORKLOADS (default "cuad biodex");
#      EXTRA_ENV (appended to every job's env, e.g. ABACUS_MODELS=...); GPUS (default 1).
set -euo pipefail
cd "$(dirname "$0")"
CAMP=$1; SEEDS=$2; shift 2; ARMS=("$@")
WORKLOADS=${WORKLOADS:-"cuad biodex"}
# paper settings (run_cuad.sh / run_biodex.sh: k=6, j=4, budgets 50 / 150, BioDEX val 20); CUAD with separate maps
CUAD_ARGS=${CUAD_ARGS:-"--mode separate-converts --num-categories 5 --val-contracts 25 --test-contracts 50 --sample-budget 50 --k 6 --j 4 --vllm-max-tokens 1024"}
BIODEX_ARGS=${BIODEX_ARGS:-"--policy maxquality --val-examples 20 --test-examples 100 --sample-budget 150 --k 6 --j 4 --vllm-max-tokens 1024"}
VLLM_ARGS="--no-enable-prefix-caching"

arm_args() {
  case "$1" in
    mab) echo "--sentinel-execution-strategy mab --max-workers 64" ;;
    mabw256) echo "--sentinel-execution-strategy mab --max-workers 256" ;;
    rec|wave|wave-*|auto-*|*-adaptive) echo "--sentinel-execution-strategy pipelined --pipeline-mode $1 --max-workers 64" ;;
    stream*|spec*|rec*) m=${1%%[0-9]*}; s=${1#$m}; echo "--sentinel-execution-strategy pipelined --pipeline-mode $m --ssp-staleness ${s:-0} --max-workers 64" ;;
    *) echo "unknown arm $1" >&2; exit 2 ;;
  esac
}

mkdir -p suites queues
Q=queues/$CAMP.tsv; : > "$Q"
for seed in $SEEDS; do
  n=${#ARMS[@]}; rot=$(( seed % n ))
  order=("${ARMS[@]:$rot}" "${ARMS[@]:0:$rot}")
  for w in $WORKLOADS; do
    f=suites/${CAMP}_${w}_s$seed.tsv; : > "$f"
    args=$([ "$w" = cuad ] && echo "$CUAD_ARGS" || echo "$BIODEX_ARGS")
    for a in "${order[@]}"; do printf '%s-s%s\t%s --seed %s %s\n' "$a" "$seed" "$args" "$seed" "$(arm_args "$a")" >> "$f"; done
    if [ "$w" = cuad ]; then
      env="ABACUS_STEPS=cuad ABACUS_SUITE=polyaxon/$f ABACUS_TIMEOUT=${CUAD_TIMEOUT:-7200} ABACUS_VLLM_ARGS=$VLLM_ARGS"
      printf '%s-cuad-s%s\t%s\t%s\n' "$CAMP" "$seed" "$env${EXTRA_ENV:+ $EXTRA_ENV}" "${GPUS:-1}" >> "$Q"
    else
      env="ABACUS_STEPS=biodex ABACUS_BIODEX_SUITE=polyaxon/$f ABACUS_TIMEOUT=${BIODEX_TIMEOUT:-14400} ABACUS_VLLM_ARGS=$VLLM_ARGS"
      printf '%s-bx-s%s\t%s\t%s\n' "$CAMP" "$seed" "$env${EXTRA_ENV:+ $EXTRA_ENV}" "${GPUS:-1}" >> "$Q"
    fi
  done
done
echo "queue $Q:"; cat "$Q"
