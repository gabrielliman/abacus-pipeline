#!/bin/bash
# Submit an abacus-pipe job, uploading only what it needs (`polyaxon run -u` uploads the whole cwd).
#
# Usage: polyaxon/submit.sh
#   ABACUS_JOB_ENV     env for the job, e.g. "ABACUS_STEPS=sat,cuad ABACUS_TIMEOUT=7200 ABACUS_SUITE=polyaxon/suites/x.tsv"
#   ABACUS_JOB_SUFFIX  run-name suffix (the run is named abacus-pipe-<suffix>)
#   ABACUS_GPUS        GPUs to request (default 1)
#   ABACUS_IMAGE       image (default gabrielliman/abacus-pipe:vllm0.29-v1)
#   POLYAXON           CLI (default: the main-host wrapper, see polyax.md)
# Prints the polyaxon output (with the run uuid); record it together with this command.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
POLYAXON="${POLYAXON:-/mnt/scratch/scheduler/prism-research/polyaxon/plx_main_host.py}"
IMAGE="${ABACUS_IMAGE:-gabrielliman/abacus-pipe:vllm0.29-v1}"
SUFFIX="${ABACUS_JOB_SUFFIX:?set ABACUS_JOB_SUFFIX}"

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/abacus-polyaxon-XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
rsync -a --exclude __pycache__ --exclude '*.egg-info' "$REPO/src" "$REPO/pyproject.toml" "$REPO/README.md" "$STAGE/"
mkdir -p "$STAGE/abacus-research" "$STAGE/polyaxon"
rsync -a --exclude __pycache__ "$REPO/abacus-research/"{cuad-demo.py,cuad_data_loader.py,setup_cuad_data.py,biodex-demo.py,pipeline_bench} "$STAGE/abacus-research/"
rsync -a "$HERE/run_job.sh" "$HERE/abacus.yaml" "$STAGE/polyaxon/"
[ -d "$HERE/suites" ] && rsync -a "$HERE/suites" "$STAGE/polyaxon/"
# ABACUS_DATA_DIR: local data files shipped with the job (not in git, e.g. BioDEX reaction terms, MedDRA-licensed)
if [ -n "${ABACUS_DATA_DIR:-}" ]; then rsync -a "$ABACUS_DATA_DIR/" "$STAGE/data/"; fi

# Polyaxon's default upload ignore list contains `lib`, which would drop src/palimpzest/core/lib: use our own list
printf '__pycache__/\n*.pyc\n*.egg-info/\n' > "$STAGE/.polyaxonignore"
{ git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --porcelain | grep -q . && echo dirty; } > "$STAGE/GIT_REV" 2>/dev/null || true
JOB_TIMEOUT=$(echo "${ABACUS_JOB_ENV:-}" | grep -o "ABACUS_TIMEOUT=[0-9]*" | cut -d= -f2 || true)
PLX_TIMEOUT=$(( ${JOB_TIMEOUT:-5400} + 1800 + ${ABACUS_QUEUE_WAIT:-43200} ))
sed -i "s|__IMAGE__|$IMAGE|; s|__ENV__|${ABACUS_JOB_ENV:-ABACUS_NOOP=1}|; s|__SUFFIX__|$SUFFIX|; s|__GPUS__|${ABACUS_GPUS:-1}|g; s|__PLX_TIMEOUT__|$PLX_TIMEOUT|" "$STAGE/polyaxon/abacus.yaml"
echo "image: $IMAGE | gpus: ${ABACUS_GPUS:-1} | env: ${ABACUS_JOB_ENV:-(none)} | timeout: $PLX_TIMEOUT | uploading $(du -sh "$STAGE" | cut -f1)"
cd "$STAGE" && "$POLYAXON" run -p kunumi/hpc4ai -f polyaxon/abacus.yaml -u
