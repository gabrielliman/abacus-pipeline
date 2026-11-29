#!/bin/bash
# Starts the campaign driver as a systemd user unit (survives the Claude session; polyax.md rule 4). Resumable.
# Usage: polyaxon/driver_start.sh CAMPAIGN     (queue polyaxon/queues/CAMPAIGN.tsv from make_campaign.sh)
# State: polyaxon/state/CAMPAIGN.tsv; downloads: /mnt/scratch/nunes/abacus/results/CAMPAIGN/; log: polyaxon/state/CAMPAIGN.log
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CAMP=$1
mkdir -p "$REPO/polyaxon/state"
systemd-run --user --unit="abacus-driver-$CAMP" --working-directory="$REPO" \
  --setenv=ABACUS_DATA_DIR="${ABACUS_DATA_DIR:-/mnt/scratch/nunes/abacus/data/biodex-job}" \
  --setenv=ABACUS_MAX_ACTIVE="${ABACUS_MAX_ACTIVE:-3}" --setenv=ABACUS_NODE_MAX="${ABACUS_NODE_MAX:-6}" \
  --setenv=PATH="$PATH" --setenv=HOME="$HOME" \
  -p StandardOutput="append:$REPO/polyaxon/state/$CAMP.log" -p StandardError="append:$REPO/polyaxon/state/$CAMP.log" \
  /mnt/scratch/scheduler/opt-env/bin/python -u "$REPO/polyaxon/driver.py" \
  "polyaxon/queues/$CAMP.tsv" "polyaxon/state/$CAMP.tsv" "/mnt/scratch/nunes/abacus/results/$CAMP"
echo "unit abacus-driver-$CAMP started; log polyaxon/state/$CAMP.log"
