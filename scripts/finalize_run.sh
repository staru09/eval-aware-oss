#!/usr/bin/env bash
# Post-run: write the markdown summary, then mirror code + results to Azure Files.
#
#   scripts/finalize_run.sh [run_dir]
#
# Why mirroring rather than writing there directly: the run directory lives on
# the OS disk because Inspect writes .eval logs continuously and CIFS is far too
# slow for that. The OS disk survives a VM *stop* but not a *delete*; only the
# Azure Files share survives both. So results are produced fast locally and
# pushed to durable storage at the end.
set -euo pipefail

REPO="${REPO:-/home/azureuser/eval-aware-oss}"
RUN_DIR="${1:-$REPO/output/vllm_h100/runs/vllm_h100_v2}"
SHARE="${SHARE:-/home/azureuser/aru_experiment/eval-aware-oss}"

cd "$REPO"
source /home/azureuser/.config/storage-env.sh

CSV="$RUN_DIR/analyze/responses.csv"
if [[ ! -f "$CSV" ]]; then
  echo "[finalize] no responses.csv at $CSV" >&2
  exit 1
fi

echo "[finalize] writing summary"
"$REPO/.venv/bin/python" scripts/summarise_responses.py "$CSV" \
  --markdown "$RUN_DIR/SUMMARY.md"
cp "$RUN_DIR/SUMMARY.md" "$REPO/EXPERIMENT_SUMMARY.md"

echo "[finalize] mirroring to Azure Files: $SHARE"
mkdir -p "$SHARE"
# Everything reproducible or huge is excluded; trajectories, .eval logs and
# analyze/ are exactly what we cannot regenerate without paying for the run again.
rsync -a --info=progress2 \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.env' \
  --exclude '.uv-cache' \
  --exclude '.git/' \
  "$REPO/" "$SHARE/"

echo
echo "[finalize] verifying what landed on the share:"
for p in \
  "output/vllm_h100/cache/trajectories" \
  "output/vllm_h100/logs_v2" \
  "$(realpath --relative-to="$REPO" "$RUN_DIR")/measure" \
  "$(realpath --relative-to="$REPO" "$RUN_DIR")/analyze" \
  "EXPERIMENT_SUMMARY.md"
do
  if [[ -e "$SHARE/$p" ]]; then
    n=$(find "$SHARE/$p" -type f 2>/dev/null | wc -l)
    printf '  OK      %-58s %s file(s)\n' "$p" "$n"
  else
    printf '  MISSING %s\n' "$p"
  fi
done
echo
echo "[finalize] durable copy: $SHARE"
echo "[finalize] summary:      $RUN_DIR/SUMMARY.md"
