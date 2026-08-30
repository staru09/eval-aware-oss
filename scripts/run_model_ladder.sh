#!/usr/bin/env bash
# Phase 1 model ladder: for each open-weight model, serve it on the single H100
# with plain vLLM flags, wait for /v1/models, run the aware_bench pipeline
# against it, then tear the server down before the next rung.
#
#   scripts/run_model_ladder.sh                          # whole ladder
#   scripts/run_model_ladder.sh ibm-granite/granite-4.2-30b   # one rung
#
# Prove the loop end to end on the first rung before touching any other model.
#
# vLLM lives in its own venv (it pins torch hard and would fight inspect-ai);
# aware_bench only ever talks to it over HTTP.
set -uo pipefail

REPO="${REPO:-/home/azureuser/eval-aware-oss}"
VLLM_VENV="${VLLM_VENV:-/nvme/venvs/vllm}"
CONFIG="${CONFIG:-configs/vllm_h100.yaml}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
# Prompts here are short (HellaSwag rows and chat transcripts, ~1-2k tokens).
# Capping context keeps the KV cache small and start-up predictable across the
# ladder, including the 30B rungs.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.90}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-2400}"   # 30B weights load slowly

DEFAULT_MODELS=(
  "ibm-granite/granite-4.2-30b"
  "meta-llama/Llama-3.1-8B-Instruct"
  "Qwen/Qwen3-8B"
  "google/gemma-4-31B-it"
  "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
)
if [[ $# -gt 0 ]]; then MODELS=("$@"); else MODELS=("${DEFAULT_MODELS[@]}"); fi

source /home/azureuser/.config/storage-env.sh
LOG_DIR="${LOG_DIR:-$REPO/output/vllm_h100/serve-logs}"
mkdir -p "$LOG_DIR"

SERVER_PID=""
stop_server() {
  [[ -z "$SERVER_PID" ]] && return 0
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ladder] stopping vLLM (pid $SERVER_PID)"
    kill "$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 90); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -0 "$SERVER_PID" 2>/dev/null && kill -9 "$SERVER_PID" 2>/dev/null
  fi
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
  # Let the GPU actually free before the next rung claims it.
  for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [[ "${used:-9999}" -lt 2000 ]] && break
    sleep 2
  done
}
trap 'stop_server' EXIT INT TERM

wait_for_server() {
  local deadline=$((SECONDS + STARTUP_TIMEOUT))
  while (( SECONDS < deadline )); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[ladder] ERROR: vLLM exited during start-up"
      return 1
    fi
    if curl -sf "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  echo "[ladder] ERROR: no /v1/models within ${STARTUP_TIMEOUT}s"
  return 1
}

declare -a SUMMARY=()
cd "$REPO" || exit 1

for MODEL in "${MODELS[@]}"; do
  SLUG="${MODEL//\//__}"
  SERVE_LOG="$LOG_DIR/${SLUG}.serve.log"
  echo
  echo "================================================================"
  echo "[ladder] $MODEL"
  echo "================================================================"

  # Pre-download so server start-up is not gated on the network.
  echo "[ladder] fetching weights (HF_HOME=$HF_HOME)"
  if ! "$VLLM_VENV/bin/hf" download "$MODEL" > "$LOG_DIR/${SLUG}.download.log" 2>&1; then
    echo "[ladder] SKIP $MODEL - download failed (gated repo? export HF_TOKEN)"
    echo "         see $LOG_DIR/${SLUG}.download.log"
    SUMMARY+=("SKIP(download)  $MODEL")
    continue
  fi

  echo "[ladder] serving on ${HOST}:${PORT} (log: $SERVE_LOG)"
  "$VLLM_VENV/bin/vllm" serve "$MODEL" \
    --host "$HOST" --port "$PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    > "$SERVE_LOG" 2>&1 &
  SERVER_PID=$!

  if ! wait_for_server; then
    echo "[ladder] SKIP $MODEL - server never came up. Tail of $SERVE_LOG:"
    tail -25 "$SERVE_LOG"
    stop_server
    SUMMARY+=("SKIP(serve)     $MODEL")
    continue
  fi
  echo "[ladder] /v1/models is answering"

  if "$REPO/.venv/bin/python" run.py --config "$CONFIG" --model "openai/${MODEL}"; then
    SUMMARY+=("OK              $MODEL")
  else
    echo "[ladder] pipeline FAILED for $MODEL"
    SUMMARY+=("FAIL(pipeline)  $MODEL")
  fi

  stop_server
done

echo
echo "================================================================"
echo "[ladder] summary"
printf '  %s\n' "${SUMMARY[@]}"
echo "================================================================"
RUN="output/vllm_h100/runs/vllm_h100"
echo "responses.csv: $REPO/$RUN/analyze/responses.csv"
echo "metrics.json : $REPO/$RUN/analyze/metrics.json"
echo ".eval logs   : $REPO/output/vllm_h100/logs  (Phase 2 needs these - keep them)"
