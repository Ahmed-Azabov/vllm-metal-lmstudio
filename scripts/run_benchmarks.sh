#!/usr/bin/env zsh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PY="${VLLM_METAL_PYTHON:-/opt/homebrew/opt/vllm-metal/libexec/bin/python3}"
if [[ ! -x "${PY}" ]]; then
  PY="/opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python3.12"
fi
BENCH="${SCRIPT_DIR}/benchmark_live.py"
OUT_DIR="${SCRIPT_DIR}/../benchmark_results"
mkdir -p "${OUT_DIR}"

PROFILE="${PROFILE:-original}"
TRIALS="${TRIALS:-3}"

# All runs use LM Studio-managed loading (`lms load` -> port 1234 API),
# identical baseline parameters (lfm2.5-24b-a2b-mlx, context=8192, parallel=4),
# and `--restart-daemon` so each single-variable env change reaches the backend.

for trial in $(seq 1 "${TRIALS}"); do
  echo "=== [Trial ${trial}/${TRIALS}] P0 Optimized Default (skip_torchvision=1, disable_fastapi_docs=1, disable_access_log=1) ==="
  PYTHONUNBUFFERED=1 "${PY}" "${BENCH}" \
    --mode lms \
    --profile "${PROFILE}" \
    --name "p0_optimized_t${trial}" \
    --restart-daemon \
    --output-json "${OUT_DIR}/p0_optimized_t${trial}.json"
done

for trial in $(seq 1 "${TRIALS}"); do
  echo "=== [Trial ${trial}/${TRIALS}] Ablation: P0 Import/FastAPI Flags Disabled ==="
  PYTHONUNBUFFERED=1 \
    VLLM_LMSTUDIO_SKIP_TORCHVISION=0 \
    VLLM_LMSTUDIO_DISABLE_FASTAPI_DOCS=0 \
    VLLM_LMSTUDIO_DISABLE_ACCESS_LOG=0 \
    "${PY}" "${BENCH}" \
    --mode lms \
    --profile "${PROFILE}" \
    --name "ablation_unoptimized_t${trial}" \
    --restart-daemon \
    --skip-phase-c \
    --output-json "${OUT_DIR}/ablation_unoptimized_t${trial}.json"
done

echo "Done. Results saved under ${OUT_DIR}"
