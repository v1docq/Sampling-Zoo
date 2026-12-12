#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${PROJECT_ROOT}/examples/benchmark/results/camera_ready_validation_remote_v100_direct_reference_tabpfn_fast_n2_20260920"
CACHE_DIR="${PROJECT_ROOT}/examples/benchmark/cache/camera_ready_validation_big_20260916"
CONSOLE_LOG="${OUTPUT_DIR}/scheduler_console.log"

mkdir -p "${OUTPUT_DIR}"
cd "${PROJECT_ROOT}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-20}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-20}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-20}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-20}"
export TABPFN_DEVICE=cuda
export TABPFN_DISABLE_TELEMETRY=1
export TABPFN_N_ESTIMATORS=2
export SAMPLING_ZOO_SKIP_DIRECT_SELECTION_VALIDATION=1
export SAMPLING_ZOO_DIRECT_INFERENCE_BATCH_SIZE=10000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

{
  echo "[direct-reference-preflight] $(date --iso-8601=seconds)"
  echo "[direct-reference-preflight] project=${PROJECT_ROOT}"
  echo "[direct-reference-preflight] output=${OUTPUT_DIR}"
  echo "[direct-reference-preflight] cache=${CACHE_DIR}"
  echo "[direct-reference-preflight] protocol=TabPFN one-chunk-sized direct context, full test, seed=42, n_estimators=2, direct validation inference skipped, direct inference batch size=10000"
  free -h || true
  nvidia-smi || true
  for diagnostic in \
    /sys/fs/cgroup/memory.current \
    /sys/fs/cgroup/memory.peak \
    /sys/fs/cgroup/memory.max \
    /sys/fs/cgroup/memory.swap.max \
    /sys/fs/cgroup/memory.events \
    /sys/fs/cgroup/memory.events.local; do
    if [[ -r "${diagnostic}" ]]; then
      echo "[direct-reference-preflight] ${diagnostic}"
      sed 's/^/  /' "${diagnostic}"
    fi
  done
} >> "${CONSOLE_LOG}" 2>&1

exec /opt/sampling-zoo-venv/bin/python \
  examples/benchmark/rmt_remote_direct_references.py \
  --output-dir "${OUTPUT_DIR}" \
  --disk-cache-dir "${CACHE_DIR}" \
  --resource-sample-seconds 30 \
  >> "${CONSOLE_LOG}" 2>&1
