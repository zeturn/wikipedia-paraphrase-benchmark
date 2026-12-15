#!/bin/bash
#SBATCH --job-name=wiki-pp-infer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-71%72
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#
# 1 GPU = 1 vLLM worker. No cross-node tensor parallel.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs outputs

if [[ -z "${RUN_ID:-}" ]]; then
  echo "RUN_ID is required" >&2
  exit 2
fi

# Optional staggered model load to reduce shared-FS storms.
STAGGER="${MODEL_LOAD_STAGGER_SECONDS:-15}"
SLEEP_FOR=$(( SLURM_ARRAY_TASK_ID * STAGGER % (STAGGER * 8 + 1) ))
echo "stagger_sleep=${SLEEP_FOR}s task=${SLURM_ARRAY_TASK_ID}"
sleep "${SLEEP_FOR}"

# Optional node-local model cache
if [[ -n "${MODEL_CACHE_NODE:-}" && -d models/Qwen3-30B-A3B-Base ]]; then
  mkdir -p "$MODEL_CACHE_NODE"
  if [[ ! -d "$MODEL_CACHE_NODE/Qwen3-30B-A3B-Base" ]]; then
    # Best-effort local copy once per node (race-safe enough for pilot).
    cp -a models/Qwen3-30B-A3B-Base "$MODEL_CACHE_NODE/" || true
  fi
fi

python scripts/run_inference_worker.py \
  --config configs/experiment.yaml \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --run-id "${RUN_ID}"

echo "WORKER_DONE task=${SLURM_ARRAY_TASK_ID} run_id=${RUN_ID}"
