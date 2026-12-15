#!/bin/bash
#SBATCH --job-name=wiki-pp-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs outputs
export RUN_ID="${RUN_ID:-smoke-$(date -u +%Y%m%dT%H%M%SZ)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python scripts/run_inference_worker.py \
  --config configs/experiment.yaml \
  --shard-id 0 \
  --run-id "$RUN_ID" \
  --limit "${SMOKE_LIMIT:-40}"

echo "SMOKE_DONE run_id=$RUN_ID"
