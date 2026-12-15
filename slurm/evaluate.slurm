#!/bin/bash
#SBATCH --job-name=wiki-pp-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs

if [[ -z "${RUN_ID:-}" ]]; then
  echo "RUN_ID required" >&2
  exit 2
fi

python scripts/merge_results.py --config configs/experiment.yaml --run-id "$RUN_ID"
python scripts/evaluate_results.py --config configs/experiment.yaml --run-id "$RUN_ID" --gpu-hours "${GPU_HOURS:-0}"
python scripts/export_review_samples.py --config configs/experiment.yaml --run-id "$RUN_ID"
python scripts/verify_artifacts.py --config configs/experiment.yaml --run-id "$RUN_ID"
echo "EVAL_DONE run_id=$RUN_ID"
