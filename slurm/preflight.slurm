#!/bin/bash
#SBATCH --job-name=wiki-pp-preflight
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# REQUIRED: set --partition/--account via `sbatch --partition=... --account=...`
# or via configs/cluster.yaml + submit.sh. Do not invent site names here.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs

echo "host=$(hostname) date=$(date -Is)"
echo "uname=$(uname -a)"
echo "arch=$(uname -m)"
nvidia-smi || true
python - <<'PY'
import platform, sys
print("python", sys.version)
print("machine", platform.machine())
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.version.cuda)
    print("cuda_available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch_check_failed", e)
try:
    import vllm
    print("vllm", getattr(vllm, "__version__", "?"))
except Exception as e:
    print("vllm_check_failed", e)
PY

python scripts/verify_artifacts.py --config configs/experiment.yaml || true
echo "PREFLIGHT_DONE"
# NOTE: ARM64 CUDA / GB200 correctness is NOT verified on local x86 machines.
