# Environment notes (local vs GB200)

## Hard rules

1. **Do not copy** a local x86_64 `.venv` to the ARM64 cluster.
2. Prefer the **site-provided** ARM64 CUDA / PyTorch / vLLM module or container.
3. CUDA must support Blackwell SM100 — **minimum CUDA 12.8** (confirm with site docs/driver).
4. Model weights are architecture-agnostic safetensors; only the **runtime** must match ARM64/CUDA.
5. Assume **no internet** on compute nodes; download models on a networked machine and transfer offline.

## Local development (CPU)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e ".[dev]"
# or: pip install -r environment/requirements.txt && pip install -e .
pytest -q
```

Local machines typically **cannot** run the 30B BF16 model or validate GB200 kernels. Use `--dry-run` for pipeline plumbing.

## Cluster (ARM64 / GB200) — unverified here

Fill `configs/cluster.yaml` from `cluster.example.yaml` with real partition/account/GRES values.

Suggested flow:

1. Transfer project + `models/Qwen3-30B-A3B-Base` via `scripts/package_transfer.sh`.
2. Load site modules / enter site container (CUDA ≥ 12.8, vLLM ARM64).
3. `pip install -e .` inside the cluster env (no x86 wheels).
4. `sbatch` via `slurm/submit.sh preflight` then `smoke` → `scale` → `full`.

### Not verified on this development host

- ARM64 CUDA extension builds
- Blackwell SM100 kernels
- Real multi-GPU Slurm array behavior
- Peak VRAM for Qwen3-30B-A3B-Base BF16 under the configured `gpu_memory_utilization`

Do not treat local dry-run success as cluster validation.
