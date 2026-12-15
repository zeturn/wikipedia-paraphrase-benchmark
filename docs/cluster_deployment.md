# Cluster deployment (GB200 / Slurm / ARM64)

## Preconditions

- Linux **aarch64**
- CUDA **≥ 12.8** with Blackwell SM100 support (site-confirmed)
- Site ARM64 PyTorch + vLLM (or container)
- Shared filesystem holding this repo + `models/Qwen3-30B-A3B-Base`
- Filled `configs/cluster.yaml` (never invent partition/account)

## Transfer

Prefer rsync (see `scripts/package_transfer.sh`). Do not use ordinary git for 61GB weights.

## Job stages

1. `bash slurm/submit.sh preflight`
2. `bash slurm/submit.sh smoke`
3. `RUN_ID=... bash slurm/submit.sh scale` (8 GPUs)
4. `RUN_ID=... bash slurm/submit.sh full` (≤72 GPUs, array `0-71%72`)
5. `RUN_ID=... GPU_HOURS=... bash slurm/submit.sh eval`

## I/O storm mitigation

72 workers × ~61GB reads can exceed 4TB. Use:

- `MODEL_LOAD_STAGGER_SECONDS`
- optional node-local `MODEL_CACHE_NODE`

## Verification status

| Check | Status on this dev host |
|---|---|
| CPU unit tests / dry-run | runnable |
| ARM64 CUDA / SM100 / real vLLM | **not verified here** |
| Slurm site quotas | **requires real cluster.yaml** |
