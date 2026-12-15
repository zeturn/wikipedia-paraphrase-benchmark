# Wikipedia Paraphrase Benchmark (Pilot)

Information-preserving Chinese Wikipedia paraphrase pilot using **`Qwen/Qwen3-30B-A3B-Base`** (pretraining Base, BF16) with **vLLM offline completion** on up to **72× GB200 GPUs** (1 GPU = 1 worker).

This repository is designed for **offline transfer** to an ARM64 Slurm cluster. Local x86 machines are for data prep, unit tests, and dry-runs only.

## What was found locally

| Item | Path / value |
|---|---|
| Wikipedia corpus | `../ACGWiki/data/acgwiki.db` (`source='zhwiki'`, ~1.505M articles) |
| Snapshot | Chinese Wikipedia **2026-02-01** (zh-CN normalized in ACGWiki) |
| Original page id | `legacy_page_id` |
| Local dense id | `page_id` (not a Wikipedia id) |

The source DB is used **read-only**.

## Quick start (local CPU)

```bash
cd wikipedia-paraphrase-benchmark
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"

pytest -q

# Optional small smoke of sampling/sharding without full 1.5M scan:
python scripts/prepare_dataset.py --limit-scan 5000 --force-char-tokens
python scripts/create_shards.py --n-shards 4
python scripts/run_inference_worker.py --dry-run --shard-id 0 --run-id dry-local --limit 20
python scripts/merge_results.py --run-id dry-local
python scripts/evaluate_results.py --run-id dry-local
python scripts/export_review_samples.py --run-id dry-local
```

### Full 10k pilot sample (local prep)

```bash
# Prefer official tokenizer after model download:
python scripts/download_model.py          # needs network + ~61GB disk
python scripts/prepare_dataset.py         # scans zhwiki; writes data/sample/*
python scripts/tokenize_dataset.py --require-tokenizer
python scripts/create_shards.py           # 72 shards by token load
python scripts/verify_artifacts.py
```

## Classmate / HPC handoff (clone → transfer → run)

Pilot **sample parts** and all **72 shards** are in git. After clone you can transfer the tree to HPC without regenerating data.

```bash
git clone https://github.com/zeturn/wikipedia-paraphrase-benchmark.git
cd wikipedia-paraphrase-benchmark

# Optional: rebuild full articles.jsonl from parts (eval / re-shard)
python scripts/assemble_sample.py

# Model weights are NOT in git (~61GB). Download on a networked machine:
python scripts/download_model.py

# Copy configs/cluster.example.yaml → configs/cluster.yaml (fill site fields)
# Prefer rsync; do not copy x86 .venv to ARM64:
bash scripts/package_transfer.sh user@login:/scratch/wikipedia-paraphrase-benchmark rsync
```

On the cluster (ARM64 / CUDA ≥ 12.8 + site vLLM):

```bash
mkdir -p logs outputs
bash slurm/submit.sh preflight
bash slurm/submit.sh smoke
RUN_ID=pilot-001 bash slurm/submit.sh scale
RUN_ID=pilot-001 bash slurm/submit.sh full
RUN_ID=pilot-001 GPU_HOURS=<measured> bash slurm/submit.sh eval
```

## Cluster run (ARM64 / GB200)

1. Copy `configs/cluster.example.yaml` → `configs/cluster.yaml` and fill **REQUIRED** site fields.
2. Transfer repo + weights (`scripts/package_transfer.sh` / rsync). **Do not** copy x86 venvs.
3. Use site CUDA ≥ 12.8 + ARM64 vLLM/torch.
4. Submit with the commands above.

## Model policy

- HF id: `Qwen/Qwen3-30B-A3B-Base`
- Revision pin: see `configs/experiment.yaml` → `model.revision`
- Manifest: `models/model_manifest.json` (written by `download_model.py`)
- No FP4/INT4/FP8; no Instruct/Chat/Thinking substitutes

## Prompting

Base-model **few-shot completion** template: `prompts/paraphrase_zh.txt`  
Inference uses `LLM.generate()` — **not** chat APIs / `apply_chat_template()`.

## Outputs

See `docs/data_format.md`. Each run lands in `outputs/<run_id>/` with JSONL, Parquet, metrics, and offline `human_review.html`.

## License / attribution

- Code: Apache-2.0 (this repo)
- Model: Apache-2.0 (Qwen)
- Wikipedia text: typically CC BY-SA — retain snapshot attribution (`2026-02-01`, zh)

## Verification status

| Capability | Status |
|---|---|
| Unit tests + dry-run pipeline | Implemented; run locally |
| Real GB200 / ARM64 CUDA / vLLM | **Not verified on this development host** |
| Site Slurm partition/account | **Must be supplied in cluster.yaml** |

## Docs

See [`docs/index.md`](docs/index.md).
