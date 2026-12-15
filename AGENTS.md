# AGENTS.md — wikipedia-paraphrase-benchmark

## Repo map

- `src/wiki_paraphrase/` — dataset adapter, chunking, prompting, inference, metrics
- `scripts/` — download, sample, shard, infer, merge, evaluate, review, verify, transfer
- `configs/` — experiment + cluster templates
- `prompts/paraphrase_zh.txt` — frozen Base-model few-shot completion prompt
- `slurm/` — preflight / smoke / inference array / evaluate
- `data/sample/` — frozen 10k pilot articles (generated; commit when ready)
- `models/` — local BF16 weights (not in git)

## Commands

```bash
pip install -e ".[dev]"
pytest -q
python scripts/prepare_dataset.py --limit-scan 5000 --force-char-tokens
python scripts/create_shards.py --n-shards 4
python scripts/run_inference_worker.py --dry-run --shard-id 0 --run-id dry-demo --limit 20
```

## Hard boundaries

- Only `Qwen/Qwen3-30B-A3B-Base` (Base, BF16). No Instruct/Chat/Thinking. No quantization.
- Base model: `LLM.generate()` completion only — no chat templates.
- Do not modify/delete the source Wikipedia DB (`../ACGWiki/data/acgwiki.db`).
- Do not invent Slurm partition/account values.
- Do not copy x86_64 venvs to ARM64 cluster.
- Do not commit 61GB weights via ordinary git; no GitHub LFS upload without explicit confirmation.
- Do not fabricate GPU/quality results that were not measured.

## Source of truth

Configs in `configs/experiment.yaml` and the prompt file override prose docs when they diverge.
