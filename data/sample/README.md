# Pilot sample (10k, seed=42)

Frozen Chinese Wikipedia pilot articles for cluster runs.

| Artifact | In git? | Notes |
|---|---|---|
| `parts/articles.jsonl.part*` | yes | Split under GitHub 50MB soft limit |
| `parts/index.json` | yes | Part list + sha256 |
| `manifest.json` | yes | Sampling metadata |
| `articles.jsonl` | **no** | Rebuild locally / after clone |

## After clone

HPC inference reads **`data/shards/`** (already tracked). Assembling the full JSONL is optional unless you need eval / re-shard:

```bash
python scripts/assemble_sample.py
```

To re-pack after regenerating sample:

```bash
python scripts/prepare_dataset.py
python scripts/pack_sample_parts.py
python scripts/create_shards.py
```

## Regenerate from source DB (maintainers)

```bash
python scripts/download_model.py          # optional; better token counts
python scripts/prepare_dataset.py
python scripts/tokenize_dataset.py --require-tokenizer
python scripts/create_shards.py
python scripts/pack_sample_parts.py
python scripts/verify_artifacts.py
```
