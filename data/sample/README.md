# Pilot sample (generated locally)

Frozen 10k article JSONL is **not** stored in git (large wikitext payloads).

Regenerate:

```bash
python scripts/download_model.py
python scripts/prepare_dataset.py
python scripts/tokenize_dataset.py --require-tokenizer
```

Outputs: `articles.jsonl`, `manifest.json` (see `configs/experiment.yaml`).
