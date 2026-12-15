#!/usr/bin/env python3
"""Chunk pilot articles and balance into N shards by estimated token load."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.chunking import balance_shards, chunk_article  # noqa: E402
from wiki_paraphrase.dataset import (  # noqa: E402
    ArticleRecord,
    load_yaml,
    read_jsonl,
    resolve_path,
    tokenize_count,
    write_jsonl,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    ap.add_argument("--n-shards", type=int, default=0)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    articles_path = resolve_path(REPO_ROOT, cfg["data"]["sample"]["output_articles"])
    shard_dir = resolve_path(REPO_ROOT, cfg["data"]["shards"]["output_dir"])
    n_shards = args.n_shards or int(cfg["data"]["shards"]["n_shards"])
    chunk_cfg = cfg["chunking"]
    infer_cfg = cfg["inference"]
    model_dir = resolve_path(REPO_ROOT, cfg["model"]["local_dir"])

    tokenizer = None
    try:
        from transformers import AutoTokenizer

        if model_dir.exists():
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    except Exception as e:
        print(f"warning: tokenizer unavailable ({e}); heuristic token counts")

    def count_tokens(text: str) -> int:
        return tokenize_count(tokenizer, text)

    rows = read_jsonl(articles_path)
    all_chunks = []
    fields = set(ArticleRecord.__dataclass_fields__)
    for r in rows:
        art = ArticleRecord(**{k: r.get(k) for k in fields})
        chs = chunk_article(
            art,
            count_tokens=count_tokens,
            target_tokens=int(chunk_cfg["target_tokens"]),
            max_tokens=int(chunk_cfg["max_tokens"]),
            preserve_section_titles=bool(chunk_cfg.get("preserve_section_titles", True)),
            max_tokens_ratio=float(infer_cfg["max_tokens_ratio"]),
            max_tokens_bias=int(infer_cfg["max_tokens_bias"]),
        )
        all_chunks.extend(chs)

    shards = balance_shards(all_chunks, n_shards)
    shard_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for i, shard in enumerate(shards):
        path = shard_dir / f"shard_{i:03d}.jsonl"
        write_jsonl(path, [c.to_dict() for c in shard])
        load = sum(c.token_count + c.estimated_output_tokens for c in shard)
        summary.append({"shard": i, "n_chunks": len(shard), "estimated_tokens": load, "path": str(path)})
        print(f"shard_{i:03d}: chunks={len(shard)} est_tokens={load}")

    meta = {
        "n_shards": n_shards,
        "n_chunks_total": len(all_chunks),
        "n_articles": len(rows),
        "shards": summary,
    }
    (shard_dir / "shards_manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {shard_dir}/shards_manifest.json total_chunks={len(all_chunks)}")


if __name__ == "__main__":
    main()
