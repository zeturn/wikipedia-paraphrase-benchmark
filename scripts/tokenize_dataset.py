#!/usr/bin/env python3
"""Recompute official tokenizer counts on the frozen pilot sample."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.dataset import load_yaml, read_jsonl, resolve_path, tokenize_count, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    ap.add_argument("--require-tokenizer", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    articles_path = resolve_path(REPO_ROOT, cfg["data"]["sample"]["output_articles"])
    model_dir = resolve_path(REPO_ROOT, cfg["model"]["local_dir"])
    rows = read_jsonl(articles_path)

    tokenizer = None
    try:
        from transformers import AutoTokenizer

        if model_dir.exists():
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    except Exception as e:
        if args.require_tokenizer:
            raise SystemExit(f"tokenizer unavailable: {e}") from e
        print(f"warning: tokenizer unavailable ({e}); using heuristic")

    for r in rows:
        text = r.get("plain_text") or r.get("wikitext") or ""
        r["token_count"] = tokenize_count(tokenizer, text)
        r["token_mode"] = "official_tokenizer" if tokenizer else "char_heuristic_fallback"
    write_jsonl(articles_path, rows)
    print(f"updated token_count for {len(rows)} articles -> {articles_path}")


if __name__ == "__main__":
    main()
