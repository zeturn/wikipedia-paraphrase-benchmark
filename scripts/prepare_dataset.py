#!/usr/bin/env python3
"""Sample a fixed 10k Chinese Wikipedia article pilot set (seed=42)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.dataset import (  # noqa: E402
    ACGWikiSQLiteAdapter,
    load_yaml,
    resolve_path,
    row_to_article,
    stratified_sample,
    tokenize_count,
    write_jsonl,
)


def load_tokenizer(model_dir: Path):
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    if not model_dir.exists():
        return None
    try:
        return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    ap.add_argument("--limit-scan", type=int, default=0, help="Debug: only scan first N candidates")
    ap.add_argument("--force-char-tokens", action="store_true", help="Skip tokenizer; use char heuristic")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    data_cfg = cfg["data"]
    src = data_cfg["source"]
    sample_cfg = data_cfg["sample"]
    db_path = resolve_path(REPO_ROOT, src["path"])
    adapter = ACGWikiSQLiteAdapter(db_path, source_filter=src.get("source_filter", "zhwiki"))

    model_dir = resolve_path(REPO_ROOT, cfg["model"]["local_dir"])
    tokenizer = None if args.force_char_tokens else load_tokenizer(model_dir)
    token_mode = "official_tokenizer" if tokenizer is not None else "char_heuristic_fallback"
    print(f"source_db={db_path} token_mode={token_mode}")

    # Stage 1: scan candidates with cheap length proxy (char_count) for stratification.
    # Stage 2: run official tokenizer only on the selected 10k (and write token_count).
    exclusion = {"scanned": 0}
    articles = []
    for row in adapter.iter_candidates(
        min_wikitext_chars=int(sample_cfg.get("min_wikitext_chars", 40)),
        exclude_disambiguation=bool(sample_cfg.get("exclude_disambiguation", False)),
    ):
        exclusion["scanned"] += 1
        art = row_to_article(
            row,
            snapshot_date=src.get("snapshot_date", ""),
            source_path=str(db_path),
            language=src.get("language", "zh"),
        )
        # Proxy token count for stratified sampling; replaced below for final sample.
        art.token_count = max(1, int((art.char_count or len(art.plain_text or art.wikitext)) * 0.7))
        articles.append(art)
        if args.limit_scan and len(articles) >= args.limit_scan:
            break

    n = int(sample_cfg["n_articles"])
    seed = int(sample_cfg.get("seed", cfg["experiment"]["seed"]))
    chosen = stratified_sample(
        articles,
        n=min(n, len(articles)),
        seed=seed,
        n_strata=int(sample_cfg.get("length_strata", 10)),
    )
    for art in chosen:
        body_for_tokens = art.plain_text or art.wikitext
        art.token_count = tokenize_count(tokenizer, body_for_tokens)

    out_articles = resolve_path(REPO_ROOT, sample_cfg["output_articles"])
    out_manifest = resolve_path(REPO_ROOT, sample_cfg["output_manifest"])
    rows = [a.to_dict() for a in chosen]
    write_jsonl(out_articles, rows)

    # Dataset fingerprint over article_ids + source hashes.
    import hashlib

    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r['article_id']}:{r['source_sha256']}\n".encode())
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_requested": n,
        "n_selected": len(rows),
        "n_candidates_scanned": exclusion["scanned"],
        "seed": seed,
        "length_strata": int(sample_cfg.get("length_strata", 10)),
        "token_mode": token_mode,
        "source": {
            "adapter": src.get("adapter"),
            "path": str(db_path),
            "source_filter": src.get("source_filter"),
            "snapshot_date": src.get("snapshot_date"),
            "license_note": src.get("license_note"),
        },
        "dataset_sha256": h.hexdigest(),
        "article_ids": [r["article_id"] for r in rows],
        "output_articles": str(out_articles),
        "notes": [
            "article_id uses zhwiki-<legacy_page_id> (original Wikipedia page id).",
            "Dense ACGWiki page_id is retained separately and is not a Wikipedia id.",
            "Redirect pages are not present as articles in this DB; redirects live in redirects table.",
        ],
    }
    out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_articles} n={len(rows)}")
    print(f"wrote {out_manifest} dataset_sha256={manifest['dataset_sha256']}")


if __name__ == "__main__":
    main()
