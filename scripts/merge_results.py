#!/usr/bin/env python3
"""Merge shard chunk outputs into article-level JSONL + Parquet."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.checkpoint import atomic_write_json, atomic_write_text  # noqa: E402
from wiki_paraphrase.dataset import load_yaml, read_jsonl, resolve_path, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    run_dir = resolve_path(REPO_ROOT, cfg["paths"]["outputs_dir"]) / args.run_id
    chunk_dir = run_dir / "chunks"
    articles_src = resolve_path(REPO_ROOT, cfg["data"]["sample"]["output_articles"])
    articles = {r["article_id"]: r for r in read_jsonl(articles_src)}

    chunk_rows = []
    for p in sorted(chunk_dir.glob("shard_*.jsonl")):
        chunk_rows.extend(read_jsonl(p))

    # Deduplicate by chunk_id keeping last success-preferring record.
    by_id: dict[str, dict] = {}
    for r in chunk_rows:
        cid = r["chunk_id"]
        prev = by_id.get(cid)
        if prev is None:
            by_id[cid] = r
            continue
        rank = {"success": 2, "passthrough": 2, "failed": 1, "partial": 1}
        if rank.get(r.get("status"), 0) >= rank.get(prev.get("status"), 0):
            by_id[cid] = r
    chunks = list(by_id.values())
    chunks.sort(key=lambda r: (r["article_id"], r["chunk_index"]))

    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in chunks:
        grouped[r["article_id"]].append(r)

    article_out = []
    failures = []
    for aid, artsrc in articles.items():
        chs = grouped.get(aid, [])
        body_parts = []
        infobox_rewritten = None
        ok = 0
        fail = 0
        in_tok = 0
        out_tok = 0
        flags = []
        for ch in chs:
            in_tok += int(ch.get("prompt_tokens") or ch.get("input_tokens") or 0)
            out_tok += int(ch.get("output_tokens") or 0)
            flags.extend(ch.get("validation_flags") or [])
            if ch.get("status") in {"success", "passthrough"}:
                ok += 1
                text = ch.get("rewritten_text")
                if ch.get("content_type") == "infobox":
                    infobox_rewritten = text
                elif ch.get("content_type") in {"body", "passthrough"} and text is not None:
                    body_parts.append(text)
            else:
                fail += 1
                failures.append(ch)

        if not chs:
            status = "missing"
        elif fail == 0:
            status = "success"
        elif ok == 0:
            status = "failed"
        else:
            status = "partial"

        article_out.append(
            {
                "schema_version": cfg["experiment"]["schema_version"],
                "run_id": args.run_id,
                "article_id": aid,
                "revision_id": artsrc.get("revision_id"),
                "title": artsrc.get("title"),
                "language": artsrc.get("language", "zh"),
                "source_url": artsrc.get("source_url"),
                "original_body": artsrc.get("wikitext") or artsrc.get("plain_text"),
                "rewritten_body": "\n\n".join(body_parts) if body_parts else None,
                "original_infobox": artsrc.get("infobox_json"),
                "original_infobox_text": artsrc.get("infobox_text"),
                "rewritten_infobox_text": infobox_rewritten,
                "model_id": cfg["model"]["hf_id"],
                "model_revision": cfg["model"]["revision"],
                "prompt_version": cfg["experiment"]["prompt_version"],
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "chunk_count": len(chs),
                "successful_chunks": ok,
                "failed_chunks": fail,
                "status": status,
                "validation_flags": sorted(set(flags)),
                "metrics": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "successful_chunks": ok,
                    "failed_chunks": fail,
                },
            }
        )

    write_jsonl(run_dir / "articles.jsonl", article_out)
    write_jsonl(run_dir / "failures.jsonl", failures)

    # Parquet optional if pyarrow/pandas available.
    try:
        import pandas as pd

        pd.DataFrame(article_out).to_parquet(run_dir / "articles.parquet", index=False)
        parquet_ok = True
    except Exception as e:
        parquet_ok = False
        print(f"parquet skipped: {e}")

    manifest = {
        "run_id": args.run_id,
        "n_articles": len(article_out),
        "n_chunk_records": len(chunks),
        "n_failures": len(failures),
        "status_counts": {
            s: sum(1 for a in article_out if a["status"] == s)
            for s in sorted({a["status"] for a in article_out})
        },
        "articles_jsonl": str(run_dir / "articles.jsonl"),
        "articles_parquet": str(run_dir / "articles.parquet") if parquet_ok else None,
    }
    atomic_write_json(run_dir / "run_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
