#!/usr/bin/env python3
"""Verify model manifest, sample integrity, shard coverage, and run completeness."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.dataset import load_yaml, read_jsonl, resolve_path  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--check-model-files", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    errors: list[str] = []

    print(f"platform={platform.platform()} machine={platform.machine()}")

    # Sample
    articles_path = resolve_path(REPO_ROOT, cfg["data"]["sample"]["output_articles"])
    manifest_path = resolve_path(REPO_ROOT, cfg["data"]["sample"]["output_manifest"])
    if not articles_path.exists():
        errors.append(f"missing sample articles: {articles_path}")
    else:
        rows = read_jsonl(articles_path)
        ids = [r["article_id"] for r in rows]
        if len(ids) != len(set(ids)):
            errors.append("duplicate article_id in sample")
        print(f"sample_articles={len(rows)}")
        if manifest_path.exists():
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            if man.get("n_selected") != len(rows):
                errors.append("manifest n_selected mismatch")
            print(f"dataset_sha256={man.get('dataset_sha256')}")

    # Shards
    shard_dir = resolve_path(REPO_ROOT, cfg["data"]["shards"]["output_dir"])
    shard_files = sorted(shard_dir.glob("shard_*.jsonl")) if shard_dir.exists() else []
    print(f"shard_files={len(shard_files)}")

    # Model manifest
    mm = REPO_ROOT / "models" / "model_manifest.json"
    if mm.exists():
        man = json.loads(mm.read_text(encoding="utf-8"))
        print(f"model_revision={man.get('revision')} files={man.get('file_count')}")
        if args.check_model_files:
            base = Path(man["local_dir"])
            for f in man.get("files", []):
                p = base / f["path"]
                if not p.exists():
                    errors.append(f"missing model file {f['path']}")
                    continue
                got = sha256_file(p)
                if got != f["sha256"]:
                    errors.append(f"sha256 mismatch {f['path']}")
    else:
        print("model_manifest.json not found (run download_model.py on a networked machine)")

    if args.run_id:
        run_dir = resolve_path(REPO_ROOT, cfg["paths"]["outputs_dir"]) / args.run_id
        if not (run_dir / "articles.jsonl").exists():
            errors.append("run missing articles.jsonl")
        else:
            arts = read_jsonl(run_dir / "articles.jsonl")
            print(f"run_articles={len(arts)}")

    if errors:
        print("FAILED:")
        for e in errors:
            print(" -", e)
        raise SystemExit(1)
    print("OK")


if __name__ == "__main__":
    main()
