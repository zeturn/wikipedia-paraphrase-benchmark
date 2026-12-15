#!/usr/bin/env python3
"""Split data/sample/articles.jsonl into git-safe parts (< max-bytes each)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.dataset import load_yaml, resolve_path  # noqa: E402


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
    ap.add_argument(
        "--max-bytes",
        type=int,
        default=45 * 1024 * 1024,
        help="Max size per part (default 45 MiB, under GitHub 50MB soft limit)",
    )
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    articles = resolve_path(REPO_ROOT, cfg["data"]["sample"]["output_articles"])
    manifest_path = resolve_path(REPO_ROOT, cfg["data"]["sample"]["output_manifest"])
    if not articles.exists():
        raise SystemExit(f"missing {articles}; run prepare_dataset.py first")

    parts_dir = articles.parent / "parts"
    if parts_dir.exists():
        for old in parts_dir.glob("articles.jsonl.part*"):
            old.unlink()
    parts_dir.mkdir(parents=True, exist_ok=True)

    part_idx = 0
    part_size = 0
    out = None
    part_paths: list[Path] = []
    n_lines = 0

    def open_part(i: int):
        p = parts_dir / f"articles.jsonl.part{i:03d}"
        part_paths.append(p)
        return p.open("wb")

    with articles.open("rb") as src:
        out = open_part(part_idx)
        for line in src:
            if part_size and part_size + len(line) > args.max_bytes:
                out.close()
                part_idx += 1
                part_size = 0
                out = open_part(part_idx)
            out.write(line)
            part_size += len(line)
            n_lines += 1
    if out is not None:
        out.close()

    digest = sha256_file(articles)
    index = {
        "source": "articles.jsonl",
        "n_parts": len(part_paths),
        "n_lines": n_lines,
        "max_bytes": args.max_bytes,
        "sha256": digest,
        "parts": [p.name for p in part_paths],
    }
    index_path = parts_dir / "index.json"
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        man["dataset_sha256"] = digest
        man["parts_index"] = str(index_path.relative_to(REPO_ROOT)).replace("\\", "/")
        # Prefer portable relative path in committed manifest.
        man["output_articles"] = str(articles.relative_to(REPO_ROOT)).replace("\\", "/")
        manifest_path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"packed {n_lines} lines into {len(part_paths)} parts under {parts_dir}")
    for p in part_paths:
        print(f"  {p.name}: {p.stat().st_size} bytes")
    print(f"sha256={digest}")


if __name__ == "__main__":
    main()
