#!/usr/bin/env python3
"""Reassemble data/sample/articles.jsonl from git-tracked parts."""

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
    ap.add_argument("--force", action="store_true", help="Overwrite existing articles.jsonl")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    articles = resolve_path(REPO_ROOT, cfg["data"]["sample"]["output_articles"])
    parts_dir = articles.parent / "parts"
    index_path = parts_dir / "index.json"
    if not index_path.exists():
        raise SystemExit(f"missing {index_path}; sample parts not in repo?")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    part_names = index["parts"]
    for name in part_names:
        p = parts_dir / name
        if not p.exists():
            raise SystemExit(f"missing part: {p}")

    if articles.exists() and not args.force:
        got = sha256_file(articles)
        if got == index.get("sha256"):
            print(f"already assembled: {articles} sha256={got}")
            return
        raise SystemExit(f"{articles} exists with different content; pass --force to overwrite")

    articles.parent.mkdir(parents=True, exist_ok=True)
    with articles.open("wb") as out:
        for name in part_names:
            with (parts_dir / name).open("rb") as src:
                while True:
                    b = src.read(1024 * 1024)
                    if not b:
                        break
                    out.write(b)

    got = sha256_file(articles)
    expected = index.get("sha256")
    if expected and got != expected:
        articles.unlink(missing_ok=True)
        raise SystemExit(f"sha256 mismatch: got={got} expected={expected}")
    print(f"assembled {articles} from {len(part_names)} parts sha256={got}")


if __name__ == "__main__":
    main()
