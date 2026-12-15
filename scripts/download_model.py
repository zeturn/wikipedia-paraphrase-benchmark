#!/usr/bin/env python3
"""Download and pin the official Qwen3-30B-A3B-Base snapshot; write SHA256 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.dataset import load_yaml, resolve_path  # noqa: E402


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    ap.add_argument("--revision", default="", help="Override Hub revision SHA")
    ap.add_argument("--local-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Only print planned download")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    model_cfg = cfg["model"]
    hf_id = model_cfg["hf_id"]
    if hf_id != "Qwen/Qwen3-30B-A3B-Base":
        raise SystemExit(f"Refusing non-approved model id: {hf_id}")
    if model_cfg.get("allow_quantization"):
        raise SystemExit("Quantization is forbidden for this experiment")

    revision = args.revision or model_cfg["revision"]
    local_dir = resolve_path(REPO_ROOT, args.local_dir or model_cfg["local_dir"])
    print(f"model={hf_id} revision={revision} local_dir={local_dir}")
    if args.dry_run:
        print("dry-run: skipping network download")
        return

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise SystemExit("huggingface_hub required: pip install huggingface_hub") from e

    local_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=hf_id,
        revision=revision,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
    )
    files = []
    for p in sorted(Path(path).rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(path)).replace("\\", "/")
            files.append(
                {
                    "path": rel,
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
    manifest = {
        "hf_id": hf_id,
        "revision": revision,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_dir": str(local_dir),
        "file_count": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "files": files,
        "notes": [
            "Official BF16 safetensors only; no FP4/INT4/FP8 quantization.",
            "Weights themselves are architecture-agnostic; runtime must be ARM64/CUDA on GB200.",
        ],
    }
    out = REPO_ROOT / "models" / "model_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} files={len(files)} bytes={manifest['total_bytes']}")


if __name__ == "__main__":
    main()
