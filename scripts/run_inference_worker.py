#!/usr/bin/env python3
"""Process one shard with vLLM (or --dry-run). Intended for Slurm array tasks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.checkpoint import append_jsonl, load_completed_chunk_ids, make_run_id  # noqa: E402
from wiki_paraphrase.dataset import load_yaml, read_jsonl, resolve_path  # noqa: E402
from wiki_paraphrase.inference import DryRunEngine, InferConfig, VLLMEngine  # noqa: E402
from wiki_paraphrase.prompting import load_prompt_template, prompt_hash  # noqa: E402
from wiki_paraphrase.schemas import ChunkRecord  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    ap.add_argument("--shard-id", type=int, default=-1, help="default: SLURM_ARRAY_TASK_ID")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    shard_id = args.shard_id
    if shard_id < 0:
        shard_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    run_id = args.run_id or os.environ.get("RUN_ID") or make_run_id(cfg["experiment"]["run_id_prefix"])

    shard_path = resolve_path(REPO_ROOT, cfg["data"]["shards"]["output_dir"]) / f"shard_{shard_id:03d}.jsonl"
    if not shard_path.exists():
        raise SystemExit(f"missing shard: {shard_path}")

    out_dir = resolve_path(REPO_ROOT, cfg["paths"]["outputs_dir"]) / run_id / "chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"shard_{shard_id:03d}.jsonl"
    attempts_path = (
        resolve_path(REPO_ROOT, cfg["paths"]["outputs_dir"]) / run_id / "attempts" / f"shard_{shard_id:03d}.jsonl"
    )

    prompt_path = resolve_path(REPO_ROOT, cfg["experiment"]["prompt_path"])
    template = load_prompt_template(prompt_path)
    infer = cfg["inference"]
    model = cfg["model"]
    icfg = InferConfig(
        model_id=model["hf_id"],
        model_revision=model["revision"],
        model_dir=resolve_path(REPO_ROOT, model["local_dir"]),
        prompt_template=template,
        prompt_version=cfg["experiment"]["prompt_version"],
        temperature=float(infer["temperature"]),
        top_p=float(infer["top_p"]),
        top_k=int(infer["top_k"]),
        seed=int(infer["seed"]),
        max_model_len=int(infer["max_model_len"]),
        gpu_memory_utilization=float(infer["gpu_memory_utilization"]),
        enable_prefix_caching=bool(infer["enable_prefix_caching"]),
        tensor_parallel_size=int(infer["tensor_parallel_size"]),
        max_tokens_ratio=float(infer["max_tokens_ratio"]),
        max_tokens_bias=int(infer["max_tokens_bias"]),
        stop_sequences=list(infer.get("stop_sequences") or []),
        end_marker=str(infer.get("end_marker") or "[END_REWRITE]"),
        max_attempts=int(infer.get("max_attempts", 2)),
        dtype=str(infer.get("dtype") or "bfloat16"),
        run_id=run_id,
    )

    done = load_completed_chunk_ids(out_path)
    rows = read_jsonl(shard_path)
    chunks = []
    for r in rows:
        fields = {k: r.get(k) for k in ChunkRecord.__dataclass_fields__}
        ch = ChunkRecord(**fields)
        if ch.chunk_id in done:
            continue
        chunks.append(ch)
    if args.limit:
        chunks = chunks[: args.limit]

    print(
        f"run_id={run_id} shard={shard_id} pending={len(chunks)} done={len(done)} "
        f"cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES')} prompt_sha={prompt_hash(template)[:12]}"
    )
    if not chunks:
        print("nothing to do")
        return

    if args.dry_run:
        engine: DryRunEngine | VLLMEngine = DryRunEngine(icfg)
        results = [engine.generate_one(ch) for ch in chunks]
    else:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(icfg.model_dir), trust_remote_code=True)
        except Exception as e:
            raise SystemExit(f"failed to load tokenizer from {icfg.model_dir}: {e}") from e
        engine = VLLMEngine(icfg)
        results = engine.generate_batch(chunks, tokenizer)

    append_jsonl(out_path, [r.to_dict() for r in results])
    append_jsonl(attempts_path, [r.to_dict() for r in results])
    ok = sum(1 for r in results if r.status in {"success", "passthrough"})
    print(f"wrote {out_path} results={len(results)} ok={ok}")


if __name__ == "__main__":
    main()
