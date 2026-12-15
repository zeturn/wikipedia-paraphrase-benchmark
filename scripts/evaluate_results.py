#!/usr/bin/env python3
"""Compute automatic quality/ops metrics and write quality_report.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.checkpoint import atomic_write_json, atomic_write_text  # noqa: E402
from wiki_paraphrase.dataset import load_yaml, read_jsonl, resolve_path  # noqa: E402
from wiki_paraphrase.metrics import estimate_full_corpus_gpu_hours, summarize_chunk_results  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--gpu-hours", type=float, default=0.0, help="Measured GPU-hours for this run")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    run_dir = resolve_path(REPO_ROOT, cfg["paths"]["outputs_dir"]) / args.run_id

    chunk_rows = []
    for p in sorted((run_dir / "chunks").glob("shard_*.jsonl")):
        chunk_rows.extend(read_jsonl(p))
    articles = read_jsonl(run_dir / "articles.jsonl") if (run_dir / "articles.jsonl").exists() else []

    chunk_metrics = summarize_chunk_results(chunk_rows)
    art_status = {}
    for a in articles:
        art_status[a["status"]] = art_status.get(a["status"], 0) + 1
    article_success_rate = (
        art_status.get("success", 0) / len(articles) if articles else None
    )

    pilot_chars = sum(len(a.get("original_body") or "") for a in articles)
    full_est = estimate_full_corpus_gpu_hours(
        pilot_output_tokens=int(chunk_metrics.get("total_output_tokens") or 0),
        pilot_gpu_hours=float(args.gpu_hours),
        pilot_char_count=float(pilot_chars or 1),
    )

    metrics = {
        "run_id": args.run_id,
        "article_success_rate": article_success_rate,
        "article_status_counts": art_status,
        "chunk_metrics": chunk_metrics,
        "gpu_hours_measured": args.gpu_hours,
        "full_corpus_extrapolation": full_est,
        "caveats": [
            "Automatic metrics are risk screens, not semantic fidelity proofs.",
            "Low n-gram overlap does not imply better paraphrase quality.",
            "Number retention does not prove factual correctness.",
            "GPU throughput fields require measured --gpu-hours from cluster logs.",
        ],
    }
    atomic_write_json(run_dir / "metrics.json", metrics)

    report = [
        f"# Quality report — `{args.run_id}`",
        "",
        "## Automatic checks",
        "",
        f"- Articles: {len(articles)} | status={art_status}",
        f"- Article success rate: {article_success_rate}",
        f"- Chunks: {chunk_metrics.get('n_chunks')} | success_rate={chunk_metrics.get('chunk_success_rate')}",
        f"- Empty output rate: {chunk_metrics.get('empty_output_rate')}",
        f"- Truncation rate: {chunk_metrics.get('truncation_rate')}",
        f"- Mean length ratio: {chunk_metrics.get('mean_length_ratio')}",
        f"- Mean char edit distance (norm): {chunk_metrics.get('mean_char_edit_distance_norm')}",
        f"- Mean char 3-gram overlap: {chunk_metrics.get('mean_char_trigram_overlap')}",
        f"- Mean number retention: {chunk_metrics.get('mean_number_retention')}",
        "",
        "## Throughput",
        "",
        f"- Measured GPU hours: {args.gpu_hours}",
        f"- Output tokens: {chunk_metrics.get('total_output_tokens')}",
        f"- Output tokens/sec (from recorded latency): {chunk_metrics.get('output_tokens_per_second')}",
        f"- Full-corpus extrapolation: {json.dumps(full_est, ensure_ascii=False)}",
        "",
        "## Interpretation notes",
        "",
        "- Do not treat automatic scores as paraphrase quality labels.",
        "- Use `human_review.html` for factual error / omission / rewrite-degree judgments.",
        "- This report does not invent unaudited GPU or quality numbers.",
        "",
    ]
    atomic_write_text(run_dir / "quality_report.md", "\n".join(report))
    print(f"wrote {run_dir / 'metrics.json'}")
    print(f"wrote {run_dir / 'quality_report.md'}")


if __name__ == "__main__":
    main()
