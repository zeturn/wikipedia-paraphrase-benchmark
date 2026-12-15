from __future__ import annotations

from collections import Counter
from typing import Any

from wiki_paraphrase.validation import (
    levenshtein_ratio,
    ngram_overlap,
    number_retention,
    repetition_rate,
)


def summarize_chunk_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_chunks": 0}

    statuses = Counter(r.get("status") for r in rows)
    success = statuses.get("success", 0) + statuses.get("passthrough", 0)
    empty = sum(1 for r in rows if "empty_output" in (r.get("validation_flags") or []))
    trunc = sum(1 for r in rows if "truncated" in (r.get("validation_flags") or []))
    reps = []
    ratios = []
    edits = []
    overlaps = []
    num_rates = []
    out_tokens = 0
    in_tokens = 0
    latency = 0.0

    for r in rows:
        orig = r.get("original_text") or ""
        rew = r.get("rewritten_text")
        out_tokens += int(r.get("output_tokens") or 0)
        in_tokens += int(r.get("prompt_tokens") or r.get("input_tokens") or 0)
        latency += float(r.get("latency_seconds") or 0)
        if rew is None:
            continue
        ratios.append(len(rew) / max(1, len(orig)))
        reps.append(repetition_rate(rew))
        edits.append(1.0 - levenshtein_ratio(orig, rew))
        overlaps.append(ngram_overlap(orig, rew, 3))
        num_rates.append(float(number_retention(orig, rew)["retention_rate"]))

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "n_chunks": n,
        "status_counts": dict(statuses),
        "chunk_success_rate": success / n,
        "empty_output_rate": empty / n,
        "truncation_rate": trunc / n,
        "mean_repetition_rate": mean(reps),
        "mean_length_ratio": mean(ratios),
        "mean_char_edit_distance_norm": mean(edits),
        "mean_char_trigram_overlap": mean(overlaps),
        "mean_number_retention": mean(num_rates),
        "total_input_tokens": in_tokens,
        "total_output_tokens": out_tokens,
        "total_latency_seconds": latency,
        "output_tokens_per_second": out_tokens / latency if latency > 0 else None,
        "definitions": {
            "chunk_success_rate": "share of chunks with status in {success, passthrough}",
            "empty_output_rate": "share with empty_output validation flag",
            "truncation_rate": "share with truncated flag (finish_reason=length)",
            "mean_length_ratio": "mean(len(rewritten)/len(original)) over successful rewrites",
            "mean_char_edit_distance_norm": "mean normalized Levenshtein distance",
            "mean_char_trigram_overlap": "mean character 3-gram overlap vs source",
            "mean_number_retention": "mean fraction of source digit tokens retained",
            "caveat": "Low overlap ≠ high quality; number match ≠ factual fidelity.",
        },
    }


def estimate_full_corpus_gpu_hours(
    *,
    pilot_output_tokens: int,
    pilot_gpu_hours: float,
    full_corpus_char_estimate: float = 1.557e9,
    pilot_char_count: float,
) -> dict[str, Any]:
    if pilot_char_count <= 0 or pilot_gpu_hours <= 0:
        return {"status": "insufficient_pilot_timing"}
    scale = full_corpus_char_estimate / pilot_char_count
    return {
        "pilot_gpu_hours": pilot_gpu_hours,
        "pilot_output_tokens": pilot_output_tokens,
        "scale_by_chars": scale,
        "estimated_full_gpu_hours": pilot_gpu_hours * scale,
        "note": "Linear extrapolation by character mass; validate after scaling tests.",
    }
