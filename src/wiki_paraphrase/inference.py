from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wiki_paraphrase.prompting import build_completion_prompt, extract_rewrite
from wiki_paraphrase.schemas import ChunkRecord, GenerationResult
from wiki_paraphrase.validation import validate_generation


@dataclass
class InferConfig:
    model_id: str
    model_revision: str
    model_dir: Path
    prompt_template: str
    prompt_version: str
    temperature: float = 0.3
    top_p: float = 0.95
    top_k: int = -1
    seed: int = 42
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.85
    enable_prefix_caching: bool = True
    tensor_parallel_size: int = 1
    max_tokens_ratio: float = 1.5
    max_tokens_bias: int = 128
    stop_sequences: list[str] | None = None
    end_marker: str = "[END_REWRITE]"
    max_attempts: int = 2
    dtype: str = "bfloat16"
    run_id: str = "dry-run"


def derive_request_seed(global_seed: int, chunk_id: str) -> int:
    h = 0
    for ch in chunk_id:
        h = (h * 131 + ord(ch)) % 2_147_483_647
    return (global_seed * 1_000_003 + h) % 2_147_483_647


def compute_max_tokens(source_tokens: int, ratio: float, bias: int, max_model_len: int, prompt_tokens: int) -> int:
    want = int(math.ceil(source_tokens * ratio)) + bias
    room = max_model_len - prompt_tokens - 8
    if room <= 0:
        raise ValueError("prompt exceeds max_model_len budget")
    return max(16, min(want, room))


class DryRunEngine:
    """CPU-only stub for local tests. Does not load the 30B model."""

    def __init__(self, cfg: InferConfig) -> None:
        self.cfg = cfg

    def generate_one(self, chunk: ChunkRecord, tokenizer: Any = None) -> GenerationResult:
        t0 = time.perf_counter()
        if chunk.content_type == "passthrough":
            return GenerationResult(
                run_id=self.cfg.run_id,
                article_id=chunk.article_id,
                revision_id=chunk.revision_id,
                section_id=chunk.section_id,
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                content_type=chunk.content_type,
                original_text=chunk.text,
                rewritten_text=chunk.text,
                raw_model_output=None,
                source_sha256=chunk.source_sha256,
                input_tokens=chunk.token_count,
                prompt_tokens=0,
                output_tokens=0,
                model_id=self.cfg.model_id,
                model_revision=self.cfg.model_revision,
                prompt_version=self.cfg.prompt_version,
                seed=derive_request_seed(self.cfg.seed, chunk.chunk_id),
                temperature=self.cfg.temperature,
                finish_reason="passthrough",
                stop_reason="passthrough",
                status="passthrough",
                validation_flags=["passthrough"],
                attempt_count=0,
                latency_seconds=time.perf_counter() - t0,
            )

        prompt = build_completion_prompt(self.cfg.prompt_template, chunk.text)
        # Deterministic pseudo-paraphrase for dry-run plumbing tests only.
        faux = (
            chunk.text.replace("是", "为").replace("的", "之")
            + "\n"
            + self.cfg.end_marker
        )
        rewritten, flags = extract_rewrite(faux, self.cfg.end_marker)
        flags = validate_generation(chunk.text, rewritten, finish_reason="stop", flags=flags)
        return GenerationResult(
            run_id=self.cfg.run_id,
            article_id=chunk.article_id,
            revision_id=chunk.revision_id,
            section_id=chunk.section_id,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            content_type=chunk.content_type,
            original_text=chunk.text,
            rewritten_text=rewritten,
            raw_model_output=faux,
            source_sha256=chunk.source_sha256,
            input_tokens=chunk.token_count,
            prompt_tokens=len(prompt),
            output_tokens=len(faux),
            model_id=self.cfg.model_id,
            model_revision=self.cfg.model_revision,
            prompt_version=self.cfg.prompt_version,
            seed=derive_request_seed(self.cfg.seed, chunk.chunk_id),
            temperature=self.cfg.temperature,
            finish_reason="stop",
            stop_reason=self.cfg.end_marker,
            status="success" if rewritten else "failed",
            validation_flags=flags + ["dry_run_stub"],
            attempt_count=1,
            latency_seconds=time.perf_counter() - t0,
            error_message=None if rewritten else "dry_run_empty",
        )


class VLLMEngine:
    """vLLM offline completion engine (Base model: LLM.generate, no chat template)."""

    def __init__(self, cfg: InferConfig) -> None:
        self.cfg = cfg
        try:
            from vllm import LLM, SamplingParams  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "vLLM is not installed in this environment. "
                "On GB200 nodes install the site ARM64/CUDA 12.8+ vLLM build. "
                "Do not copy an x86_64 venv to the cluster."
            ) from e
        self._SamplingParams = SamplingParams
        self.llm = LLM(
            model=str(cfg.model_dir),
            tokenizer=str(cfg.model_dir),
            dtype=cfg.dtype,
            tensor_parallel_size=cfg.tensor_parallel_size,
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            enable_prefix_caching=cfg.enable_prefix_caching,
            trust_remote_code=True,
        )

    def generate_batch(self, chunks: list[ChunkRecord], tokenizer: Any) -> list[GenerationResult]:
        results: list[GenerationResult] = []
        pending: list[tuple[ChunkRecord, str, int, int]] = []
        for ch in chunks:
            if ch.content_type == "passthrough":
                results.append(DryRunEngine(self.cfg).generate_one(ch))
                continue
            prompt = build_completion_prompt(self.cfg.prompt_template, ch.text)
            prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
            max_tokens = compute_max_tokens(
                ch.token_count,
                self.cfg.max_tokens_ratio,
                self.cfg.max_tokens_bias,
                self.cfg.max_model_len,
                prompt_tokens,
            )
            pending.append((ch, prompt, prompt_tokens, max_tokens))

        # Group by max_tokens for fewer SamplingParams variants when possible.
        by_mt: dict[int, list[tuple[ChunkRecord, str, int, int]]] = {}
        for item in pending:
            by_mt.setdefault(item[3], []).append(item)

        for max_tokens, group in by_mt.items():
            for attempt in range(1, self.cfg.max_attempts + 1):
                prompts = [g[1] for g in group]
                seeds = [derive_request_seed(self.cfg.seed + attempt - 1, g[0].chunk_id) for g in group]
                # vLLM SamplingParams: one seed per request via overrides when supported.
                sp = self._SamplingParams(
                    temperature=self.cfg.temperature,
                    top_p=self.cfg.top_p,
                    top_k=self.cfg.top_k if self.cfg.top_k is not None else -1,
                    max_tokens=max_tokens,
                    seed=self.cfg.seed,
                    stop=self.cfg.stop_sequences or [self.cfg.end_marker, "[原文]"],
                    n=1,
                )
                t0 = time.perf_counter()
                outputs = self.llm.generate(prompts, sp, use_tqdm=False)
                dt = time.perf_counter() - t0
                per = dt / max(1, len(group))
                retry_group: list[tuple[ChunkRecord, str, int, int]] = []
                for (ch, prompt, prompt_tokens, _), out, seed in zip(group, outputs, seeds):
                    raw = out.outputs[0].text if out.outputs else ""
                    finish = getattr(out.outputs[0], "finish_reason", None) if out.outputs else None
                    rewritten, flags = extract_rewrite(raw, self.cfg.end_marker)
                    flags = validate_generation(ch.text, rewritten, finish_reason=finish, flags=flags)
                    status = "success" if rewritten and "failed" not in flags else "failed"
                    if status == "failed" and attempt < self.cfg.max_attempts:
                        retry_group.append((ch, prompt, prompt_tokens, max_tokens))
                        continue
                    results.append(
                        GenerationResult(
                            run_id=self.cfg.run_id,
                            article_id=ch.article_id,
                            revision_id=ch.revision_id,
                            section_id=ch.section_id,
                            chunk_id=ch.chunk_id,
                            chunk_index=ch.chunk_index,
                            content_type=ch.content_type,
                            original_text=ch.text,
                            rewritten_text=rewritten if status == "success" else None,
                            raw_model_output=raw,
                            source_sha256=ch.source_sha256,
                            input_tokens=ch.token_count,
                            prompt_tokens=prompt_tokens,
                            output_tokens=len(getattr(out.outputs[0], "token_ids", []) or []),
                            model_id=self.cfg.model_id,
                            model_revision=self.cfg.model_revision,
                            prompt_version=self.cfg.prompt_version,
                            seed=seed,
                            temperature=self.cfg.temperature,
                            finish_reason=str(finish) if finish is not None else None,
                            stop_reason=self.cfg.end_marker if self.cfg.end_marker in (raw or "") else None,
                            status=status,
                            validation_flags=flags,
                            attempt_count=attempt,
                            latency_seconds=per,
                            error_message=None if status == "success" else ",".join(flags),
                        )
                    )
                group = retry_group
                if not group:
                    break
        results.sort(key=lambda r: (r.article_id, r.chunk_index))
        return results
