from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SCHEMA_VERSION = "1.0"


@dataclass
class ArticleRecord:
    article_id: str
    page_id: int
    legacy_page_id: int | None
    revision_id: int | None
    title: str
    language: str
    source_url: str | None
    wikitext: str
    plain_text: str
    summary: str
    infobox_json: Any
    infobox_text: str
    categories: list[str]
    is_disambiguation: bool
    char_count: int
    source_sha256: str
    snapshot_date: str
    source_adapter: str
    source_path: str
    token_count: int | None = None
    length_stratum: int | None = None
    category_root: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChunkRecord:
    chunk_id: str
    article_id: str
    revision_id: int | None
    section_id: str
    section_title: str
    chunk_index: int
    content_type: str  # body | infobox | passthrough
    text: str
    source_sha256: str
    token_count: int
    estimated_output_tokens: int
    passthrough_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationResult:
    run_id: str
    article_id: str
    revision_id: int | None
    section_id: str
    chunk_id: str
    chunk_index: int
    content_type: str
    original_text: str
    rewritten_text: str | None
    raw_model_output: str | None
    source_sha256: str
    input_tokens: int
    prompt_tokens: int
    output_tokens: int
    model_id: str
    model_revision: str
    prompt_version: str
    seed: int
    temperature: float
    finish_reason: str | None
    stop_reason: str | None
    status: str
    validation_flags: list[str] = field(default_factory=list)
    attempt_count: int = 1
    latency_seconds: float = 0.0
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
