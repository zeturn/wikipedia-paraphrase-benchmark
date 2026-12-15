from __future__ import annotations

import hashlib
import re
from typing import Any, Callable

from wiki_paraphrase.schemas import ArticleRecord, ChunkRecord

SECTION_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.MULTILINE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])\s*")

# Heuristic: keep code/math/table-ish blocks as passthrough.
PASSTHROUGH_BLOCK_RE = re.compile(
    r"(<(?:math|code|syntaxhighlight|source|pre|gallery)[\s>].*?</(?:math|code|syntaxhighlight|source|pre|gallery)>)"
    r"|(\{\|(?:.|\n)*?\|\})",
    re.IGNORECASE,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_sections(wikitext: str) -> list[tuple[str, str, str]]:
    """Return list of (section_id, section_title, body)."""
    matches = list(SECTION_RE.finditer(wikitext))
    if not matches:
        return [("sec-0", "", wikitext.strip())]

    sections: list[tuple[str, str, str]] = []
    # Lead before first heading
    lead = wikitext[: matches[0].start()].strip()
    if lead:
        sections.append(("sec-0", "", lead))
    for i, m in enumerate(matches):
        title = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(wikitext)
        body = wikitext[start:end].strip()
        sections.append((f"sec-{i + 1}", title, body))
    return sections


def _pack_units(
    units: list[str],
    *,
    count_tokens: Callable[[str], int],
    target: int,
    maximum: int,
) -> list[str]:
    chunks: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        ut = count_tokens(unit)
        if ut > maximum:
            # Hard-split oversized unit by characters approximating token budget.
            # Still no silent drop: emit multiple pieces covering full text.
            approx_chars = max(32, int(len(unit) * maximum / max(ut, 1)))
            for i in range(0, len(unit), approx_chars):
                piece = unit[i : i + approx_chars]
                if buf and buf_tokens + count_tokens(piece) > maximum:
                    chunks.append("\n".join(buf).strip())
                    buf, buf_tokens = [], 0
                buf.append(piece)
                buf_tokens += count_tokens(piece)
                if buf_tokens >= target:
                    chunks.append("\n".join(buf).strip())
                    buf, buf_tokens = [], 0
            continue
        if buf and buf_tokens + ut > maximum:
            chunks.append("\n".join(buf).strip())
            buf, buf_tokens = [], 0
        buf.append(unit)
        buf_tokens += ut
        if buf_tokens >= target:
            chunks.append("\n".join(buf).strip())
            buf, buf_tokens = [], 0
    if buf:
        chunks.append("\n".join(buf).strip())
    return [c for c in chunks if c]


def paragraph_sentence_units(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for p in paras:
        sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(p) if s.strip()]
        if len(sents) <= 1:
            units.append(p)
        else:
            units.extend(sents)
    return units


def extract_passthrough_and_body(text: str) -> tuple[list[tuple[str, str]], str]:
    """Return (passthrough_blocks, cleaned_text_with_placeholders_removed)."""
    blocks: list[tuple[str, str]] = []
    cleaned = text

    def repl(m: re.Match[str]) -> str:
        block = m.group(0)
        reason = "structured_block"
        blocks.append((block, reason))
        return "\n"

    cleaned = PASSTHROUGH_BLOCK_RE.sub(repl, cleaned)
    return blocks, cleaned


def chunk_article(
    article: ArticleRecord,
    *,
    count_tokens: Callable[[str], int],
    target_tokens: int = 1024,
    max_tokens: int = 1536,
    preserve_section_titles: bool = True,
    max_tokens_ratio: float = 1.5,
    max_tokens_bias: int = 128,
) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    idx = 0

    # Infobox as separate content.
    if article.infobox_text and article.infobox_text.strip():
        ib = article.infobox_text.strip()
        tc = count_tokens(ib)
        chunks.append(
            ChunkRecord(
                chunk_id=f"{article.article_id}::infobox::0",
                article_id=article.article_id,
                revision_id=article.revision_id,
                section_id="infobox",
                section_title="Infobox",
                chunk_index=idx,
                content_type="infobox",
                text=ib,
                source_sha256=_sha(ib),
                token_count=tc,
                estimated_output_tokens=int(tc * max_tokens_ratio) + max_tokens_bias,
            )
        )
        idx += 1

    body_source = article.wikitext or article.plain_text
    for section_id, section_title, body in split_sections(body_source):
        passthroughs, cleaned = extract_passthrough_and_body(body)
        for pi, (block, reason) in enumerate(passthroughs):
            tc = count_tokens(block)
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{article.article_id}::{section_id}::pass::{pi}",
                    article_id=article.article_id,
                    revision_id=article.revision_id,
                    section_id=section_id,
                    section_title=section_title,
                    chunk_index=idx,
                    content_type="passthrough",
                    text=block,
                    source_sha256=_sha(block),
                    token_count=tc,
                    estimated_output_tokens=0,
                    passthrough_reason=reason,
                )
            )
            idx += 1

        prefix = ""
        if preserve_section_titles and section_title:
            prefix = f"## {section_title}\n\n"
        units = paragraph_sentence_units(cleaned)
        packed = _pack_units(units, count_tokens=count_tokens, target=target_tokens, maximum=max_tokens)
        if not packed and cleaned.strip():
            packed = [cleaned.strip()]
        for local_i, piece in enumerate(packed):
            text = prefix + piece if local_i == 0 and prefix else piece
            tc = count_tokens(text)
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{article.article_id}::{section_id}::body::{local_i}",
                    article_id=article.article_id,
                    revision_id=article.revision_id,
                    section_id=section_id,
                    section_title=section_title,
                    chunk_index=idx,
                    content_type="body",
                    text=text,
                    source_sha256=_sha(text),
                    token_count=tc,
                    estimated_output_tokens=int(tc * max_tokens_ratio) + max_tokens_bias,
                )
            )
            idx += 1
            # Only attach section title once.
            prefix = ""

    # Ensure contiguous chunk_index
    for i, ch in enumerate(chunks):
        ch.chunk_index = i
    return chunks


def balance_shards(
    chunks: list[ChunkRecord],
    n_shards: int,
) -> list[list[ChunkRecord]]:
    """Greedy load balance by estimated input+output tokens."""
    shards: list[list[ChunkRecord]] = [[] for _ in range(n_shards)]
    loads = [0] * n_shards
    ordered = sorted(
        chunks,
        key=lambda c: -(c.token_count + c.estimated_output_tokens),
    )
    for ch in ordered:
        if ch.content_type == "passthrough":
            # Still assign for completeness / merge ordering.
            j = loads.index(min(loads))
        else:
            j = loads.index(min(loads))
        shards[j].append(ch)
        loads[j] += ch.token_count + max(ch.estimated_output_tokens, 0)
    for shard in shards:
        shard.sort(key=lambda c: (c.article_id, c.chunk_index))
    return shards
