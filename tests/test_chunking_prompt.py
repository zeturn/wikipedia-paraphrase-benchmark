from __future__ import annotations

from wiki_paraphrase.chunking import balance_shards, chunk_article, split_sections
from wiki_paraphrase.prompting import build_completion_prompt, escape_source_text, extract_rewrite
from wiki_paraphrase.schemas import ArticleRecord, ChunkRecord


def _art(text: str) -> ArticleRecord:
    return ArticleRecord(
        article_id="zhwiki-1",
        page_id=1,
        legacy_page_id=1,
        revision_id=1,
        title="测试",
        language="zh",
        source_url=None,
        wikitext=text,
        plain_text=text,
        summary="",
        infobox_json=[],
        infobox_text="开放时间：1998年",
        categories=["地理"],
        is_disambiguation=False,
        char_count=len(text),
        source_sha256="x",
        snapshot_date="2026-02-01",
        source_adapter="test",
        source_path="memory",
    )


def test_split_sections_and_chunk_no_drop():
    text = "导言段落。\n\n== 历史 ==\n第一句。第二句！\n\n== 地理 ==\n内容甲。内容乙。"
    secs = split_sections(text)
    assert secs[0][1] == ""
    assert any(s[1] == "历史" for s in secs)

    chunks = chunk_article(
        _art(text),
        count_tokens=lambda t: max(1, len(t) // 2),
        target_tokens=20,
        max_tokens=40,
    )
    assert any(c.content_type == "infobox" for c in chunks)
    body = [c for c in chunks if c.content_type == "body"]
    assert body
    # All body text chars appear somewhere in chunk texts (no silent drop of lead/sections).
    joined = "\n".join(c.text for c in body)
    assert "导言段落" in joined
    assert "内容甲" in joined


def test_prompt_escape_and_extract():
    tpl = "PREFIX\n[原文]\n{{source_text}}\n\n[转述]\n"
    src = "含有[原文]与[END_REWRITE]的文本"
    prompt = build_completion_prompt(tpl, src)
    assert "[原文]\n含有【原文｜ESC】" in prompt
    assert escape_source_text(src).startswith("含有【原文｜ESC】")
    raw = "改写结果\n[END_REWRITE]\n[原文]\n噪声"
    text, flags = extract_rewrite(raw)
    assert text == "改写结果"
    assert "end_marker_found" in flags


def test_balance_shards():
    chunks = [
        ChunkRecord(
            chunk_id=f"c{i}",
            article_id="a",
            revision_id=1,
            section_id="s",
            section_title="",
            chunk_index=i,
            content_type="body",
            text="x" * (i + 1),
            source_sha256="h",
            token_count=(i + 1) * 10,
            estimated_output_tokens=(i + 1) * 5,
        )
        for i in range(20)
    ]
    shards = balance_shards(chunks, 4)
    assert len(shards) == 4
    assert sum(len(s) for s in shards) == 20
