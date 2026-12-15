from __future__ import annotations

from wiki_paraphrase.dataset import stratified_sample
from wiki_paraphrase.inference import DryRunEngine, InferConfig
from wiki_paraphrase.schemas import ArticleRecord, ChunkRecord


def _make(i: int, chars: int) -> ArticleRecord:
    text = ("字" * chars) + f"-{i}"
    return ArticleRecord(
        article_id=f"zhwiki-{i}",
        page_id=i,
        legacy_page_id=i,
        revision_id=i,
        title=f"t{i}",
        language="zh",
        source_url=None,
        wikitext=text,
        plain_text=text,
        summary="",
        infobox_json=[],
        infobox_text="",
        categories=[],
        is_disambiguation=False,
        char_count=chars,
        source_sha256=str(i),
        snapshot_date="2026-02-01",
        source_adapter="test",
        source_path="memory",
        token_count=chars,
    )


def test_stratified_sample_deterministic():
    arts = [_make(i, chars=10 + (i % 50) * 20) for i in range(200)]
    a = stratified_sample(arts, n=30, seed=42, n_strata=5)
    b = stratified_sample(arts, n=30, seed=42, n_strata=5)
    assert [x.article_id for x in a] == [x.article_id for x in b]
    assert len(a) == 30
    assert len({x.article_id for x in a}) == 30


def test_dry_run_engine_passthrough_and_body():
    cfg = InferConfig(
        model_id="Qwen/Qwen3-30B-A3B-Base",
        model_revision="test",
        model_dir=__import__("pathlib").Path("."),
        prompt_template="[原文]\n{{source_text}}\n\n[转述]\n",
        prompt_version="v1",
        run_id="dry",
    )
    eng = DryRunEngine(cfg)
    passthrough = ChunkRecord(
        chunk_id="a::p",
        article_id="a",
        revision_id=1,
        section_id="s",
        section_title="",
        chunk_index=0,
        content_type="passthrough",
        text="{| table |}",
        source_sha256="h",
        token_count=3,
        estimated_output_tokens=0,
        passthrough_reason="structured_block",
    )
    r0 = eng.generate_one(passthrough)
    assert r0.status == "passthrough"
    assert r0.rewritten_text == passthrough.text

    body = ChunkRecord(
        chunk_id="a::b",
        article_id="a",
        revision_id=1,
        section_id="s",
        section_title="",
        chunk_index=1,
        content_type="body",
        text="这是测试文本。",
        source_sha256="h2",
        token_count=8,
        estimated_output_tokens=20,
    )
    r1 = eng.generate_one(body)
    assert r1.status == "success"
    assert r1.rewritten_text
    assert "dry_run_stub" in r1.validation_flags
