# Experiment design

## Goal

Pilot an **information-preserving** Chinese Wikipedia paraphrase benchmark using an uninstruction-tuned **Base** LM:

- Model: `Qwen/Qwen3-30B-A3B-Base` (BF16, no quantization, no Instruct/Chat/Thinking)
- Sample: fixed **10,000 articles** (not paragraphs), seed `42`
- Engine: vLLM offline `LLM.generate()` completion (few-shot text), 1 GPU = 1 worker

## Source data (local)

Observed in this workspace:

- SQLite DB: `../ACGWiki/data/acgwiki.db`
- Filter: `source='zhwiki'` (~1,505,690 articles)
- Snapshot metadata: Chinese Wikipedia **2026-02-01**, normalized to zh-CN
- Identifiers: `legacy_page_id` = original Wikipedia page id; dense `page_id` is local-only
- Fields used: title, rev_id, wikitext, plain_text, infobox_json/text, categories_json

Raw DB is **read-only**; never modified by this pipeline.

## Sampling

1. Exclude empty/short wikitext (`min_wikitext_chars`).
2. Stratify by length percentiles (10 strata) using a cheap length proxy, then assign official tokenizer counts to the selected 10k when weights/tokenizer are available.
3. Freeze `data/sample/articles.jsonl` + `manifest.json` (`dataset_sha256`).

## Chunking

- Target 1024 / max 1536 tokens; section → paragraph → sentence packing
- No silent truncation of content; oversized units are split but fully covered
- No overlapping generation windows
- Infobox handled separately; structured math/code/tables may be passthrough with logging

## Evaluation policy

Automatic metrics are **risk screens only**. Human review HTML/CSV is required for claims about factual fidelity.
