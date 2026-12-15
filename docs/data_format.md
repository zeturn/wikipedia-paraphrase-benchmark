# Data formats

## Pilot sample (`data/sample/articles.jsonl`)

One JSON object per line (`ensure_ascii=False`), including:

- `article_id` (`zhwiki-<legacy_page_id>`)
- `legacy_page_id`, `page_id`, `revision_id`, `title`, `source_url`
- `wikitext`, `plain_text`, `infobox_json`, `infobox_text`
- `source_sha256`, `snapshot_date`, `token_count`, `length_stratum`

## Shards (`data/shards/shard_XXX.jsonl`)

Chunk records with `chunk_id`, `article_id`, `section_id`, `chunk_index`, `content_type`, `text`, token estimates.

## Run outputs (`outputs/<run_id>/`)

- `chunks/shard_XXX.jsonl` — generation records (success/failed/passthrough)
- `attempts/` — raw attempt logs
- `articles.jsonl` / `articles.parquet` — reassembled articles
- `failures.jsonl`, `metrics.json`, `quality_report.md`
- `human_review.csv`, `human_review.html`

Failed chunks keep `rewritten_text: null` and retain `raw_model_output` / `error_message`.
