from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
import urllib.parse
from pathlib import Path
from typing import Any, Iterator

from wiki_paraphrase.schemas import ArticleRecord


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(repo_root: Path, maybe_relative: str | Path) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    return (repo_root / p).resolve()


class ACGWikiSQLiteAdapter:
    """Read-only adapter for ACGWiki SQLite `articles` where source='zhwiki'.

    Notes:
    - `legacy_page_id` is the original Wikipedia page_id.
    - Dense `page_id` is local to the ACGWiki rebuild and must not be presented as
      a Wikipedia page id.
    - Snapshot: Chinese Wikipedia 2026-02-01, converted to zh-CN in-source.
    """

    def __init__(self, db_path: Path, source_filter: str = "zhwiki") -> None:
        self.db_path = Path(db_path)
        self.source_filter = source_filter
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Wikipedia source DB not found: {self.db_path}")

    def connect(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def iter_candidates(
        self,
        *,
        min_wikitext_chars: int = 40,
        exclude_disambiguation: bool = False,
    ) -> Iterator[sqlite3.Row]:
        where = ["source = ?", "length(wikitext) >= ?"]
        params: list[Any] = [self.source_filter, min_wikitext_chars]
        if exclude_disambiguation:
            where.append("COALESCE(is_disambig, 0) = 0")
        sql = f"""
            SELECT page_id, legacy_page_id, rev_id, title, summary, plain_text, wikitext,
                   infobox_json, infobox_text, categories_json, char_count, is_disambig, updated_at
            FROM articles
            WHERE {' AND '.join(where)}
            ORDER BY legacy_page_id ASC, page_id ASC
        """
        with self.connect() as conn:
            for row in conn.execute(sql, params):
                yield row

    def count_candidates(self, **kwargs: Any) -> int:
        return sum(1 for _ in self.iter_candidates(**kwargs))


def row_to_article(
    row: sqlite3.Row,
    *,
    snapshot_date: str,
    source_path: str,
    language: str = "zh",
) -> ArticleRecord:
    wiki_page_id = int(row["legacy_page_id"] or row["page_id"])
    title = row["title"]
    wikitext = row["wikitext"] or ""
    try:
        cats = json.loads(row["categories_json"] or "[]")
    except json.JSONDecodeError:
        cats = []
    try:
        infobox = json.loads(row["infobox_json"] or "[]")
    except json.JSONDecodeError:
        infobox = row["infobox_json"]
    url = (
        "https://zh.wikipedia.org/wiki/"
        + urllib.parse.quote(title.replace(" ", "_"), safe="()!")
    )
    return ArticleRecord(
        article_id=f"zhwiki-{wiki_page_id}",
        page_id=int(row["page_id"]),
        legacy_page_id=int(row["legacy_page_id"]) if row["legacy_page_id"] is not None else None,
        revision_id=int(row["rev_id"]) if row["rev_id"] is not None else None,
        title=title,
        language=language,
        source_url=url,
        wikitext=wikitext,
        plain_text=row["plain_text"] or "",
        summary=row["summary"] or "",
        infobox_json=infobox,
        infobox_text=row["infobox_text"] or "",
        categories=list(cats) if isinstance(cats, list) else [],
        is_disambiguation=bool(row["is_disambig"]),
        char_count=int(row["char_count"] or len(row["plain_text"] or "")),
        source_sha256=sha256_text(wikitext),
        snapshot_date=snapshot_date,
        source_adapter="acgwiki_sqlite",
        source_path=source_path,
        category_root=(cats[0] if isinstance(cats, list) and cats else None),
    )


def estimate_token_count_chars(text: str) -> int:
    """Fallback estimator when tokenizer weights are unavailable (tests/dry-run)."""
    # Rough CJK-aware heuristic; production path uses the official tokenizer.
    return max(1, int(len(text) * 0.7))


def tokenize_count(tokenizer: Any, text: str) -> int:
    if tokenizer is None:
        return estimate_token_count_chars(text)
    return len(tokenizer.encode(text, add_special_tokens=False))


def stratified_sample(
    articles: list[ArticleRecord],
    n: int,
    seed: int,
    n_strata: int = 10,
) -> list[ArticleRecord]:
    if n >= len(articles):
        return list(articles)
    ranked = sorted(articles, key=lambda a: a.token_count or a.char_count)
    strata: dict[int, list[ArticleRecord]] = {i: [] for i in range(n_strata)}
    for idx, art in enumerate(ranked):
        stratum = min(n_strata - 1, int(idx * n_strata / max(1, len(ranked))))
        art.length_stratum = stratum
        strata[stratum].append(art)

    rng = random.Random(seed)
    # Allocate proportionally; residual by largest remainder.
    quotas = []
    for i in range(n_strata):
        share = n * (len(strata[i]) / len(ranked))
        quotas.append([i, int(math.floor(share)), share - math.floor(share)])
    assigned = sum(q[1] for q in quotas)
    leftover = n - assigned
    for i, _, rem in sorted(quotas, key=lambda x: -x[2]):
        if leftover <= 0:
            break
        quotas[i][1] += 1
        leftover -= 1

    chosen: list[ArticleRecord] = []
    for i, quota, _ in quotas:
        pool = strata[i]
        if not pool:
            continue
        take = min(quota, len(pool))
        chosen.extend(rng.sample(pool, take))

    # Top up if some strata were empty.
    if len(chosen) < n:
        remaining = [a for a in ranked if a not in chosen]
        need = n - len(chosen)
        chosen.extend(rng.sample(remaining, min(need, len(remaining))))
    return sorted(chosen, key=lambda a: (a.legacy_page_id or 0, a.page_id))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
