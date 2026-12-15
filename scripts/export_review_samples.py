#!/usr/bin/env python3
"""Export fixed human-review CSV + offline HTML (escaped) samples."""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wiki_paraphrase.checkpoint import atomic_write_text  # noqa: E402
from wiki_paraphrase.dataset import load_yaml, read_jsonl, resolve_path  # noqa: E402


def build_html(rows: list[dict], run_id: str) -> str:
    items = []
    for i, r in enumerate(rows):
        items.append(
            f"""
<article class="card" data-status="{html.escape(str(r.get('status','')))}" data-idx="{i}">
  <header>
    <div><b>{html.escape(str(r.get('title','')))}</b></div>
    <div class="meta">article_id={html.escape(str(r.get('article_id','')))}
      | status={html.escape(str(r.get('status','')))}
      | model={html.escape(str(r.get('model_id','')))}
      | prompt={html.escape(str(r.get('prompt_version','')))}</div>
  </header>
  <div class="grid">
    <section><h3>原文</h3><pre>{html.escape((r.get('original_body') or '')[:8000])}</pre></section>
    <section><h3>转述</h3><pre>{html.escape((r.get('rewritten_body') or '')[:8000])}</pre></section>
  </div>
  <details>
    <summary>Infobox</summary>
    <div class="grid">
      <pre>{html.escape(str(r.get('original_infobox_text') or ''))}</pre>
      <pre>{html.escape(str(r.get('rewritten_infobox_text') or ''))}</pre>
    </div>
  </details>
  <fieldset class="annotate">
    <legend>人工标注</legend>
    <label><input type="checkbox" data-field="fact_error"> 事实错误</label>
    <label><input type="checkbox" data-field="added_fact"> 新增事实</label>
    <label><input type="checkbox" data-field="omission"> 信息遗漏</label>
    <label>语言质量 <select data-field="language_quality"><option></option><option>差</option><option>中</option><option>好</option></select></label>
    <label>转述程度 <select data-field="rewrite_degree"><option></option><option>低</option><option>中</option><option>高</option></select></label>
  </fieldset>
</article>
"""
        )
    return f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8"/>
<title>Human review — {html.escape(run_id)}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 0; background: #f6f7f9; color: #111; }}
header.top {{ position: sticky; top: 0; background: #fff; border-bottom: 1px solid #ddd; padding: 12px 16px; z-index: 5; }}
.card {{ background: #fff; margin: 16px; padding: 16px; border: 1px solid #e5e7eb; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
pre {{ white-space: pre-wrap; word-break: break-word; background: #fafafa; padding: 8px; border: 1px solid #eee; max-height: 420px; overflow: auto; }}
.meta {{ color: #555; font-size: 12px; }}
.annotate label {{ margin-right: 12px; }}
@media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<header class="top">
  <div><b>Human review</b> — {html.escape(run_id)} （离线可用）</div>
  <div>
    <input id="q" placeholder="搜索标题/ID" />
    <select id="statusFilter"><option value="">全部状态</option>
      <option>success</option><option>partial</option><option>failed</option><option>missing</option>
    </select>
    <button id="prev">上一页</button>
    <span id="pageinfo"></span>
    <button id="next">下一页</button>
    <button id="export">导出标注 JSON</button>
  </div>
</header>
<main id="main">{"".join(items)}</main>
<script>
const cards=[...document.querySelectorAll('.card')];
let page=0, pageSize=10;
function visibleCards(){{
  const q=(document.getElementById('q').value||'').toLowerCase();
  const st=document.getElementById('statusFilter').value;
  return cards.filter(c=>{{
    const text=c.innerText.toLowerCase();
    const okQ=!q || text.includes(q);
    const okS=!st || c.dataset.status===st;
    return okQ && okS;
  }});
}}
function render(){{
  const vis=visibleCards();
  cards.forEach(c=>c.style.display='none');
  const start=page*pageSize;
  vis.slice(start,start+pageSize).forEach(c=>c.style.display='block');
  document.getElementById('pageinfo').textContent=`${{page+1}} / ${{Math.max(1, Math.ceil(vis.length/pageSize))}} (${{vis.length}})`;
}}
document.getElementById('q').oninput=()=>{{page=0;render();}};
document.getElementById('statusFilter').onchange=()=>{{page=0;render();}};
document.getElementById('prev').onclick=()=>{{page=Math.max(0,page-1);render();}};
document.getElementById('next').onclick=()=>{{page=page+1;render();}};
document.getElementById('export').onclick=()=>{{
  const out=[];
  cards.forEach(c=>{{
    const id=c.querySelector('.meta')?.textContent||'';
    const ann={{article:id}};
    c.querySelectorAll('[data-field]').forEach(el=>{{
      const k=el.getAttribute('data-field');
      ann[k]=el.type==='checkbox'?el.checked:el.value;
    }});
    out.push(ann);
  }});
  const blob=new Blob([JSON.stringify(out,null,2)],{{type:'application/json'}});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='human_review_annotations.json'; a.click();
}};
render();
</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/experiment.yaml")
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    run_dir = resolve_path(REPO_ROOT, cfg["paths"]["outputs_dir"]) / args.run_id
    articles = read_jsonl(run_dir / "articles.jsonl")
    n = int(cfg["evaluation"]["human_review_sample_size"])
    seed = int(cfg["evaluation"]["human_review_seed"])
    rng = random.Random(seed)

    normal = [a for a in articles if a.get("status") == "success"]
    anomalies = [a for a in articles if a.get("status") != "success"]
    sample = []
    take = min(n, len(normal))
    if take:
        sample.extend(rng.sample(normal, take))
    if cfg["evaluation"].get("include_anomaly_extra"):
        # Add up to 50 anomalies (or all)
        extra = anomalies if len(anomalies) <= 50 else rng.sample(anomalies, 50)
        # Avoid duplicates
        seen = {a["article_id"] for a in sample}
        sample.extend([a for a in extra if a["article_id"] not in seen])

    csv_path = run_dir / "human_review.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "article_id",
                "title",
                "status",
                "fact_error",
                "added_fact",
                "omission",
                "language_quality",
                "rewrite_degree",
                "notes",
            ],
        )
        w.writeheader()
        for a in sample:
            w.writerow(
                {
                    "article_id": a.get("article_id"),
                    "title": a.get("title"),
                    "status": a.get("status"),
                    "fact_error": "",
                    "added_fact": "",
                    "omission": "",
                    "language_quality": "",
                    "rewrite_degree": "",
                    "notes": "",
                }
            )

    html_path = run_dir / "human_review.html"
    atomic_write_text(html_path, build_html(sample, args.run_id))
    print(f"wrote {csv_path} n={len(sample)}")
    print(f"wrote {html_path}")


if __name__ == "__main__":
    main()
