# Interpreting results

## What automatic metrics mean

| Metric | Meaning | Non-meaning |
|---|---|---|
| Chunk/Article success rate | Pipeline + parse success | Semantic fidelity |
| Empty / truncation / repetition rates | Generation failure modes | Paraphrase quality |
| Length ratio | Rough coverage vs source length | Completeness of facts |
| Char edit distance / n-gram overlap | Surface divergence | “Better rewrite” |
| Number retention | Digit token overlap | Correct facts/units |

Always pair metrics with `human_review.html` labels: fact errors, added facts, omissions, language quality, rewrite degree.

## Throughput & full-corpus estimates

`evaluate_results.py --gpu-hours` records measured GPU hours. Full-Wikipedia extrapolation scales by character mass and is **indicative only** until scaling tests confirm linearity.
