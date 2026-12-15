from __future__ import annotations

import re
from collections import Counter

DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?")
DATEISH_RE = re.compile(r"\d{4}年|\d{1,2}月|\d{1,2}日")
UNIT_RE = re.compile(r"(平方米|平方公里|千米|公里|米|厘米|千克|公斤|吨|万人|%|％)")


def char_ngrams(text: str, n: int = 3) -> Counter[str]:
    t = re.sub(r"\s+", "", text or "")
    if len(t) < n:
        return Counter([t] if t else [])
    return Counter(t[i : i + n] for i in range(len(t) - n + 1))


def ngram_overlap(a: str, b: str, n: int = 3) -> float:
    ca, cb = char_ngrams(a, n), char_ngrams(b, n)
    if not ca or not cb:
        return 0.0
    inter = sum((ca & cb).values())
    return inter / max(1, sum(ca.values()))


def levenshtein_ratio(a: str, b: str) -> float:
    """1 - normalized edit distance (0..1)."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    # Banded DP for long strings: sample heads/tails if huge.
    if len(a) > 4000 or len(b) > 4000:
        a, b = a[:2000] + a[-2000:], b[:2000] + b[-2000:]
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            ins, delete, sub = cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    dist = prev[-1]
    return 1.0 - dist / max(len(a), len(b))


def extract_numbers(text: str) -> list[str]:
    return DIGIT_RE.findall(text or "")


def number_retention(src: str, dst: str) -> dict[str, float | int]:
    s, d = Counter(extract_numbers(src)), Counter(extract_numbers(dst))
    if not s:
        return {"source_numbers": 0, "retained": 0, "retention_rate": 1.0}
    retained = sum((s & d).values())
    return {
        "source_numbers": int(sum(s.values())),
        "retained": int(retained),
        "retention_rate": retained / max(1, sum(s.values())),
    }


def repetition_rate(text: str, min_run: int = 20) -> float:
    """Fraction of characters in longest consecutive repeated character run / length."""
    if not text:
        return 0.0
    best = 1
    run = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            run += 1
            best = max(best, run)
        else:
            run = 1
    # Also detect repeated short phrases
    for size in (8, 12, 16):
        if len(text) < size * 3:
            continue
        for i in range(0, min(200, len(text) - size * 2)):
            phrase = text[i : i + size]
            if phrase * 3 in text:
                return 1.0
    return best / len(text) if best >= min_run else 0.0


def validate_generation(
    original: str,
    rewritten: str | None,
    *,
    finish_reason: str | None,
    flags: list[str],
) -> list[str]:
    out = list(flags)
    if rewritten is None:
        out.append("failed")
        return sorted(set(out))
    if finish_reason == "length":
        out.append("truncated")
    if not rewritten.strip():
        out.append("empty_output")
    rr = repetition_rate(rewritten)
    if rr >= 0.05:
        out.append("high_repetition")
    ratio = len(rewritten) / max(1, len(original))
    if ratio < 0.4:
        out.append("suspiciously_short")
    if ratio > 2.5:
        out.append("suspiciously_long")
    return sorted(set(out))
