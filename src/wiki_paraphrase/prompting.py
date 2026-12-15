from __future__ import annotations

import hashlib
import re
from pathlib import Path

# Escape rare collisions with prompt delimiters in a reversible way.
ESCAPE_MAP = {
    "[原文]": "【原文｜ESC】",
    "[转述]": "【转述｜ESC】",
    "[END_REWRITE]": "【END_REWRITE｜ESC】",
}
UNESCAPE_MAP = {v: k for k, v in ESCAPE_MAP.items()}


def load_prompt_template(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if "{{source_text}}" not in text:
        raise ValueError(f"Prompt template missing {{{{source_text}}}}: {path}")
    return text


def prompt_hash(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def escape_source_text(text: str) -> str:
    out = text
    for src, dst in ESCAPE_MAP.items():
        out = out.replace(src, dst)
    return out


def unescape_output_text(text: str) -> str:
    out = text
    for src, dst in UNESCAPE_MAP.items():
        out = out.replace(src, dst)
    return out


def build_completion_prompt(template: str, source_text: str) -> str:
    """Few-shot plain-text completion prompt for Base models (no chat template)."""
    escaped = escape_source_text(source_text)
    return template.replace("{{source_text}}", escaped)


def extract_rewrite(raw_output: str, end_marker: str = "[END_REWRITE]") -> tuple[str | None, list[str]]:
    """Parse model continuation; return (rewritten_text, validation_flags)."""
    flags: list[str] = []
    if raw_output is None:
        return None, ["empty_output"]
    text = raw_output.strip()
    if not text:
        return None, ["empty_output"]

    # Cut at end marker if present.
    if end_marker in text:
        text = text.split(end_marker, 1)[0].strip()
        flags.append("end_marker_found")
    else:
        flags.append("missing_end_marker")

    # Stop if model started a new [原文] block.
    if "[原文]" in text:
        text = text.split("[原文]", 1)[0].strip()
        flags.append("cut_at_next_source")

    text = unescape_output_text(text).strip()
    if not text:
        return None, flags + ["empty_after_parse"]
    if re.search(r"(思考过程|任务说明|作为AI|我不能)", text):
        flags.append("possible_meta_leak")
    return text, flags
