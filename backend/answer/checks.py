"""Section 6: warnings about an answer. Nothing is changed, only reported.

1. citations: every [n] must be a source that exists; a factual answer should cite something
2. numbers:   every number in the answer should appear in at least one source
"""
from __future__ import annotations

import re

CITATION = re.compile(r"\[(\d+)\]")
NUMBER = re.compile(r"(?<![\w\[.])\d+(?:[.,]\d+)?%?(?![\w\]])")
REFUSAL = re.compile(r"don't have (that|this) information|can only answer|couldn't find|not able to help", re.I)


def normalize_citations(text: str) -> str:
    """Some models write 【1】 or ［1］ or [1, 3]; turn them all into [1] / [1][3]."""
    text = re.sub(r"[【［]\s*([\d,\s]+?)\s*[】］]", r"[\1]", text)
    return re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]",
                  lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), text)


def _norm(n: str) -> str:
    n = n.rstrip("%").replace(",", "")
    return n.rstrip("0").rstrip(".") if "." in n else n


def check(answer: str, sources: list[dict]) -> list[str]:
    warnings = []
    valid = {s["id"] for s in sources}
    cited = {int(c) for c in CITATION.findall(answer)}
    bad = sorted(cited - valid)
    if bad:
        warnings.append(f"cites source(s) {bad} that don't exist (there are {len(valid)})")
    if not cited and not REFUSAL.search(answer):
        warnings.append("no citations in an answer that states facts")

    source_numbers = {_norm(n) for s in sources for n in NUMBER.findall(s["text"])}
    text_wo_citations = CITATION.sub("", answer)
    unsupported = sorted({n for n in NUMBER.findall(text_wo_citations)
                          if _norm(n) not in source_numbers and len(_norm(n)) > 1})
    if unsupported:
        warnings.append(f"numbers not found in any source: {', '.join(unsupported)}")
    return warnings
