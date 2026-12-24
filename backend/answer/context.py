"""Section 6: turn retrieved chunks into numbered sources for the LLM.

    hits from search()  ->  expand split chunks  ->  merge adjacent pieces  ->  fit the budget
                        ->  <source id="1" file="..." location="...">...</source>

Expansion is DYNAMIC: a chunk only gets neighbours when the metadata shows it is a
fragment of something bigger:
  - code / notebook: overlapping windows of one long function or cell
  - PDF / README:    other chunks of the same section
CV, overview and profile chunks are complete on their own and are never expanded.
"""
from __future__ import annotations

import re

from config import CONTEXT_TOKEN_BUDGET, EXPAND_CONTEXT
from rag import store

MAX_SIBLINGS = 3                         # extra chunks per PDF section, nearest first
RANGE = re.compile(r"\((?:lines \d+-\d+|pages? [\d-]+)\)")
HEADER_LINE = re.compile(r"^(<.*>|# File: .*|\[.*\](?: \(pages? [\d-]+\))?|\(pages? [\d-]+\))$")


def tokens(text: str) -> int:
    """Rough token count: ~4 characters per token for English and code."""
    return len(text) // 4 + 1


# ------------------------------------------------------------------ expansion
def _file_chunks(m: dict, cache: dict) -> list[dict]:
    """All chunks of one file, in line order (fetched once per answer)."""
    key = (m["project"], m["path"])
    if key not in cache:
        data = store.collection().get(where={"$and": [{"project": m["project"]}, {"path": m["path"]}]},
                                      include=["documents", "metadatas"])
        items = [{"id": i, "text": t, "meta": mm} for i, t, mm in
                 zip(data["ids"], data["documents"], data["metadatas"])]
        cache[key] = sorted(items, key=lambda c: c["meta"].get("start_line", 0))
    return cache[key]


def neighbours(hit: dict, cache: dict) -> list[dict]:
    """The other pieces of whatever this chunk was cut out of, nearest first."""
    m = hit["meta"]
    if m.get("doc_type") in {"cv", "overview"} or m.get("path", "").startswith("_"):
        return []
    others = [c for c in _file_chunks(m, cache) if c["id"] != hit["id"]]
    start, end = m.get("start_line", 0), m.get("end_line", 0)

    if m.get("source") == "code":
        # overlapping windows = one long unit was split (packs of small units only touch)
        same = [c for c in others if c["meta"].get("cell") == m.get("cell")]
        return [c for c in same
                if c["meta"].get("start_line", 0) <= end and c["meta"].get("end_line", 0) >= start]

    # prose (PDF, README, docs): the rest of the same section
    if not m.get("section"):
        return []
    same = [c for c in others if c["meta"].get("section") == m["section"]]
    same.sort(key=lambda c: abs(c["meta"].get("start_line", 0) - start))
    return same[:MAX_SIBLINGS]


# -------------------------------------------------------------------- merging
def split_header(text: str) -> tuple[list[str], list[str]]:
    """Separate the label / '# File:' / '[section]' header lines from the body."""
    lines = text.splitlines()
    i = 0
    while i < len(lines) and HEADER_LINE.match(lines[i].strip()):
        i += 1
    return lines[:i], lines[i:]


def _overlap(a: list[str], b: list[str]) -> int:
    """How many lines at the start of b repeat the end of a (overlapping code windows)."""
    for k in range(min(len(a), len(b)), 0, -1):
        if a[-k:] == b[:k]:
            return k
    return 0


def merge(pieces: list[dict]) -> list[dict]:
    """Join chunks of the same file whose line ranges touch or overlap into one source."""
    pieces = sorted(pieces, key=lambda p: (p["meta"]["project"], p["meta"]["path"],
                                           p["meta"].get("cell", -1), p["meta"].get("start_line", 0)))
    merged: list[dict] = []
    for p in pieces:
        m = p["meta"]
        last = merged[-1] if merged else None
        if (last and (last["project"], last["path"], last.get("cell")) == (m["project"], m["path"], m.get("cell"))
                and m.get("start_line", 0) <= last["end_line"] + 1):
            _, body = split_header(p["text"])
            body = body[_overlap(last["body"], body):]
            last["body"] += body
            last["end_line"] = max(last["end_line"], m.get("end_line", 0))
            last["page_end"] = max(last.get("page_end") or 0, m.get("page_end") or 0) or None
            last["rank"] = min(last["rank"], p["rank"])
            continue
        header, body = split_header(p["text"])
        merged.append({"project": m["project"], "project_name": m.get("project_name", m["project"]),
                       "path": m["path"], "cell": m.get("cell"), "rank": p["rank"],
                       "start_line": m.get("start_line", 0), "end_line": m.get("end_line", 0),
                       "page_start": m.get("page_start"), "page_end": m.get("page_end"),
                       "header": header, "body": body})
    return sorted(merged, key=lambda s: s["rank"])          # best source first = source [1]


def location(s: dict) -> str:
    if s.get("page_start"):
        a, b = s["page_start"], s.get("page_end") or s["page_start"]
        return f"page {a}" if a == b else f"pages {a}-{b}"
    if s.get("cell") is not None:
        return f"cell {s['cell']}, lines {s['start_line']}-{s['end_line']}"
    if s.get("end_line"):
        return f"lines {s['start_line']}-{s['end_line']}"
    return ""


# ---------------------------------------------------------------- the budget
def build_sources(hits: list[dict], budget: int = CONTEXT_TOKEN_BUDGET,
                  expand: bool = EXPAND_CONTEXT) -> list[dict]:
    """Retrieved chunks first (best first, as many as fit), then their neighbours in rank order."""
    chosen, used, seen = [], 0, set()

    def add(chunk: dict, rank: int) -> bool:
        nonlocal used
        if chunk["id"] in seen:
            return True
        cost = tokens(chunk["text"])
        if used + cost > budget and chosen:          # always keep at least the best chunk
            return False
        chosen.append({**chunk, "rank": rank})
        seen.add(chunk["id"])
        used += cost
        return True

    for rank, h in enumerate(hits):
        add(h, rank)
    if expand:
        cache: dict = {}
        for rank, h in enumerate(hits):
            if h["id"] not in seen:
                continue
            for n in neighbours(h, cache):
                if not add(n, rank):
                    break
    sources = merge(chosen)
    for i, s in enumerate(sources, 1):
        s["id"] = i
        s["location"] = location(s)
        span = (f"lines {s['start_line']}-{s['end_line']}" if not s.get("page_start")
                else s["location"])
        header = [RANGE.sub(f"({span})", h) for h in s["header"]]   # merged range, not the first piece's
        s["text"] = "\n".join(header + s["body"])
        s["expanded"] = sum(1 for c in chosen if c["rank"] == s["rank"]) > 1
    return sources


def format_sources(sources: list[dict]) -> str:
    blocks = []
    for s in sources:
        attrs = f'id="{s["id"]}" project="{s["project_name"]}" file="{s["path"]}"'
        if s["location"]:
            attrs += f' location="{s["location"]}"'
        blocks.append(f"<source {attrs}>\n{s['text']}\n</source>")
    return "\n\n".join(blocks)
