
"""Section 5a: BM25 keyword search (scoring by the rank_bm25 library).

Dense search (embeddings) matches meaning; BM25 matches exact words. Your data is
full of exact terms that embeddings blur: build_timeseries, getPerfumeByGender,
EfficientNet-B7, 70.11, MySQL. BM25 finds those.

The index is built in memory from the chunks already stored in Chroma, so there is
nothing extra to save: ~300 chunks take a few milliseconds.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

STOPWORDS = set("""a an and are as at be by can did do does for from had has have he her his how i
in is it its of on or she that the their them they this to was were what when where which
who why will with you your about into over than then there these those""".split())

RAW_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[._\-][A-Za-z0-9]+)*")
CAMEL_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def _normalise(word: str) -> str:
    """Lowercase + crude plural removal, applied the same way to chunks and questions."""
    w = word.lower()
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Code-aware tokens.
    'getPerfumeByGender' -> getperfumebygender, get, perfume, gender
    'build_timeseries'   -> build_timeseries, build, timeseries
    'EfficientNet-B7'    -> efficientnet-b7, efficient, net, b7 ... '70.11%' -> 70.11
    """
    out = []
    for raw in RAW_TOKEN.findall(text):
        whole = _normalise(raw)
        if whole not in STOPWORDS:
            out.append(whole)
        pieces = re.split(r"[._\-]", raw)
        parts = [p for piece in pieces for p in CAMEL_PART.findall(piece)]
        if len(parts) > 1:                       # only split words that are compounds
            out += [_normalise(p) for p in parts if _normalise(p) not in STOPWORDS]
    return out


def matches(meta: dict, where: dict | None) -> bool:
    """The subset of Chroma's filter syntax we use: {"key": value}, {"key": {"$in": [...]}}, {"$and": [...]}."""
    if not where:
        return True
    if "$and" in where:
        return all(matches(meta, w) for w in where["$and"])
    for key, cond in where.items():
        if isinstance(cond, dict) and "$in" in cond:
            if meta.get(key) not in cond["$in"]:
                return False
        elif meta.get(key) != cond:
            return False
    return True


class KeywordIndex:
    """BM25 over every chunk in the Chroma collection, rebuilt when the collection changes."""

    def __init__(self):
        self._count = None

    def _load(self, col):
        data = col.get(include=["documents", "metadatas"])
        self.ids, self.docs, self.metas = data["ids"], data["documents"], data["metadatas"]
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs], k1=1.5, b=0.75)
        self._count = len(self.ids)

    def search(self, col, query: str, k: int = 20, where: dict | None = None) -> list[dict]:
        if self._count != col.count():            # first call, or ingest changed the index
            self._load(col)
        scored = [(s, i) for i, s in enumerate(self.bm25.get_scores(tokenize(query)))
                  if s > 0 and matches(self.metas[i], where)]
        scored.sort(reverse=True)
        return [{"id": self.ids[i], "text": self.docs[i], "meta": self.metas[i], "score": round(s, 3)}
                for s, i in scored[:k]]
