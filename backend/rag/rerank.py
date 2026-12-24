"""Section 5b: re-score candidates with a cross-encoder.

The embedding model (a bi-encoder) turns the question and each chunk into vectors
SEPARATELY, then compares them. Fast, but the two texts never "see" each other.
A cross-encoder reads question + chunk TOGETHER and outputs one relevance score:
much more accurate, but too slow to run on every chunk. So: hybrid search picks
~20 candidates cheaply, the cross-encoder re-orders just those.
"""
from __future__ import annotations

from functools import lru_cache

from config import RERANK_MAX_TOKENS, RERANK_MODEL
from rag.bm25 import tokenize


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_TOKENS)


def _fake_scores(query: str, texts: list[str]) -> list[float]:
    """Test-only stand-in (RERANK_MODEL=fake): share of question words found in the chunk."""
    q = set(tokenize(query))
    return [len(q & set(tokenize(t))) / max(len(q), 1) for t in texts]


def rerank(query: str, hits: list[dict]) -> list[dict]:
    """Return the same hits, re-ordered best first, each with a 'score' from the reranker."""
    if not hits or not RERANK_MODEL:
        return hits
    texts = [h["text"] for h in hits]
    if RERANK_MODEL == "fake":
        scores = _fake_scores(query, texts)
    else:
        scores = get_reranker().predict([(query, t) for t in texts], batch_size=8,
                                        show_progress_bar=False)
    for h, s in zip(hits, scores):
        h["fusion_score"] = h["score"]          # keep the RRF score for debugging
        h["score"] = round(float(s), 4)
    return sorted(hits, key=lambda h: h["score"], reverse=True)