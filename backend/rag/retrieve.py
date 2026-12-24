"""Section 5: the one retrieval function the rest of the app calls.

    search(question) -> best chunks, best first

    1. dense (meaning) + BM25 (exact words)  -> top 20 each      (5a)
    2. merge with Reciprocal Rank Fusion     -> top 20            (5a)
    3. re-score with a cross-encoder         -> re-ordered        (5b)
    4. drop near-copies from the same file   -> top k             (5b)
    5. drop chunks with weak scores          -> 0..k chunks       (5c)
"""
from __future__ import annotations

from config import DEDUP_THRESHOLD, MIN_CHUNKS, MIN_SCORE, RERANK_MODEL, SCORE_MARGIN
from rag import store
from rag.bm25 import KeywordIndex, tokenize
from rag.rerank import rerank

RRF_K = 60          # standard constant: dampens the gap between rank 1 and rank 2
CANDIDATES = 20     # how many results each method contributes before merging

_keywords = KeywordIndex()


def rrf(result_lists: list[list[dict]], k: int) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (RRF_K + rank).
    Uses only rank positions, so it doesn't matter that cosine scores (0.7-0.9) and
    BM25 scores (0-30) are on completely different scales."""
    fused: dict[str, dict] = {}
    for results in result_lists:
        for rank, hit in enumerate(results, 1):
            entry = fused.setdefault(hit["id"], {**hit, "score": 0.0, "ranks": []})
            entry["score"] += 1 / (RRF_K + rank)
            entry["ranks"].append(rank)
    merged = sorted(fused.values(), key=lambda h: h["score"], reverse=True)
    for h in merged:
        h["score"] = round(h["score"], 4)
    return merged[:k]


def drop_near_copies(hits: list[dict], k: int) -> list[dict]:
    """Walk the hits best first; skip a hit that is mostly the same words as one already kept
    from the SAME file (e.g. the IID and non-IID copies of a notebook cell).
    Different files are never merged: CartCompKey and FavouriteCompKey look alike but differ."""
    if DEDUP_THRESHOLD <= 0:
        return hits[:k]
    kept: list[tuple[dict, set]] = []
    for h in hits:
        words = set(tokenize(h["text"]))
        same_file = [w for other, w in kept
                     if (other["meta"]["project"], other["meta"]["path"]) == (h["meta"]["project"], h["meta"]["path"])]
        if any(len(words & w) / max(len(words | w), 1) >= DEDUP_THRESHOLD for w in same_file):
            continue
        kept.append((h, words))
        if len(kept) == k:
            break
    return [h for h, _ in kept]


def filter_by_score(hits: list[dict]) -> list[dict]:
    """Keep chunks that are relevant at all (MIN_SCORE) and close to the best one (SCORE_MARGIN),
    but never fewer than MIN_CHUNKS relevant ones.
    An empty result means nothing relevant was found: the question is probably off-topic.
    Only meaningful for reranker scores, so it is skipped when reranking is off."""
    if not hits or not RERANK_MODEL:
        return hits
    relevant = [h for h in hits if MIN_SCORE is None or h["score"] >= MIN_SCORE]
    if not relevant or SCORE_MARGIN is None:
        return relevant
    # Broad or two-part questions spread their answer over several chunks, so the margin
    # only trims chunks beyond the best MIN_CHUNKS relevant ones.
    best = relevant[0]["score"]
    return relevant[:MIN_CHUNKS] + [h for h in relevant[MIN_CHUNKS:] if h["score"] >= best - SCORE_MARGIN]


def search(query: str, k: int = 5, where: dict | None = None) -> list[dict]:
    """Hybrid search, reranked, without near-copies or weak chunks."""
    col = store.collection()
    dense = store.search(query, k=CANDIDATES, where=where)
    keyword = _keywords.search(col, query, k=CANDIDATES, where=where)
    candidates = rrf([dense, keyword], CANDIDATES)
    return filter_by_score(drop_near_copies(rerank(query, candidates), k))
