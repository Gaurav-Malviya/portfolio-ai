"""Section 3: turn text into vectors (embeddings).

The same model must embed the documents (at indexing time) and the questions
(at search time), otherwise the vectors live in different "spaces" and
similarity scores mean nothing.
"""
from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache

from config import EMBED_MAX_TOKENS, EMBED_MODEL


@lru_cache(maxsize=1)
def get_model():
    """Load the model once per process (first call downloads it to ~/.cache/huggingface)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    model.max_seq_length = EMBED_MAX_TOKENS     # cap input length: speed vs. reading whole chunks
    return model


def _fake_embed(text: str, dim: int = 384) -> list[float]:
    """Test-only stand-in (EMBED_MODEL=fake): counts words into buckets. Not semantic."""
    v = [0.0] * dim
    for word in re.findall(r"\w+", text.lower()):
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def embed_documents(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    """Embed many texts. Vectors are normalised to length 1, so cosine = dot product."""
    if EMBED_MODEL == "fake":
        return [_fake_embed(t) for t in texts]
    vectors = get_model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 50)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    return embed_documents([text])[0]
