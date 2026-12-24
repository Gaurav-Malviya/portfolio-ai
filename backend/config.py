"""All settings in one place. Other files do: from config import X"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# --- Paths ---
DATA_DIR = ROOT / "data"
CV_DIR = DATA_DIR / "cv"
PROJECTS_DIR = DATA_DIR / "projects"
PROJECTS_FILE = ROOT / "projects.yaml"
CHROMA_DIR = DATA_DIR / "chroma"

# --- LLM ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
# Tried in order: each Groq model has its own free daily limit, so when one is used up
# (HTTP 429) the next one answers. "fake" = offline stand-in for tests.
LLM_MODELS = [m.strip() for m in os.getenv(
    "LLM_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b"   # Groq shut down the Llama 3.x models (Aug 2026)
).split(",") if m.strip()]

# --- Embeddings + vector store (Section 3) ---
EMBED_MODEL = os.getenv("EMBED_MODEL", "ibm-granite/granite-embedding-small-english-r2")
EMBED_MAX_TOKENS = int(os.getenv("EMBED_MAX_TOKENS", "1024"))   # longest chunk is ~900 tokens
COLLECTION = os.getenv("COLLECTION", "portfolio")

# --- Reranking + duplicates (Section 5b) ---
# Cross-encoder that re-scores the hybrid candidates. Empty = no reranking (for comparison).
RERANK_MODEL = os.getenv("RERANK_MODEL", "ibm-granite/granite-embedding-reranker-english-r2")
RERANK_MAX_TOKENS = int(os.getenv("RERANK_MAX_TOKENS", "1024"))   # question + chunk together
# Two chunks from the same file with this much word overlap count as copies. 0 = keep all.
DEDUP_THRESHOLD = float(os.getenv("DEDUP_THRESHOLD", "0.8"))

# --- Score filter (Section 5c) ---
# Applied to reranker scores. Empty = off. Set both from: python -m rag.eval.evaluate --scores
def _opt_float(name):
    value = os.getenv(name, "").strip()
    return float(value) if value else None

MIN_SCORE = _opt_float("MIN_SCORE")        # absolute: below this a chunk is not relevant at all
SCORE_MARGIN = _opt_float("SCORE_MARGIN")  # relative: drop chunks this far below the best one
MIN_CHUNKS = int(os.getenv("MIN_CHUNKS", "3"))  # the margin never cuts below this many chunks

# --- Answering (Section 6) ---
REWRITE_MODEL = os.getenv("REWRITE_MODEL", "openai/gpt-oss-20b")   # small model for follow-ups
MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", "600"))
CONTEXT_TOKEN_BUDGET = int(os.getenv("CONTEXT_TOKEN_BUDGET", "2500"))  # sources sent to the LLM
EXPAND_CONTEXT = os.getenv("EXPAND_CONTEXT", "1") == "1"              # add the rest of split chunks
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "3"))                   # earlier exchanges kept

# --- Agent (Section 7) ---
AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "5"))           # LLM calls per question, at most
AGENT_TOOL_BUDGET = int(os.getenv("AGENT_TOOL_BUDGET", "1500"))    # tokens of sources per tool result
