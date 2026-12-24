"""Section 6: one function from question to cited answer.

    question (+ history)
      -> follow-up? rewrite into a standalone search query      (followup.py)
      -> search()                                               (rag/retrieve.py)
      -> no chunks? -> fixed reply, NO LLM call
      -> sources: expand, merge, budget, number                 (context.py)
      -> LLM with rules + sources + recent history              (prompts.py, llm.py)
      -> warnings: bad citations, unsupported numbers           (checks.py)
"""
from __future__ import annotations

import time

from answer.checks import check, normalize_citations
from answer.context import build_sources, format_sources, tokens
from answer.followup import standalone
from answer.llm import LLMUnavailable, chat
from answer.prompts import NO_SOURCES_ANSWER, owner, system_prompt, user_message
from config import HISTORY_TURNS, LLM_MODELS, MAX_ANSWER_TOKENS
from rag.retrieve import search


def answer(question: str, history: list[dict] | None = None, expand: bool | None = None) -> dict:
    """history: earlier turns as [{"role": "user"|"assistant", "content": "..."}], oldest first."""
    t0 = time.perf_counter()
    history = (history or [])[-2 * HISTORY_TURNS:]
    query, rewritten = standalone(question, history)
    hits = search(query)
    result = {"question": question, "search_query": query, "rewritten": rewritten,
              "chunks": len(hits), "sources": [], "warnings": [], "model": None, "tokens": 0}

    first = owner().get("name", "the owner").split()[0]
    if not hits:                                           # off-topic: nothing relevant was found
        result["answer"] = NO_SOURCES_ANSWER.format(first=first)
        result["seconds"] = round(time.perf_counter() - t0, 2)
        return result

    sources = build_sources(hits) if expand is None else build_sources(hits, expand=expand)
    messages = [{"role": "system", "content": system_prompt()}, *history,
                {"role": "user", "content": user_message(question, format_sources(sources))}]
    try:
        reply = chat(messages, LLM_MODELS, max_tokens=MAX_ANSWER_TOKENS)
        text = normalize_citations(reply["text"])
        result.update(answer=text, model=reply["model"], tokens=reply["tokens"])
        result["warnings"] = check(text, sources)
    except LLMUnavailable as e:
        result["answer"] = (f"The assistant is busy right now. The most relevant part of {first}'s "
                            f"work is {sources[0]['path']} ({sources[0]['location']}).")
        result["warnings"] = [f"all models failed: {e}"]

    result["sources"] = [{"id": s["id"], "project": s["project_name"], "file": s["path"],
                          "location": s["location"], "expanded": s["expanded"]} for s in sources]
    result["context_tokens"] = sum(tokens(s["text"]) for s in sources)
    result["seconds"] = round(time.perf_counter() - t0, 2)
    return result
