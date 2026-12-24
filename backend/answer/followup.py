"""Section 6: follow-up questions without an agent (approach C).

"And how did ResNet do?" is useless as a search query on its own. If a question LOOKS
like a follow-up, a small model rewrites it into a standalone question first; otherwise
it is searched as it is (no extra call). If the rewrite fails, the previous question is
simply prepended (approach A).
"""
from __future__ import annotations

import re

from answer.llm import LLMUnavailable, chat
from answer.prompts import REWRITE_PROMPT, owner
from config import REWRITE_MODEL

# "he/his" is not a signal: on this site "he" is always the owner, even in a first question.
REFERS_BACK = re.compile(
    r"^(and|also|so|then|what about|how about|why|why not|more|tell me more|explain)\b"
    r"|\b(it|its|that|this|those|these|they|them|their|the same|there|above|former|latter|"
    r"previous|first one|second one|the other)\b", re.I)


def looks_like_followup(question: str, history: list[dict]) -> bool:
    if not history:
        return False
    return len(question.split()) <= 3 or bool(REFERS_BACK.search(question))


def standalone(question: str, history: list[dict]) -> tuple[str, bool]:
    """Return (search query, whether it was rewritten)."""
    if not looks_like_followup(question, history):
        return question, False
    convo = "\n".join(f"{'Visitor' if t['role'] == 'user' else 'Assistant'}: {t['content'][:400]}"
                      for t in history[-4:])
    messages = [{"role": "system", "content": REWRITE_PROMPT.format(name=owner().get("name", "the owner"))},
                {"role": "user", "content": f"{convo}\nVisitor: {question}"}]
    try:
        rewritten = chat(messages, [REWRITE_MODEL], max_tokens=300, temperature=0)["text"]   # gpt-oss: reasoning counts too
        rewritten = rewritten.strip().strip('"').splitlines()[0] if rewritten.strip() else ""
        if 3 <= len(rewritten.split()) <= 40:
            return rewritten, True
    except (LLMUnavailable, Exception):
        pass
    previous = next((t["content"] for t in reversed(history) if t["role"] == "user"), "")
    return f"{previous} {question}".strip(), True
