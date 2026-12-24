"""Section 6: talk to Groq (an OpenAI-compatible API), falling back between models.

Each Groq model has its own free daily limit, so when one answers 429 (rate limited)
the next model in LLM_MODELS is tried. LLM_MODELS=fake gives an offline stand-in.
"""
from __future__ import annotations

import re
from functools import lru_cache

from config import GROQ_API_KEY, LLM_BASE_URL

RETRY_NEXT = {404, 408, 429, 498, 500, 502, 503, 504}   # model gone, timeout, rate limit, server error


class LLMUnavailable(Exception):
    """Every model failed: the caller shows a fallback answer instead."""


def describe(model: str, e) -> str:
    """'model: HTTP 429 (Groq's own reason)', so a failure says which limit or problem it was."""
    msg = ""
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        msg = (body.get("error") or body).get("message", "") if isinstance(body.get("error", body), dict) else ""
    msg = msg or str(e)
    msg = re.sub(r"\s+", " ", re.sub(r"Please try again.*|Need more tokens.*|Visit https?://\S+", "", msg)).strip()
    limit = re.search(r"\bon ((tokens|requests) per .*)", msg)
    if limit:
        msg = limit.group(1)                              # keep "tokens per minute (TPM): Limit ..."
    return f"{model}: HTTP {e.status_code}" + (f" ({msg[:140]})" if msg else "")


@lru_cache(maxsize=1)
def client():
    from openai import OpenAI
    return OpenAI(api_key=GROQ_API_KEY or "missing-key", base_url=LLM_BASE_URL,
                  max_retries=0, timeout=40)


def _fake_reply(messages: list[dict]) -> str:
    """Offline stand-in: quotes the first sentence of source 1 and cites it."""
    user = messages[-1]["content"]
    if "<source" not in user:                                  # a rewrite request
        return user.splitlines()[-1].removeprefix("Visitor: ").strip()
    body = user.split(">", 1)[1] if "<source" in user else user
    body = re.sub(r"<[^>]+>|^#.*$|^\[.*\].*$", "", body, flags=re.M)
    first = next((s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", body) if len(s.strip()) > 30), "")
    return f"According to the sources, {first[:200]} [1]"


def chat(messages: list[dict], models: list[str], max_tokens: int = 600,
         temperature: float = 0.2) -> dict:
    """Return {"text", "model", "tokens"} from the first model that answers."""
    from openai import APIConnectionError, APIStatusError

    errors = []
    for model in models:
        if model == "fake":
            text = _fake_reply(messages)
            return {"text": text, "model": "fake", "tokens": sum(len(m["content"]) for m in messages) // 4}
        kwargs = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature)
        if model.startswith("openai/gpt-oss"):
            kwargs["extra_body"] = {"reasoning_effort": "low"}   # less hidden reasoning = fewer tokens
        try:
            r = client().chat.completions.create(**kwargs)
            usage = getattr(r, "usage", None)
            return {"text": (r.choices[0].message.content or "").strip(), "model": model,
                    "tokens": getattr(usage, "total_tokens", 0) or 0}
        except APIStatusError as e:
            if e.status_code in RETRY_NEXT:
                errors.append(describe(model, e))
                continue
            raise                                              # 400/401: our bug or a bad key, show it
        except APIConnectionError as e:
            errors.append(f"{model}: {type(e).__name__}")
            continue
    raise LLMUnavailable("; ".join(errors) or "no models configured")
