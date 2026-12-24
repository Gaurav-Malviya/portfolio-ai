"""Check ANSWERS, not just retrieval: required facts, citations, unsupported numbers.

Run from backend/:
    python -m answer.eval.evaluate_answers              # one run (~19 Groq requests)
    python -m answer.eval.evaluate_answers --compare    # without vs with context expansion (~38)
"""
import argparse
import re
from pathlib import Path

import yaml

from answer.checks import REFUSAL
from answer.pipeline import answer

CASES = yaml.safe_load((Path(__file__).parent / "answer_questions.yaml").read_text())
DECLINE = re.compile(r"can only|only answer|only discuss|not able to|can't help|cannot help|"
                     r"outside|don't have that information|decline", re.I)


def grade(case: dict, r: dict) -> tuple[bool, str]:
    text = r["answer"].lower()
    if case.get("refuse"):
        ok = r["model"] is None or bool(DECLINE.search(text) or REFUSAL.search(text))
        return ok, "declined" if ok else "answered an off-topic question"
    missing = [f for f in case.get("must", []) if f.lower() not in text]
    any_ok = not case.get("any") or any(f.lower() in text for f in case["any"])
    if missing:
        return False, f"missing {missing}"
    if not any_ok:
        return False, f"none of {case['any']}"
    return True, "facts found"


def run(expand: bool | None, show: bool) -> dict:
    stats = {"pass": 0, "n": 0, "cite_warn": 0, "num_warn": 0, "tokens": 0, "ctx": 0, "secs": 0.0, "llm": 0}
    for case in CASES:
        history = []
        if case.get("after"):                      # a follow-up: ask the earlier question first
            first = answer(case["after"], expand=expand)
            history = [{"role": "user", "content": case["after"]},
                       {"role": "assistant", "content": first["answer"]}]
        r = answer(case["q"], history, expand=expand)
        ok, why = grade(case, r)
        stats["n"] += 1
        stats["pass"] += ok
        stats["cite_warn"] += any("cite" in w or "citation" in w for w in r["warnings"])
        stats["num_warn"] += any("numbers" in w for w in r["warnings"])
        stats["tokens"] += r["tokens"]
        stats["ctx"] += r.get("context_tokens", 0)
        stats["secs"] += r["seconds"]
        stats["llm"] += r["model"] is not None
        if show:
            print(f"{'✅' if ok else '❌'} {case['q'][:58]:<58} {why}")
            for w in r["warnings"]:
                print(f"      ⚠️  {w}")
            if not ok:
                print(f"      answer: {r['answer'][:220]}")
    return stats


def summary(name: str, s: dict):
    calls = max(s["llm"], 1)
    print(f"\n{name}: facts {s['pass']}/{s['n']}   citation warnings {s['cite_warn']}   "
          f"number warnings {s['num_warn']}   ~{s['tokens'] // calls} tokens/answer   "
          f"~{s['ctx'] // calls} context tokens   {s['secs'] / s['n']:.1f}s/question   "
          f"LLM calls {s['llm']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true", help="without vs with context expansion")
    args = ap.parse_args()
    if not args.compare:
        summary("answers", run(None, show=True))
        return
    off = run(False, show=False)
    on = run(True, show=False)
    summary("expansion off", off)
    summary("expansion on ", on)


if __name__ == "__main__":
    main()
