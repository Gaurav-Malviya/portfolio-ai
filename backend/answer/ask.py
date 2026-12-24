"""Section 6: ask questions from the terminal.

Run from backend/:
    python -m answer.ask "What did he work on at Infosys?"     # one question
    python -m answer.ask                                        # chat: follow-ups keep context
    python -m answer.ask --no-expand "..."                      # without context expansion
    python -m answer.ask --show-sources "..."                   # also print what the LLM was given
"""
import argparse

from answer.context import build_sources, format_sources
from answer.pipeline import answer
from rag.retrieve import search


def show(r: dict, show_sources: bool):
    if r["rewritten"]:
        print(f"(searched as: {r['search_query']})")
    print(f"\n{r['answer']}\n")
    for s in r["sources"]:
        print(f"  [{s['id']}] {s['project']} · {s['file']} · {s['location']}{'  (expanded)' if s['expanded'] else ''}")
    for w in r["warnings"]:
        print(f"  ⚠️  {w}")
    print(f"  — {r['model'] or 'no LLM call'} · {r['tokens']} tokens · "
          f"{r.get('context_tokens', 0)} context tokens · {r['chunks']} chunks · {r['seconds']}s")
    if show_sources and r["chunks"]:
        print("\n----- sources given to the LLM -----\n" + format_sources(build_sources(search(r["search_query"]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--no-expand", action="store_true")
    ap.add_argument("--show-sources", action="store_true")
    args = ap.parse_args()
    expand = False if args.no_expand else None

    if args.question:
        show(answer(args.question, expand=expand), args.show_sources)
        return
    history: list[dict] = []
    print("Ask about the portfolio (empty line to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        r = answer(q, history, expand=expand)
        show(r, args.show_sources)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r["answer"]}]


if __name__ == "__main__":
    main()
