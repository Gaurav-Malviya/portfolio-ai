"""Show what search() retrieves: which chunks, why, and what they say.

Run from backend/:
    python -m rag.show "Where did he study?"            # one question, top 5
    python -m rag.show "Where did he study?" --k 3      # top 3
    python -m rag.show "Where did he study?" --full     # whole chunk text, not just the start
    python -m rag.show --examples                       # a set of example questions
"""
import argparse
import textwrap

from rag.retrieve import search

EXAMPLES = [
    "Where did he study?",
    "Has he worked with Kafka?",
    "Which endpoint adds a perfume to the cart?",
    "What does sellerPerfumeStock do?",
    "Why did federated ResNet-18 fail on the Distal Tubule class?",
    "What database does the perfume microservice use?",
    "How is the TFClient fit function implemented?",
    "Give me a recipe for pasta.",              # off-topic: look at how low the scores are
]


def location(m: dict) -> str:
    """Where in the file the chunk is: pages for PDFs, cell + lines for notebooks, lines otherwise."""
    if m.get("page_start"):
        a, b = m["page_start"], m["page_end"]
        return f"page {a}" if a == b else f"pages {a}-{b}"
    if m.get("cell") is not None:
        return f"cell {m['cell']}, lines {m['start_line']}-{m['end_line']}"
    if m.get("end_line"):
        return f"lines {m['start_line']}-{m['end_line']}"
    return ""


def show(question: str, k: int, full: bool):
    print("=" * 100)
    print(f"Q: {question}")
    print("=" * 100)
    for i, h in enumerate(search(question, k=k), 1):
        m = h["meta"]
        print(f"\n#{i}  {m['project']} / {m['path']}  ({location(m)})")
        print(f"    reranker score {h['score']}   RRF {h.get('fusion_score', '-')}   "
              f"ranks in dense/BM25 lists: {h.get('ranks', '-')}")
        if m.get("section"):
            print(f"    section: {m['section']}")
        lines = h["text"].splitlines()
        body = lines if full else lines[:8]
        for line in body:
            print(textwrap.shorten(line, 110, placeholder=" …") if not full else line, sep="")
        if not full and len(lines) > 8:
            print(f"    … ({len(lines) - 8} more lines, use --full)")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", help="the question to search for")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--full", action="store_true", help="print whole chunks")
    ap.add_argument("--examples", action="store_true", help="run the example questions")
    args = ap.parse_args()
    if args.examples:
        for q in EXAMPLES:
            show(q, args.k, args.full)
    elif args.question:
        show(args.question, args.k, args.full)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()