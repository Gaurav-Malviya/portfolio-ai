"""Measure retrieval quality on eval_questions.yaml.

Run from backend/:
    python -m rag.eval.evaluate          # top 5, one row per question
    python -m rag.eval.evaluate --k 3
    python -m rag.eval.evaluate --scores # reranker score distributions -> MIN_SCORE, SCORE_MARGIN

hit@k : share of questions with a correct chunk in the top k
MRR   : mean of 1/rank of the first correct chunk (1.0 = always first)
"""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import yaml

import rag.retrieve as retrieve
from rag.retrieve import search

CASES = yaml.safe_load((Path(__file__).parent / "eval_questions.yaml").read_text())


def is_correct(hit: dict, case: dict) -> bool:
    m = hit["meta"]
    return (m["path"] in case["expect"]
            and case.get("section", "") in m.get("section", "")
            and case.get("project", m["project"]) == m["project"])


def run(k: int, show: bool) -> dict:
    per_cat = defaultdict(lambda: {"n": 0, "hits": 0, "rr": 0.0})
    off_scores, times, n_chunks = [], [], []
    for case in CASES:
        t = time.perf_counter()
        results = search(case["q"], k=k)
        times.append(time.perf_counter() - t)
        n_chunks.append(len(results))
        if case["cat"] == "offtopic":
            off_scores.append(results[0]["score"] if results else 0.0)
            if show:
                print(f"   · top score {off_scores[-1]:<8} {case['q'][:58]}")
            continue
        rank = next((i for i, h in enumerate(results, 1) if is_correct(h, case)), None)
        c = per_cat[case["cat"]]
        c["n"] += 1
        c["hits"] += rank is not None
        c["rr"] += 1 / rank if rank else 0
        if show:
            top = results[0]["meta"]["path"] if results else "-"
            print(f"{'✅' if rank else '❌'} rank={rank or '-':<2} [{case['cat']:<6}] {case['q'][:52]:<52}  top: {top[-38:]}")
    total = {"n": sum(c["n"] for c in per_cat.values()),
             "hits": sum(c["hits"] for c in per_cat.values()),
             "rr": sum(c["rr"] for c in per_cat.values())}
    return {"cats": dict(per_cat), "total": total, "off": off_scores, "chunks": n_chunks,
            "ms": 1000 * sum(times[1:]) / max(len(times) - 1, 1)}   # first query loads models


def summary(r: dict, k: int):
    t = r["total"]
    print(f"\nhybrid: hit@{k} = {t['hits']}/{t['n']} = {t['hits'] / t['n']:.0%}   "
          f"MRR = {t['rr'] / t['n']:.2f}   ~{r['ms']:.0f} ms/query")
    for cat, c in r["cats"].items():
        print(f"   {cat:<7} hit@{k} {c['hits']:>2}/{c['n']:<2}  MRR {c['rr'] / c['n']:.2f}")
    blocked = sum(1 for s in r["off"] if s == 0.0)
    print(f"   chunks per question: {sum(r['chunks']) / len(r['chunks']):.1f} (of {k})   "
          f"off-topic questions with no chunks: {blocked}/{len(r['off'])}")


def pct(values: list[float], q: float) -> float:
    v = sorted(values)
    return v[min(int(q * len(v)), len(v) - 1)] if v else float("nan")


def score_report(k: int):
    """Reranker scores of correct chunks, wrong chunks and off-topic questions, with the filter OFF.
    MIN_SCORE should sit above the off-topic scores and below the correct ones.
    SCORE_MARGIN must be larger than the gap between the best chunk and the correct one."""
    retrieve.MIN_SCORE = retrieve.SCORE_MARGIN = None          # measure without the filter
    correct, wrong, off, gaps, missed = [], [], [], [], []
    for case in CASES:
        results = search(case["q"], k=k)
        if not results:
            continue
        if case["cat"] == "offtopic":
            off.append(results[0]["score"])
            continue
        hit = next((h for h in results if is_correct(h, case)), None)
        if hit is None:
            missed.append(case["q"])
        else:
            correct.append(hit["score"])
            gaps.append(results[0]["score"] - hit["score"])
        wrong += [h["score"] for h in results if not is_correct(h, case)]

    def line(name, vals):
        print(f"  {name:<26} n={len(vals):<3} min {min(vals):8.3f}   median {pct(vals, .5):8.3f}   max {max(vals):8.3f}")

    print(f"\nReranker scores (top {k}, filter off):")
    line("correct chunk", correct)
    line("wrong chunks", wrong)
    line("off-topic: best chunk", off)
    line("gap best -> correct", gaps)
    if missed:
        print(f"  ({len(missed)} questions had no correct chunk in the top {k}: not counted above)")

    lo_correct, hi_off = min(correct), max(off)
    if lo_correct > hi_off:
        print(f"\n  ✅ clean split: every correct chunk scores above every off-topic question")
        print(f"  suggested MIN_SCORE    = {(lo_correct + hi_off) / 2:.3f}   (midway between {hi_off:.3f} and {lo_correct:.3f})")
    else:
        print(f"\n  ⚠️  overlap: some correct chunks ({lo_correct:.3f}) score below an off-topic question ({hi_off:.3f})")
        print(f"  suggested MIN_SCORE    = {lo_correct - 0.01:.3f}   (never drops a correct chunk; "
              f"{sum(s >= lo_correct for s in off)}/{len(off)} off-topic questions still get through)")
    print(f"  suggested SCORE_MARGIN = {max(gaps) * 1.1 + 1e-3:.3f}   (largest gap {max(gaps):.3f}, plus 10%)")
    print("\n  Put them in .env, then re-run without --scores: hit@k must not drop.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--scores", action="store_true", help="score distributions for calibrating the filter")
    args = ap.parse_args()
    if args.scores:
        score_report(args.k)
    else:
        summary(run(args.k, show=True), args.k)


if __name__ == "__main__":
    main()