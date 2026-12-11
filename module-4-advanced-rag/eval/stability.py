"""Run-to-run fluctuation of the LLM re-ranker: repeats the top_k=4 evaluation WITHOUT the LLM cache.

The baseline is deterministic (same embeddings -> same neighbours), the re-ranker is not: the LLM may
grade a borderline document 1 in one run and 2 in another. This script measures how big that noise is,
so the gain over the baseline can be compared with it.

Usage: python -m eval.stability --runs 2
"""
import argparse
import json
from statistics import mean, pstdev

from src.retrieval import LLMRerank

from .metrics import score_question, unique_sources
from .run_eval import RESULTS_DIR, load_testset

TOP_K = 4


def one_run(questions):
    strategy = LLMRerank(use_cache=False)
    ins, oos = [], []
    for q in questions:
        sc = score_question(q["gold"], unique_sources(strategy(q["question"], top_k=TOP_K)), q["ok"])
        (ins if q["gold"] else oos).append(sc)
    return {"precision": mean(s["precision"] for s in ins), "recall": mean(s["recall"] for s in ins),
            "complete": mean(s["complete"] for s in ins), "rejected": mean(s["rejected"] for s in oos)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=2)
    args = p.parse_args()
    questions = load_testset()

    # run 0 = the cached main evaluation run
    main_rows = json.loads((RESULTS_DIR / "llm_rerank.json").read_text(encoding="utf-8"))["runs"][str(TOP_K)]["rows"]
    runs = [{
        "precision": mean(r["scores"]["precision"] for r in main_rows if r["gold"]),
        "recall": mean(r["scores"]["recall"] for r in main_rows if r["gold"]),
        "complete": mean(r["scores"]["complete"] for r in main_rows if r["gold"]),
        "rejected": mean(r["scores"]["rejected"] for r in main_rows if not r["gold"]),
    }]
    for i in range(args.runs):
        print(f"fresh run {i + 1}/{args.runs} …")
        runs.append(one_run(questions))

    keys = ["precision", "recall", "complete", "rejected"]
    lines = [f"### Run-to-run fluctuation of `llm_rerank` (top_k={TOP_K}, {len(runs)} independent runs)", "",
             "| run | Context Precision | Context Recall | Complete context | OOS rejection |", "|---|---|---|---|---|"]
    for i, r in enumerate(runs):
        lines.append(f"| {i + 1} | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |")
    lines.append("| **mean ± sd** | " + " | ".join(
        f"**{mean(r[k] for r in runs):.3f} ± {pstdev([r[k] for r in runs]):.3f}**" for k in keys) + " |")
    md = "\n".join(lines) + "\n"
    (RESULTS_DIR / "stability.md").write_text(md, encoding="utf-8")
    (RESULTS_DIR / "stability.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
