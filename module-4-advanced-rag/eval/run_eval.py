"""Automated retrieval evaluation of the Steppe Guide RAG subsystem.

Runs every question of eval/testset.jsonl through a retrieval strategy under several operating
conditions (context size top_k; question language and type are recorded per question) and writes:
  * eval/results/<strategy>.json  - raw per-question results
  * eval/results/<strategy>.md    - summary tables (also printed)

Usage:
  python -m eval.run_eval --strategy baseline --top-k 2 4 6
  python -m eval.run_eval --compare baseline rewrite_hybrid    # relative gain with bootstrap CI
"""
import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path
from statistics import mean
from typing import Dict, List

from src.config import settings
from src.retrieval import STRATEGIES, make_strategy

from .metrics import aggregate, bootstrap_ci, paired_bootstrap_gain, score_question, unique_sources

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
TESTSET = EVAL_DIR / "testset.jsonl"

PRIMARY = "precision"
METRICS = ["precision", "recall", "complete", "hit", "mrr", "empty", "n_sources"]
LABELS = {
    "recall": "Context Recall",
    "complete": "Complete context",
    "hit": "Hit rate",
    "mrr": "MRR",
    "precision": "Source precision",
    "empty": "False 'no info'",
    "n_sources": "Avg sources in context",
    "rejected": "OOS rejection",
}


def load_testset() -> List[Dict]:
    return [json.loads(l) for l in TESTSET.read_text(encoding="utf-8").splitlines() if l.strip()]


def run(strategy_name: str, top_ks: List[int]) -> Dict:
    questions = load_testset()
    strategy = make_strategy(strategy_name)
    runs = OrderedDict()
    for k in top_ks:
        rows, started = [], time.time()
        for q in questions:
            t0 = time.time()
            hits = strategy(q["question"], top_k=k)
            sources = unique_sources(hits)
            rows.append({**q, "retrieved": sources, "scores": score_question(q["gold"], sources, q.get("ok", [])),
                         "latency_s": round(time.time() - t0, 3)})
        runs[str(k)] = {"rows": rows, "seconds": round(time.time() - started, 1)}
        print(f"[{strategy_name}] top_k={k}: {len(rows)} questions in {runs[str(k)]['seconds']}s")
    result = {
        "strategy": strategy_name,
        "description": STRATEGIES[strategy_name].__doc__.strip().splitlines()[0],
        "settings": {"embedding_model": settings.embedding_model, "chat_model": settings.chat_model,
                     "max_distance": settings.max_distance, "chunk_size": settings.chunk_size},
        "timestamp": time.strftime("%Y-%m-%d %H:%M"),
        "runs": runs,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{strategy_name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    md = summary_markdown(result)
    (RESULTS_DIR / f"{strategy_name}.md").write_text(md, encoding="utf-8")
    print(md)
    return result


def _in_scope(rows):
    return [r for r in rows if r["gold"]]


def summary_markdown(result: Dict) -> str:
    out = [f"### Strategy `{result['strategy']}` — {result['description']}",
           f"_Run {result['timestamp']}; embeddings `{result['settings']['embedding_model']}`, "
           f"max_distance={result['settings']['max_distance']}_", ""]

    # 1. Overall, per top_k
    out.append("| top_k | " + " | ".join(LABELS[m] for m in METRICS) + " | OOS rejection | 95% CI of Precision | avg latency, s |")
    out.append("|---" * (len(METRICS) + 4) + "|")
    for k, run_ in result["runs"].items():
        rows = run_["rows"]
        ins = _in_scope(rows)
        lo, hi = bootstrap_ci([r["scores"][PRIMARY] for r in ins])
        oos = [r for r in rows if not r["gold"]]
        out.append(f"| {k} | " + " | ".join(f"{aggregate(ins, m):.3f}" for m in METRICS)
                   + f" | {aggregate(oos, 'rejected'):.2f} | {lo:.3f}–{hi:.3f} | "
                   f"{mean(r['latency_s'] for r in rows):.2f} |")
    out.append("")

    # 2. Context Recall by condition (language x question type), per top_k
    groups = [("lang", "en"), ("lang", "ru"), ("lang", "kk"),
              ("type", "simple"), ("type", "paraphrase"), ("type", "multi")]
    out.append("Context Precision / Context Recall by condition (language, question type):")
    out.append("")
    out.append("| top_k | " + " | ".join(f"{f}={v}" for f, v in groups) + " |")
    out.append("|---" * (len(groups) + 1) + "|")
    for k, run_ in result["runs"].items():
        ins = _in_scope(run_["rows"])
        cells = []
        for f, v in groups:
            sub = [r for r in ins if r[f] == v]
            cells.append(f"{aggregate(sub, PRIMARY):.2f} / {aggregate(sub, 'recall'):.2f} (n={len(sub)})")
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def failures(strategy_name: str, k: str = "4") -> None:
    data = json.loads((RESULTS_DIR / f"{strategy_name}.json").read_text(encoding="utf-8"))
    for r in data["runs"][k]["rows"]:
        s = r["scores"]
        if (r["gold"] and s["recall"] < 1) or (not r["gold"] and not s["rejected"]):
            missing = [g for g in r["gold"] if g not in r["retrieved"]]
            print(f"{r['id']:7} {r['question'][:60]:60} missing={missing} got={r['retrieved']}")


def compare(base_name: str, new_name: str) -> str:
    base = json.loads((RESULTS_DIR / f"{base_name}.json").read_text(encoding="utf-8"))
    new = json.loads((RESULTS_DIR / f"{new_name}.json").read_text(encoding="utf-8"))
    out = [f"### `{new_name}` vs `{base_name}`", "",
           "| top_k | metric | baseline | new | relative gain | 95% CI of gain (paired bootstrap) |",
           "|---|---|---|---|---|---|"]
    for k in base["runs"]:
        if k not in new["runs"]:
            continue
        b_rows, n_rows = _in_scope(base["runs"][k]["rows"]), _in_scope(new["runs"][k]["rows"])
        b_oos = [r for r in base["runs"][k]["rows"] if not r["gold"]]
        n_oos = [r for r in new["runs"][k]["rows"] if not r["gold"]]
        for m, b_set, n_set in (("precision", b_rows, n_rows), ("rejected", b_oos, n_oos),
                                ("recall", b_rows, n_rows), ("complete", b_rows, n_rows)):
            b = [r["scores"][m] for r in b_set]
            n = [r["scores"][m] for r in n_set]
            lo, hi = paired_bootstrap_gain(b, n)
            gain = mean(n) / mean(b) - 1 if mean(b) else float("nan")
            out.append(f"| {k} | {LABELS[m]} | {mean(b):.3f} | {mean(n):.3f} | {gain:+.1%} | {lo:+.1%} … {hi:+.1%} |")
    md = "\n".join(out) + "\n"
    (RESULTS_DIR / f"compare_{base_name}__{new_name}.md").write_text(md, encoding="utf-8")
    print(md)
    return md


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy", choices=list(STRATEGIES))
    p.add_argument("--top-k", type=int, nargs="+", default=[2, 4, 6])
    p.add_argument("--compare", nargs=2, metavar=("BASE", "NEW"))
    p.add_argument("--failures", metavar="STRATEGY", help="list questions with incomplete context at top_k=4")
    a = p.parse_args()
    if a.compare:
        compare(*a.compare)
    elif a.failures:
        failures(a.failures)
    elif a.strategy:
        run(a.strategy, a.top_k)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
