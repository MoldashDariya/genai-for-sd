"""Iteration 1: can a better cosine-distance cut-off alone fix context precision?

Sweeps MAX_DISTANCE for the baseline retriever (top_k=4) and prints precision / recall / OOS rejection,
plus the distance distributions of relevant vs irrelevant sources.

Usage: python -m eval.threshold_sweep
"""
from statistics import mean, median

from src.embeddings import EmbeddingsClient
from src.vector_store import VectorStore

from .metrics import score_question
from .run_eval import RESULTS_DIR, load_testset

TOP_K = 4
THRESHOLDS = [0.45, 0.42, 0.40, 0.38, 0.36, 0.34, 0.32, 0.30, 0.28]


def main() -> None:
    embedder, store = EmbeddingsClient(), VectorStore()
    questions = load_testset()
    raw = {}  # question id -> [(source_id, distance)] best chunk per source, top_k=4 without cut-off
    for q in questions:
        hits = store.search(embedder.embed_one(q["question"]), top_k=TOP_K)
        best = {}
        for h in hits:
            sid = h.metadata["source_id"]
            best[sid] = min(best.get(sid, 9), h.distance)
        raw[q["id"]] = sorted(best.items(), key=lambda x: x[1])

    rel, irr, oos = [], [], []
    for q in questions:
        for sid, d in raw[q["id"]]:
            if not q["gold"]:
                oos.append(d)
            elif sid in q["gold"] or sid in q["ok"]:
                rel.append(d)
            else:
                irr.append(d)

    lines = ["### Iteration 1 — distance threshold sweep (top_k=4)", "",
             "Cosine distance of retrieved sources:", "",
             "| group | n | min | median | max |", "|---|---|---|---|---|"]
    for name, xs in (("relevant (gold/ok)", rel), ("irrelevant, in-scope question", irr),
                     ("any source, out-of-scope question", oos)):
        lines.append(f"| {name} | {len(xs)} | {min(xs):.3f} | {median(xs):.3f} | {max(xs):.3f} |")
    lines += ["", "| MAX_DISTANCE | Source precision | Context Recall | Complete context | False 'no info' | OOS rejection |",
              "|---|---|---|---|---|---|"]
    for t in THRESHOLDS:
        ins, rej = [], []
        for q in questions:
            sources = [s for s, d in raw[q["id"]] if d <= t]
            sc = score_question(q["gold"], sources, q["ok"])
            (ins if q["gold"] else rej).append(sc)
        lines.append(f"| {t:.2f} | {mean(s['precision'] for s in ins):.3f} | {mean(s['recall'] for s in ins):.3f} | "
                     f"{mean(s['complete'] for s in ins):.3f} | {mean(s['empty'] for s in ins):.3f} | "
                     f"{mean(s['rejected'] for s in rej):.2f} |")
    md = "\n".join(lines) + "\n"
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "threshold_sweep.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
