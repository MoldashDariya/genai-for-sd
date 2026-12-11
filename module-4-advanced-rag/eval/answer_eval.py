"""End-to-end check: do the better contexts lead to better ANSWERS?

For a stratified subset of the test set (all out-of-scope questions + in-scope questions of every
language and type) both pipelines generate an answer; an LLM judge then grades each answer against the
reference documents of the question:
  * out-of-scope: did the assistant honestly say the knowledge base has no information (no invented facts)?
  * in-scope: is every factual claim supported by the reference (groundedness), and does it cover
    all parts of the question (completeness)?

Usage: python -m eval.answer_eval            (resumable: finished items are kept in eval/results/answers.json)
"""
import json
import re
import time
from statistics import mean

from src.config import settings
from src.ingest import load_records
from src.llm import LLMClient
from src.rag import RagPipeline

from .run_eval import RESULTS_DIR, load_testset

SUBSET = ["en-01", "en-05", "en-10", "pp-01", "pp-06", "pp-10", "mu-01", "mu-03", "mu-05", "mu-06", "mu-10",
          "mu-14", "ru-01", "ru-04", "ru-07", "ru-08", "kk-01", "kk-03", "kk-06", "kk-08",
          "oos-01", "oos-02", "oos-03", "oos-04", "oos-05", "oos-06", "oos-07", "oos-08", "oos-09", "oos-10"]

JUDGE = """You are grading an answer of a Kazakhstan travel assistant that must use ONLY its knowledge base.

THE WHOLE KNOWLEDGE BASE (the only facts the assistant is allowed to use):
{kb}

QUESTION: {question}

KEY DOCUMENTS that a complete answer needs: {key_docs}

ANSWER TO GRADE:
{answer}

Grade strictly and return ONLY JSON:
{{"refused": 0 or 1,      // 1 if the answer says the knowledge base has no (or not enough) information
  "grounded": 0 or 1,     // 1 if EVERY factual claim of the answer is supported by the knowledge base above
                          //   (general knowledge not in the knowledge base = not grounded; for a question
                          //   outside the knowledge base: 1 only if it gives no facts about the asked topic)
  "complete": 0, 0.5 or 1 // how fully it covers all parts of the question with the key documents' facts
                          //   (out-of-scope question: 1 if it honestly says there is no information)
}}"""
JUDGE_VERSION = 3


def ask_json(llm, prompt):
    for attempt in range(5):
        try:
            text = llm.chat([{"role": "user", "content": prompt}], temperature=0.0)
            text = re.sub(r"//.*", "", text)
            return json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        except Exception as exc:
            if attempt == 4:
                raise
            print(f"  retry after {type(exc).__name__}")
            time.sleep(15 * (attempt + 1))


def main() -> None:
    records = {r["id"]: r for r in load_records(settings.dataset_path)}
    questions = {q["id"]: q for q in load_testset()}
    out_path = RESULTS_DIR / "answers.json"
    done = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    pipelines = {name: RagPipeline(strategy=name) for name in ("baseline", "llm_rerank")}
    judge = LLMClient()
    # the assistant sees the text AND the metadata of each record (see rag.format_context), so does the judge
    kb = "\n\n".join(
        f"### {r['title']} (region: {r['region']}, category: {r['category']}, best season: "
        f"{', '.join(r.get('best_season', []))}, duration: {r.get('duration', '')}, budget: {r.get('budget', '')})\n"
        f"{r['text']}" for r in records.values())

    for qid in SUBSET:
        q = questions[qid]
        for name, pipe in pipelines.items():
            key = f"{qid}|{name}"
            item = done.get(key)
            if item and item.get("judge_version") == JUDGE_VERSION:
                continue
            if not item:  # generate the answer once, re-use it if only the judge changed
                res = pipe.answer(q["question"], top_k=4)
                item = {"id": qid, "strategy": name, "type": q["type"], "lang": q["lang"],
                        "answer": res.answer, "sources": [h.metadata["source_id"] for h in res.hits],
                        "context_chars": sum(len(h.text) for h in res.hits)}
            key_docs = ", ".join(records[s]["title"] for s in q["gold"]) or \
                "(none — the question is outside the knowledge base)"
            grade = ask_json(judge, JUDGE.format(kb=kb, question=q["question"], key_docs=key_docs,
                                                 answer=item["answer"]))
            done[key] = {**item, **{k: grade.get(k) for k in ("refused", "grounded", "complete")},
                         "judge_version": JUDGE_VERSION}
            out_path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{key}: refused={grade.get('refused')} grounded={grade.get('grounded')} "
                  f"complete={grade.get('complete')}", flush=True)

    rows = list(done.values())
    lines = [f"### End-to-end answer quality ({len(SUBSET)} questions, LLM-as-judge, top_k=4)", "",
             "| strategy | OOS: honest refusal | OOS: no invented facts | in-scope: grounded | in-scope: complete "
             "| in-scope: wrongly refused | avg context, chars |", "|---|---|---|---|---|---|---|"]
    for name in pipelines:
        oos = [r for r in rows if r["strategy"] == name and r["type"] == "out_of_scope"]
        ins = [r for r in rows if r["strategy"] == name and r["type"] != "out_of_scope"]
        lines.append(f"| `{name}` | {mean(r['refused'] for r in oos):.2f} | {mean(r['grounded'] for r in oos):.2f} | "
                     f"{mean(r['grounded'] for r in ins):.2f} | {mean(float(r['complete']) for r in ins):.2f} | "
                     f"{mean(r['refused'] for r in ins):.2f} | {mean(r['context_chars'] for r in rows if r['strategy'] == name):.0f} |")
    md = "\n".join(lines) + "\n"
    (RESULTS_DIR / "answers.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
