# Module 4: Advanced RAG — improving Steppe Guide

## 🎥 Demo video

### ▶️ [**WATCH THE DEMO VIDEO**](https://drive.google.com/file/d/15cb_UGXS9-XJ4TJmgv66W38KEK98Dg_Z/view?usp=sharing)

> **Video link:** https://drive.google.com/file/d/15cb_UGXS9-XJ4TJmgv66W38KEK98Dg_Z/view?usp=sharing

## 📄 Report

**[REPORT.md](REPORT.md)**: the full research report. It covers the kick-off (chosen metrics and why),
the automated evaluation setup, the baseline measurements, two iterations of enhancement with
conclusions, the end-to-end check of the answers, and the final result.

## TL;DR

The Module 3 assistant ([`../module-3-rag`](../module-3-rag)) almost never *missed* the right documents
(Context Recall 0.98). Its real weakness was **noise**: about 40 % of the documents it put into the LLM
context were irrelevant, and 4 of 10 questions outside the knowledge base (Kyrgyzstan, borscht,
Samarkand…) still got "related-looking" Kazakh documents, which invites hallucinated answers.

| Metric (top_k = 4, 68-question test set) | Module 3 baseline | **Module 4** | Change |
|---|---|---|---|
| 🎯 **Context Precision** (primary) | 0.596 | **0.987** | **+65.5 %** (95 % CI +46 … +90 %) |
| 🚫 **Out-of-scope rejection** (secondary) | 0.60 | **1.00** | **+66.7 %** |
| 📥 Context Recall (guard) | 0.976 | 0.991 | +1.6 % (no loss) |
| 🧩 Complete context (guard) | 0.931 | 0.983 | +5.6 % |
| Avg documents in the prompt | 3.4 | 1.8 | about 2× fewer tokens |

**Enhancement:** two-stage retrieval with **LLM re-ranking**. Stage 1 (vector search) over-fetches 8
candidates with a loose cut-off, so it keeps recall. Stage 2 is an LLM judge that grades each candidate
0–3 for this exact question (it works across languages: RU/KZ questions, EN documents), keeps only grades ≥ 2 and orders by grade.
Iteration 1 (tuning the distance cut-off) was tried first and rejected: it cannot separate relevant
from irrelevant documents without losing recall (see the report).

## What is new compared with Module 3

| File | What |
|---|---|
| [`src/retrieval.py`](src/retrieval.py) | retrieval strategies: `baseline` (Module 3) and **`llm_rerank`** (Module 4) |
| [`src/rag.py`](src/rag.py) | the pipeline uses the strategy from `RETRIEVAL_STRATEGY` and returns grades and candidates for the UI |
| [`src/embeddings.py`](src/embeddings.py) | disk cache of embeddings (reproducible, saves API quota) |
| [`eval/`](eval) | **automated evaluation**: test set, metrics, runners, results |
| [`app.py`](app.py) | **redesigned UI** with three tabs: Chat · Baseline vs Advanced · Evaluation dashboard |
| [`REPORT.md`](REPORT.md) | the report |

## UI

Editorial design: serif headlines (Source Serif 4), Inter body text, IBM Plex Mono for metadata, a cream
"steppe" palette with a terracotta accent, thin rules instead of shadows. No sidebar: navigation (Ask · Compare pipelines · Evaluation), an
**EN/RU/KZ switch that translates the whole interface** (strings in `ui_text.py`; the assistant itself always answers
in the language of the question), and a Settings menu sit in the header.

**Photos.** 30 of the 31 places have a photo from Wikimedia Commons in `assets/photos/` (shown in the source tiles
and the header, each with its author and licence; full list in [`assets/photos/CREDITS.md`](assets/photos/CREDITS.md)).
Places without a freely licensed photo fall back to a coloured tile. The photos are UI only: they are not part of
the knowledge base, retrieval or evaluation.

* **Ask**: the answer is typeset like an article — serif headings, numbered steps, `[n]` citations as small
  superscripts — followed by source tiles. The **In the context** panel on the right shows, for the latest answer,
  every candidate found by vector search with its LLM grade (0–3), kept or ~~dropped~~, plus the exact prompt sent
  to the LLM. A status line shows each stage while the answer is produced. Shareable links: `?q=your+question`.
* **Compare pipelines**: the same question goes through both pipelines side by side (optionally with both LLM
  answers). A one-line verdict says what the re-ranker changed (noise removed, relevant notes brought in, or an
  honest empty context).
* **Evaluation**: metric cards with the gain over the baseline, an **acceptance-criterion banner** (gain of Context
  Precision with its paired-bootstrap 95% CI vs the +30% threshold), precision by language and question type,
  the precision/recall table for top_k 2/4/6, stability, answer quality and the full report.
* **Settings**: Module 3 / Module 4 retrieval, top-k, metadata filters (region, category, season), clear chat.
* Failure handling: if ChromaDB is down, the key is rejected or the provider rate-limits, the UI says what happened
  and how to fix it (with a Retry button) instead of a stack trace; the conversation is kept.

## How to run

```bash
cd module-4-advanced-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # put your Gemini (or DIAL) key into .env
./scripts/start_db.sh             # ChromaDB server (separate terminal) — or: docker compose up -d
python -m src.ingest --reset      # load the dataset
streamlit run app.py              # web UI → http://localhost:8501
```

CLI:

```bash
python -m src.cli -q "Can I swim in Big Almaty Lake?"                       # Module 4 pipeline
python -m src.cli -q "Как приготовить борщ?" --search-only                  # retrieval only, with grades
python -m src.cli -q "Как приготовить борщ?" --search-only --strategy baseline
```

Evaluation:

```bash
python -m eval.run_eval --strategy baseline   --top-k 2 4 6   # baseline measurements
python -m eval.threshold_sweep                                # iteration 1 analysis
python -m eval.run_eval --strategy llm_rerank --top-k 2 4 6   # iteration 2 measurements
python -m eval.run_eval --compare baseline llm_rerank         # gain + paired bootstrap CI
python -m eval.stability --runs 2                             # run-to-run fluctuation of the LLM re-ranker
python -m eval.answer_eval                                    # end-to-end answer quality (LLM-as-judge)
```

Results are written to [`eval/results/`](eval/results).

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `RETRIEVAL_STRATEGY` | `llm_rerank` | `baseline` = Module 3 retrieval, `llm_rerank` = Module 4 |
| `TOP_K` | `4` | max documents in the context |
| `MAX_DISTANCE` | `0.45` | cosine cut-off of the baseline |
| `LLM_PROVIDER`, `EMBEDDINGS_PROVIDER`, `CHAT_MODEL`, `EMBEDDING_MODEL` | | same as in Module 3 (Gemini via OpenAI-compatible API, or EPAM DIAL) |

## Trade-offs

* +1 LLM call per question: retrieval latency goes from about 0.5 s to about 4 s on the free Gemini tier.
  The re-ranker is a single call that grades all candidates together, not one call per document.
* The re-ranker's judgement is non-deterministic. Its run-to-run fluctuation is measured and reported
  (`eval/stability.py`).
