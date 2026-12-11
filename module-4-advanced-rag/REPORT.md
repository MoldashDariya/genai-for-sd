# Module 4 · Advanced RAG — improvement report for Steppe Guide

**Author:** Dariya Moldash · **System:** Steppe Guide — RAG travel assistant for Kazakhstan (built in
[Module 3](../module-3-rag)) · **Code:** this folder (`module-4-advanced-rag`)

## Result in one table

| Metric (production setting top_k = 4, 68 test questions) | Baseline (Module 3) | **After enhancement** | Change | 95 % CI of the change |
|---|---|---|---|---|
| 🎯 **Context Precision** (primary metric) | 0.596 | **0.987** | **+65.5 %** | +45.9 % … +90.0 % |
| 🚫 **Out-of-scope rejection** (secondary metric) | 0.60 | **1.00** | **+66.7 %** | +11 % … +233 % (only 10 questions) |
| 📥 Context Recall (guard) | 0.976 | 0.991 | +1.6 % | +0.0 % … +3.6 % |
| 🧩 Complete context (guard) | 0.931 | 0.983 | +5.6 % | +0.0 % … +13.7 % |
| Avg documents in the prompt | 3.43 | 1.76 | −49 % | |
| Retrieval latency (uncached) | 0.5 s | 4.2 s | +3.7 s | |

**Enhancement:** two-stage retrieval with LLM re-ranking (iteration 2). **The ≥ 30 % target is reached** for the
primary metric: the whole 95 % confidence interval of the gain (+46 … +90 %) is above +30 %. The noise of
the LLM-based method between independent runs is ±0.002 (section 2.5), which is about 200 times smaller
than the gain (+0.39).


---

## Part 1 · Kick-off: research setup

### 1.1 The system and its users

Steppe Guide answers travellers' questions about Kazakhstan **only from a curated knowledge base**
(31 annotated records → 33 chunks in ChromaDB, `gemini-embedding-001` embeddings, `gemini-3.8-flash`
LLM). The pipeline of Module 3:

```
question ─► embedding ─► ChromaDB top-k (k=4, cosine) ─► drop chunks with distance > 0.45 ─► LLM(prompt + context) ─► answer with [n] citations
```

What the user and the "business" (a travel service that puts its name on the answers) need:

| Need | Why it matters |
|---|---|
| **Trust** — no invented facts | wrong visa rules or "you can swim in the lake" is worse than no answer |
| **Honest refusals** | a question about Kyrgyzstan or borscht must get "I have no information", not a confident answer built from unrelated Kazakh documents |
| **Complete answers** for planning questions | "2-day trip: canyon + lakes" needs 3 documents, not 1 |
| **Multilingual** | EN / RU / KZ questions over English documents |
| **Low cost / latency** | every irrelevant chunk in the prompt costs tokens and distracts the LLM |

### 1.2 Candidate metrics

The RAG subsystem consists of *retrieval* (what goes into the context) and *generation* (what the LLM
writes from it). Generation can only be as good as the context, so the research focuses on **retrieval
quality, measured at the level of source documents** (a record of the dataset), and keeps an
end-to-end check of the answers.

| Metric | Definition | Value for the system |
|---|---|---|
| **Context Recall** | share of the *required* sources of a question that are in the context | completeness of answers |
| Complete-context rate | share of questions where *all* required sources are present | multi-part / planning questions |
| Hit rate, MRR | ≥1 required source found / rank of the first one | classic IR metrics |
| **Context Precision** | share of sources in the context that are relevant (required or acceptable) | noise in the prompt → hallucinations, wrong citations, tokens |
| **Out-of-scope (OOS) rejection rate** | share of questions *outside* the knowledge base that get an **empty** context | honest "no information" instead of a hallucination |
| False "no info" rate | in-scope questions that got an empty context | guard: the system must not become too strict |
| Latency | seconds per retrieval | guard: user experience |

### 1.3 Evaluation dataset

[`eval/testset.jsonl`](eval/testset.jsonl) — **68 hand-labelled questions**:

| Group | n | Examples |
|---|---|---|
| English, simple | 12 | "Can I swim in Big Almaty Lake?" |
| English, paraphrased (no keywords) | 12 | "Where can I see trees standing in the middle of a lake?" → Kaindy |
| English, multi-source | 14 | "Plan a 2-day trip from Almaty to see canyons and mountain lakes" → 3 sources |
| Russian (simple / paraphrased / multi) | 12 | «Где поющий бархан?», «Составь маршрут на два дня…» |
| Kazakh (simple / paraphrased / multi) | 8 | «Үлкен Алматы көлінде шомылуға бола ма?» |
| **Out of scope** (EN/RU/KZ) | 10 | Issyk-Kul, Schengen visa, borscht, Samarkand, Python code |

Each in-scope question has `gold` — the sources **required** for a complete answer — and `ok` — sources
that are useful but not required (e.g. the climate record for a winter trip). `ok` sources are not
counted as noise in precision, and not required for recall, so the precision metric does not punish
reasonable extra context.

### 1.4 Operating conditions

Every strategy is measured under:
* **context size** `top_k ∈ {2, 4, 6}` (4 is the production setting);
* **question language**: English / Russian / Kazakh (documents are English only);
* **question type**: simple / paraphrased / multi-source / out-of-scope.

### 1.5 Measurement validity

* Embeddings and LLM judgements are cached on disk (`.cache/`), so a re-run of the same configuration
  reproduces the same numbers and costs nothing.
* **Normal fluctuation** is estimated in two ways: (1) a 95 % *bootstrap* confidence interval over
  questions (how much the score would change on a different sample of questions); (2) for the
  LLM-based strategy — repeated runs **without** cache, which shows the run-to-run noise of the LLM.
* The improvement is accepted only if the **paired-bootstrap 95 % CI of the relative gain** lies above
  +30 %, i.e. the gain is larger than the fluctuations.

### 1.6 Tooling

| File | Purpose |
|---|---|
| [`eval/run_eval.py`](eval/run_eval.py) | runs a strategy over the test set for all `top_k`, writes `eval/results/<strategy>.json` + `.md`; `--compare A B` builds the gain table with paired bootstrap CI; `--failures` lists bad cases |
| [`eval/metrics.py`](eval/metrics.py) | metric definitions, bootstrap CI |
| [`eval/threshold_sweep.py`](eval/threshold_sweep.py) | iteration 1 analysis (distance cut-off sweep) |
| [`eval/stability.py`](eval/stability.py) | run-to-run fluctuation of the LLM re-ranker (no cache) |
| [`eval/answer_eval.py`](eval/answer_eval.py) | end-to-end check of generated answers (LLM-as-judge) |
| [`src/retrieval.py`](src/retrieval.py) | the retrieval strategies (`baseline`, `llm_rerank`) |


---

## Part 2 · Baseline: the current state of the system

`python -m eval.run_eval --strategy baseline --top-k 2 4 6` → [`eval/results/baseline.md`](eval/results/baseline.md)

| top_k | Context Precision | Context Recall | Complete context | Hit rate | MRR | False "no info" | Avg sources | OOS rejection | 95 % CI of Precision |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.802 | 0.908 | 0.793 | 1.000 | 0.991 | 0.000 | 1.86 | 0.60 | 0.733–0.862 |
| **4** | **0.596** | **0.976** | 0.931 | 1.000 | 0.991 | 0.000 | 3.43 | **0.60** | 0.524–0.675 |
| 6 | 0.461 | 0.987 | 0.966 | 1.000 | 0.991 | 0.000 | 4.98 | 0.60 | 0.395–0.532 |

Context Precision / Context Recall by condition (top_k = 4):

| English (n=38) | Russian (n=12) | Kazakh (n=8) | Simple (n=21) | Paraphrased (n=16) | Multi-source (n=21) |
|---|---|---|---|---|---|
| 0.63 / 0.97 | 0.56 / 0.97 | 0.51 / 1.00 | 0.44 / 1.00 | 0.54 / 1.00 | 0.80 / 0.93 |

### 2.1 Milestone conclusion: what really needs improvement

* **Recall is not the problem.** The multilingual embeddings find the needed document for 100 % of the
  questions (hit rate 1.0), and recall is 0.98. Even the "hard" groups (Kazakh, paraphrased) are at
  0.97–1.00. Recall cannot grow by 30 %, and work on recall (query rewriting, hybrid search, multi-query)
  would bring almost nothing to the user.
* **Precision is the problem.** At the production setting top_k = 4 only **60 %** of the documents in
  the prompt are relevant. The worst groups are simple questions (0.44: one needed document plus three
  "neighbours") and questions in Kazakh and Russian (0.51 and 0.56: cross-language similarity is lower and
  noisier). Every extra document costs tokens, and the LLM may pick up wrong facts from it or cite it.
* **Out-of-scope questions are handled badly at the retrieval level:** 4 of 10 get a non-empty context.
  "Issyk-Kul (Kyrgyzstan)" gets Kazakh mountain lakes, "how to cook borscht" gets beshbarmak, "sights of
  Samarkand" gets Turkistan and Shymkent, and "Schengen visa" gets the Kazakhstan visa record. The
  assistant then has to resist the misleading context by itself.
* The fixed top_k is a blunt tool. A larger k buys recall at the cost of precision (0.80 → 0.46), and a
  smaller k loses recall for multi-part questions (0.75 for multi-source questions at k = 2).

**Decision:** primary metric = **Context Precision @ top_k = 4**, secondary = **out-of-scope rejection
rate**, guards = Context Recall and complete-context rate (they must not drop) and latency.
Goal: precision ≥ 0.775 (+30 %) with recall ≥ 0.95.

---

## Part 3 · Iteration 1: tune the distance cut-off (rejected)

**Hypothesis:** irrelevant documents are just "further away", so a stricter `MAX_DISTANCE` will remove
them. This is the cheapest option: no new components and no latency.

`python -m eval.threshold_sweep` → [`eval/results/threshold_sweep.md`](eval/results/threshold_sweep.md)

Cosine distance of retrieved sources:

| group | n | min | median | max |
|---|---|---|---|---|
| relevant (gold / ok) | 112 | 0.152 | 0.296 | **0.453** |
| irrelevant, in-scope question | 110 | **0.296** | 0.388 | 0.512 |
| any source of an out-of-scope question | 38 | 0.311 | 0.518 | 0.566 |

| MAX_DISTANCE | Context Precision | Context Recall | Complete context | False "no info" | OOS rejection |
|---|---|---|---|---|---|
| 0.45 (baseline) | 0.596 | 0.976 | 0.931 | 0.000 | 0.60 |
| 0.42 | 0.655 | 0.967 | 0.931 | 0.000 | 0.80 |
| 0.40 | 0.703 | 0.945 | 0.914 | 0.034 | 0.90 |
| 0.36 | 0.750 | 0.876 | 0.828 | 0.086 | 0.90 |
| **0.34** (best precision) | **0.782** | 0.836 | 0.776 | **0.121** | 0.90 |
| 0.30 | 0.668 | 0.612 | 0.534 | 0.328 | 1.00 |

**Conclusion of iteration 1.** The distance ranges of relevant and irrelevant documents **overlap**
(relevant up to 0.453, irrelevant from 0.296). A distance is a global, question-independent measure of
"topical similarity". It cannot tell whether a document *answers this question*: "Kaindy Lake" is close
to "Can I swim in Big Almaty Lake?" because both are mountain lakes near Almaty. The best threshold
(0.34) formally gives +31 % precision, but recall drops by 14 % and **12 % of normal questions get "no
information"**. That is a worse system, so the gain does not count. A moderate threshold (0.42) is a
reasonable cheap fix for out-of-scope questions (0.6 → 0.8), but precision gains only +10 %.

**Argument for the next attempt:** relevance has to be judged **per question, with the meaning of both
texts**, not by a single distance. That is the job of a re-ranker: a model that reads the question and
the document together (cross-attention) instead of comparing two independent vectors. The questions are
multilingual (KZ/RU over English documents), and the common free cross-encoders (e.g. ms-marco-MiniLM)
are trained on English data only. So the re-ranker is an LLM, and the strong first stage stays: it already has
recall 0.98, so the re-ranker only has to *remove*, not *find*.

---

## Part 4 · Iteration 2: two-stage retrieval with LLM re-ranking (accepted)

### 4.1 Approach

```
question ─► embedding ─► ChromaDB top-8 chunks, loose cut-off 0.55 ─► 1 candidate per source (closest chunk)
        ─► LLM judge: grade every candidate 0-3 for THIS question (one call, JSON) ─► keep grade ≥ 2, sort by grade
        ─► at most top_k sources ─► answer generation (unchanged prompt)
```

* **Stage 1 (recall):** the vector search *over-fetches* (8 chunks instead of 4, distance ≤ 0.55
  instead of 0.45), so the re-ranker gets every plausible document.
* **Stage 2 (precision):** one LLM call grades all candidates together on a 0–3 scale with explicit
  definitions ([prompt in `src/retrieval.py`](src/retrieval.py)). 3 = directly answers (each needed
  document of a multi-part question gets 3), 2 = clearly useful facts (logistics, season), 1 = same
  topic or region but not used, 0 = unrelated. The prompt tells the judge to work by meaning across
  languages and to grade everything 0–1 for questions outside the knowledge base. The judge runs at
  temperature 0 and its result is parsed from JSON.
* **Dynamic context size:** `top_k` is now a *maximum*. A simple question gets 1 document, a planning
  question 3–4, and an out-of-scope question 0, so the LLM answers "no information".
* One call per question, not one per document: a fixed extra cost of about 3–4 s and about 1.5 k input
  tokens.

### 4.2 Measurements

`python -m eval.run_eval --strategy llm_rerank --top-k 2 4 6` → [`eval/results/llm_rerank.md`](eval/results/llm_rerank.md)

| top_k | Context Precision | Context Recall | Complete context | Hit rate | MRR | False "no info" | Avg sources | OOS rejection | 95 % CI of Precision |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.000 | 0.928 | 0.810 | 1.000 | 0.991 | 0.000 | 1.40 | 1.00 | 1.000–1.000 |
| **4** | **0.987** | **0.991** | 0.983 | 1.000 | 0.991 | 0.000 | 1.76 | **1.00** | 0.974–1.000 |
| 6 | 0.987 | 0.991 | 0.983 | 1.000 | 0.991 | 0.000 | 1.78 | 1.00 | 0.974–1.000 |

Context Precision / Context Recall by condition (top_k = 4), baseline → re-ranking:

| English | Russian | Kazakh | Simple | Paraphrased | Multi-source |
|---|---|---|---|---|---|
| 0.63 → **0.99** / 0.97 → 0.99 | 0.56 → **0.98** / 0.97 → 1.00 | 0.51 → **0.97** / 1.00 → 1.00 | 0.44 → **1.00** / 1.00 → 1.00 | 0.54 → **1.00** / 1.00 → 1.00 | 0.80 → **0.96** / 0.93 → 0.98 |

The improvement holds under **every operating condition**: all three languages, all question types and
all context sizes. The result no longer depends on top_k: with k = 4 and k = 6 the context is the same,
because the judge decides how many documents are needed.

### 4.3 Gain and its validity

`python -m eval.run_eval --compare baseline llm_rerank` → [`eval/results/compare_baseline__llm_rerank.md`](eval/results/compare_baseline__llm_rerank.md)
(the paired bootstrap resamples the *same* questions for both systems, 2000 resamples)

| top_k | metric | baseline | new | relative gain | 95 % CI of gain |
|---|---|---|---|---|---|
| 2 | Context Precision | 0.802 | 1.000 | +24.7 % | +16.0 % … +34.9 % |
| **4** | **Context Precision** | **0.596** | **0.987** | **+65.5 %** | **+45.9 % … +90.0 %** |
| 6 | Context Precision | 0.461 | 0.987 | +114.0 % | +84.6 % … +153.1 % |
| 2 / 4 / 6 | OOS rejection | 0.60 | 1.00 | +66.7 % | +11.1 % … +233.3 % |
| 4 | Context Recall | 0.976 | 0.991 | +1.6 % | +0.0 % … +3.6 % |
| 4 | Complete context | 0.931 | 0.983 | +5.6 % | +0.0 % … +13.7 % |

* At the production setting (k = 4) the **whole** confidence interval is above the +30 % threshold.
* At k = 2 the gain is smaller (+25 %), because the baseline with two documents is already less noisy.
  But the baseline loses recall there, so k = 2 is not a real alternative.
* **Robustness check.** If the `ok` labels (acceptable extra documents) are counted as noise too, the
  precision is 0.473 → 0.920 (+94 %). So the result does not depend on how generous the labelling is.
* The out-of-scope set is small (10 questions), so its interval is wide. That is why it is the
  *secondary* metric. Even its lower bound is positive.

### 4.4 Remaining errors (top_k = 4)

`python -m eval.run_eval --failures llm_rerank`

* `mu-14` "Weekend from Astana: a lake resort, and how to get there by train?" — the Astana city record
  (which mentions the trains) was graded 1. The answer still has the train information from
  `transport-intercity`. This is a borderline label rather than a real loss.
* Precision < 1 comes from three 2-day trip questions (`mu-01`, `kk-06`, `ru-08`). In them the judge
  also kept the general climate record or the intercity transport record (grade 2). They are arguably
  useful for planning a trip, but I did not include them in the labels, so they count as noise.

### 4.5 Fluctuation of the LLM-based method

`python -m eval.stability --runs 2` → [`eval/results/stability.md`](eval/results/stability.md): three
independent runs at top_k = 4 (the main run plus two runs **without cache**):

| run | Context Precision | Context Recall | Complete context | OOS rejection |
|---|---|---|---|---|
| 1 | 0.987 | 0.991 | 0.983 | 1.000 |
| 2 | 0.983 | 0.991 | 0.983 | 1.000 |
| 3 | 0.987 | 0.991 | 0.983 | 1.000 |
| **mean ± sd** | **0.986 ± 0.002** | 0.991 ± 0.000 | 0.983 ± 0.000 | 1.000 ± 0.000 |

The run-to-run noise (±0.002) is about **200× smaller** than the gain (+0.39). So the gain is far
"above the normal fluctuations". The baseline is deterministic, because the same embeddings always give
the same neighbours.

### 4.6 End-to-end check: the answers

`python -m eval.answer_eval` → [`eval/results/answers.md`](eval/results/answers.md): 30 questions (all 10
out-of-scope + 20 in-scope of every language and type). Both pipelines generate answers with the same
LLM and prompt. An LLM judge grades each answer against the **whole knowledge base**
(groundedness) and the key documents of the question (completeness).

| strategy | OOS: honest refusal | OOS: no invented facts | in-scope: grounded | in-scope: complete | in-scope: wrongly refused | avg context, chars |
|---|---|---|---|---|---|---|
| baseline | 1.00 | 1.00 | 1.00 | 0.93 | 0.00 | 1864 |
| **llm_rerank** | 1.00 | 1.00 | 0.95 | **0.97** | 0.00 | **995** (−47 %) |

What this shows (honestly):
* The generator (`gemini-3.8-flash` with a strict "answer only from the context" prompt) is strong
  enough to ignore noisy context. Even with misleading documents it refused all 10 out-of-scope
  questions. So with *this* LLM, the noise did not yet turn into visible hallucinations. The retrieval
  improvement removes the *risk* instead of relying on the generator to resist it.
* **Completeness improved** (0.93 → 0.97). In 3 multi-part questions the baseline lost a needed
  document because noise took its place in the top-4: Aksu-Zhabagly in "special permits", Kaindy Lake
  in the Russian 2-day route, Khan Shatyr in "Astana in winter". The re-ranked context covered them.
* **The prompt is 47 % shorter** for the same or better answers, which means less cost and latency in
  generation.
* One answer (`kk-06`, Kazakh) was graded "not fully grounded": while writing in Kazakh, the LLM called
  Kaindy's sunken spruces "birches" (the word *қайың* = birch is the root of the lake's name). This is a
  translation slip in generation, not a retrieval error. With n = 20, the difference in groundedness
  (1.00 vs 0.95) is one answer and is not significant.

---

## Part 5 · Conclusions

1. **Choosing the metric was the key decision.** The textbook target, retrieval recall, was already
   0.98. Measuring several metrics under different conditions showed that the system's weakness was
   **noise** (precision 0.60) and **bad handling of out-of-scope questions** (0.60), not missed documents.
2. **Iteration 1** (stricter distance cut-off) was rejected with evidence. The distance distributions
   of relevant and irrelevant documents overlap, so precision can only be bought with recall.
3. **Iteration 2** (two-stage retrieval: vector over-fetch + LLM re-ranking) is a qualitative change.
   Relevance is judged per question and by meaning, across languages. **Context Precision +65.5 %**
   (CI +46 … +90 %), **out-of-scope rejection 0.6 → 1.0**, with no loss of recall, under every
   condition, and with negligible run-to-run noise.
4. In the answers the gain shows as more complete multi-part answers and a 2× shorter prompt. The
   assistant no longer depends on the generator to ignore misleading documents.
5. **Cost:** +1 LLM call and about +3.7 s of latency per question on the free tier.

### Limitations and next steps

* The test set (68 questions) and the gold labels were made by the author. The out-of-scope group is
  small (10). A larger, independently labelled set would narrow the confidence intervals.
* The same LLM family works as re-ranker, generator and judge. An independent judge model or human
  grading of a sample would make the end-to-end check stronger.
* The answer-level effect of noisy context is expected to be larger with weaker or cheaper generators.
  The older Gemini "lite" models are no longer available on this API key, so this condition could not be
  measured. It is the first experiment to run with an EPAM DIAL key (`gemini-2.0-flash-lite`).
* Latency: the grading could run on a smaller or faster model, be cached per question, or be skipped
  when the top candidate is very close (distance < 0.2) and the others are far.

