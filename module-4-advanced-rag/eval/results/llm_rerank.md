### Strategy `llm_rerank` — Two-stage retrieval: wide vector search (recall) + LLM relevance grading and filtering (precision).
_Run 2026-12-12 00:46; embeddings `gemini-embedding-001`, max_distance=0.45_

| top_k | Source precision | Context Recall | Complete context | Hit rate | MRR | False 'no info' | Avg sources in context | OOS rejection | 95% CI of Precision | avg latency, s |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.000 | 0.928 | 0.810 | 1.000 | 0.991 | 0.000 | 1.397 | 1.00 | 1.000–1.000 | 0.01 |
| 4 | 0.987 | 0.991 | 0.983 | 1.000 | 0.991 | 0.000 | 1.759 | 1.00 | 0.974–1.000 | 0.01 |
| 6 | 0.987 | 0.991 | 0.983 | 1.000 | 0.991 | 0.000 | 1.776 | 1.00 | 0.974–1.000 | 0.01 |

Context Precision / Context Recall by condition (language, question type):

| top_k | lang=en | lang=ru | lang=kk | type=simple | type=paraphrase | type=multi |
|---|---|---|---|---|---|---|
| 2 | 1.00 / 0.92 (n=38) | 1.00 / 0.94 (n=12) | 1.00 / 0.96 (n=8) | 1.00 / 1.00 (n=21) | 1.00 / 1.00 (n=16) | 1.00 / 0.80 (n=21) |
| 4 | 0.99 / 0.99 (n=38) | 0.98 / 1.00 (n=12) | 0.97 / 1.00 (n=8) | 1.00 / 1.00 (n=21) | 1.00 / 1.00 (n=16) | 0.96 / 0.98 (n=21) |
| 6 | 0.99 / 0.99 (n=38) | 0.98 / 1.00 (n=12) | 0.97 / 1.00 (n=8) | 1.00 / 1.00 (n=21) | 1.00 / 1.00 (n=16) | 0.96 / 0.98 (n=21) |
