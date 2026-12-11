### Strategy `baseline` — Original Module 3 retrieval: raw question -> one embedding -> top-k cosine search -> distance cut-off.
_Run 2026-12-12 00:22; embeddings `gemini-embedding-001`, max_distance=0.45_

| top_k | Source precision | Context Recall | Complete context | Hit rate | MRR | False 'no info' | Avg sources in context | OOS rejection | 95% CI of Precision | avg latency, s |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.802 | 0.908 | 0.793 | 1.000 | 0.991 | 0.000 | 1.862 | 0.60 | 0.733–0.862 | 0.01 |
| 4 | 0.596 | 0.976 | 0.931 | 1.000 | 0.991 | 0.000 | 3.431 | 0.60 | 0.524–0.675 | 0.01 |
| 6 | 0.461 | 0.987 | 0.966 | 1.000 | 0.991 | 0.000 | 4.983 | 0.60 | 0.395–0.532 | 0.01 |

Context Precision / Context Recall by condition (language, question type):

| top_k | lang=en | lang=ru | lang=kk | type=simple | type=paraphrase | type=multi |
|---|---|---|---|---|---|---|
| 2 | 0.83 / 0.89 (n=38) | 0.75 / 0.94 (n=12) | 0.75 / 0.96 (n=8) | 0.69 / 1.00 (n=21) | 0.69 / 1.00 (n=16) | 1.00 / 0.75 (n=21) |
| 4 | 0.63 / 0.97 (n=38) | 0.56 / 0.97 (n=12) | 0.51 / 1.00 (n=8) | 0.44 / 1.00 (n=21) | 0.54 / 1.00 (n=16) | 0.80 / 0.93 (n=21) |
| 6 | 0.49 / 0.98 (n=38) | 0.43 / 1.00 (n=12) | 0.37 / 1.00 (n=8) | 0.30 / 1.00 (n=21) | 0.52 / 1.00 (n=16) | 0.58 / 0.96 (n=21) |
