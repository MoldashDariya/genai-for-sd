### End-to-end answer quality (30 questions, LLM-as-judge, top_k=4)

| strategy | OOS: honest refusal | OOS: no invented facts | in-scope: grounded | in-scope: complete | in-scope: wrongly refused | avg context, chars |
|---|---|---|---|---|---|---|
| `baseline` | 1.00 | 1.00 | 1.00 | 0.93 | 0.00 | 1864 |
| `llm_rerank` | 1.00 | 1.00 | 0.95 | 0.97 | 0.00 | 995 |
