### `llm_rerank` vs `baseline`

| top_k | metric | baseline | new | relative gain | 95% CI of gain (paired bootstrap) |
|---|---|---|---|---|---|
| 2 | Source precision | 0.802 | 1.000 | +24.7% | +16.0% … +34.9% |
| 2 | OOS rejection | 0.600 | 1.000 | +66.7% | +11.1% … +233.3% |
| 2 | Context Recall | 0.908 | 0.928 | +2.2% | +0.0% … +5.2% |
| 2 | Complete context | 0.793 | 0.810 | +2.2% | +0.0% … +7.1% |
| 4 | Source precision | 0.596 | 0.987 | +65.5% | +45.9% … +90.0% |
| 4 | OOS rejection | 0.600 | 1.000 | +66.7% | +11.1% … +233.3% |
| 4 | Context Recall | 0.976 | 0.991 | +1.6% | +0.0% … +3.6% |
| 4 | Complete context | 0.931 | 0.983 | +5.6% | +0.0% … +13.7% |
| 6 | Source precision | 0.461 | 0.987 | +114.0% | +84.6% … +153.1% |
| 6 | OOS rejection | 0.600 | 1.000 | +66.7% | +11.1% … +233.3% |
| 6 | Context Recall | 0.987 | 0.991 | +0.4% | +0.0% … +1.3% |
| 6 | Complete context | 0.966 | 0.983 | +1.8% | +0.0% … +5.7% |
