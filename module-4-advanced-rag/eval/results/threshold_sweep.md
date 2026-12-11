### Iteration 1 — distance threshold sweep (top_k=4)

Cosine distance of retrieved sources:

| group | n | min | median | max |
|---|---|---|---|---|
| relevant (gold/ok) | 112 | 0.152 | 0.296 | 0.453 |
| irrelevant, in-scope question | 110 | 0.296 | 0.388 | 0.512 |
| any source, out-of-scope question | 38 | 0.311 | 0.518 | 0.566 |

| MAX_DISTANCE | Source precision | Context Recall | Complete context | False 'no info' | OOS rejection |
|---|---|---|---|---|---|
| 0.45 | 0.596 | 0.976 | 0.931 | 0.000 | 0.60 |
| 0.42 | 0.655 | 0.967 | 0.931 | 0.000 | 0.80 |
| 0.40 | 0.703 | 0.945 | 0.914 | 0.034 | 0.90 |
| 0.38 | 0.713 | 0.902 | 0.862 | 0.069 | 0.90 |
| 0.36 | 0.750 | 0.876 | 0.828 | 0.086 | 0.90 |
| 0.34 | 0.782 | 0.836 | 0.776 | 0.121 | 0.90 |
| 0.32 | 0.740 | 0.724 | 0.672 | 0.241 | 0.90 |
| 0.30 | 0.668 | 0.612 | 0.534 | 0.328 | 1.00 |
| 0.28 | 0.621 | 0.549 | 0.466 | 0.379 | 1.00 |
