"""Retrieval metrics computed at the level of source documents (one record of the dataset = one source)."""
import random
from statistics import mean
from typing import Dict, List, Sequence


def unique_sources(hits) -> List[str]:
    """Ordered list of distinct source ids in the retrieved context (several chunks may share a source)."""
    seen: List[str] = []
    for h in hits:
        sid = h.metadata["source_id"]
        if sid not in seen:
            seen.append(sid)
    return seen


def score_question(gold: Sequence[str], retrieved: Sequence[str], ok: Sequence[str] = ()) -> Dict[str, float]:
    """Per-question scores. For out-of-scope questions (empty gold) only `rejected` is meaningful.

    gold - sources REQUIRED for a complete answer (used for recall);
    ok   - sources that are also useful (e.g. general climate info for a winter trip): they are not
           counted as noise in precision, but are not required either.
    """
    if not gold:
        return {"rejected": float(len(retrieved) == 0)}
    found = [g for g in gold if g in retrieved]
    first_rank = next((i + 1 for i, s in enumerate(retrieved) if s in gold), None)
    return {
        "recall": len(found) / len(gold),                      # context recall
        "complete": float(len(found) == len(gold)),            # all needed sources present
        "hit": float(bool(found)),                             # at least one needed source
        "mrr": 1.0 / first_rank if first_rank else 0.0,
        "precision": (sum(s in gold or s in ok for s in retrieved) / len(retrieved)) if retrieved else 0.0,
        "n_sources": float(len(retrieved)),
        "empty": float(len(retrieved) == 0),                   # false "no information"
    }


def aggregate(rows: List[Dict], key: str) -> float:
    values = [r["scores"][key] for r in rows if key in r["scores"]]
    return mean(values) if values else float("nan")


def bootstrap_ci(values: List[float], n: int = 2000, seed: int = 42, alpha: float = 0.05):
    """95% bootstrap confidence interval of the mean (sampling fluctuation over questions)."""
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def paired_bootstrap_gain(base: List[float], new: List[float], n: int = 2000, seed: int = 7):
    """95% CI of the relative gain mean(new)/mean(base) - 1, resampling the same questions for both systems."""
    rng = random.Random(seed)
    idx = list(range(len(base)))
    gains = []
    for _ in range(n):
        s = rng.choices(idx, k=len(idx))
        b = mean(base[i] for i in s)
        if b > 0:
            gains.append(mean(new[i] for i in s) / b - 1)
    gains.sort()
    return gains[int(len(gains) * 0.025)], gains[int(len(gains) * 0.975) - 1]
