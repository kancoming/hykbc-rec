"""Top-K ranking evaluation metrics (Recall@K, Precision@K, NDCG@K)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def metrics_for_user(
    ranked_recipe_ids: Sequence[int],
    positive_recipe_ids: Iterable[int],
    k_values: Sequence[int] = (10,),
) -> dict[str, float]:
    positives = set(map(int, positive_recipe_ids))
    if not positives:
        raise ValueError("At least one held-out positive item is required")
    result: dict[str, float] = {}
    for k in k_values:
        top_k = list(map(int, ranked_recipe_ids[:k]))
        relevance = [int(rid in positives) for rid in top_k]
        hits = sum(relevance)
        dcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(relevance))
        ideal_hits = min(len(positives), k)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
        result[f"Recall@{k}"] = hits / len(positives)
        result[f"Precision@{k}"] = hits / k
        result[f"NDCG@{k}"] = dcg / idcg if idcg > 0 else 0.0
    return result


def macro_average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("At least one user metric row is required")
    keys = tuple(rows[0].keys())
    return {k: sum(row[k] for row in rows) / len(rows) for k in keys}
