"""Per-user 6:2:2 splitting, recipe embedding loading, and training-history padding."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from recipe_io import check_catalog, read_table, validate_vectors


def load_interactions(path: Path) -> pd.DataFrame:
    frame = read_table(path, "user_id", "recipe_id")[["user_id", "recipe_id"]]
    if frame.duplicated().any():
        raise ValueError(
            "Interaction file contains duplicate (user_id, recipe_id) pairs"
        )
    return frame.sort_values(["user_id", "recipe_id"]).reset_index(drop=True)


def split_interactions_per_user(
    interactions: pd.DataFrame,
    seed: int,
    train_ratio: float = 0.60,
    valid_ratio: float = 0.20,
) -> dict[str, list[tuple[int, int]]]:
    """Randomly split each user's interactions into disjoint 6:2:2 train/valid/test sets."""
    user_counts = interactions.groupby("user_id").size()
    too_few = sorted(int(u) for u, cnt in user_counts.items() if cnt < 3)
    if too_few:
        raise ValueError(
            f"Each user requires at least 3 interactions for train/valid/test splitting; "
            f"users with < 3 interactions: {too_few}"
        )
    buckets: dict[str, list[tuple[int, int]]] = {"train": [], "valid": [], "test": []}
    for user_id, group in interactions.groupby("user_id", sort=True):
        rows = group[["user_id", "recipe_id"]].to_numpy(dtype=np.int64)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(user_id)]))
        rows = rows[rng.permutation(len(rows))]
        n_total = len(rows)
        n_train = max(1, int(np.floor(n_total * train_ratio)))
        n_valid = max(1, int(np.floor(n_total * valid_ratio)))
        if n_train + n_valid >= n_total:
            n_valid = max(1, n_total - n_train - 1)
            n_train = n_total - n_valid - 1
        for u, r in rows[:n_train]:
            buckets["train"].append((int(u), int(r)))
        for u, r in rows[n_train : n_train + n_valid]:
            buckets["valid"].append((int(u), int(r)))
        for u, r in rows[n_train + n_valid :]:
            buckets["test"].append((int(u), int(r)))
    return buckets


def load_recipe_embeddings(path: Path) -> torch.Tensor:
    frame = read_table(path, "entity_id")
    dim_cols = validate_vectors(frame)
    check_catalog(frame["entity_id"])
    frame = frame.sort_values("entity_id")
    values = frame[dim_cols].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Recipe embeddings contain non-finite values")
    return torch.from_numpy(values)


def build_user_history(rows: Iterable[tuple[int, int]]) -> dict[int, list[int]]:
    history: dict[int, list[int]] = {}
    for user_id, recipe_id in rows:
        history.setdefault(int(user_id), []).append(int(recipe_id))
    return history


def pad_history_ids(
    user_ids: Sequence[int] | torch.Tensor,
    train_history: Mapping[int, Sequence[int]],
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    users = [int(u) for u in user_ids]
    missing = [u for u in users if not train_history.get(u)]
    if missing:
        raise ValueError(f"Users missing training history: {missing}")
    max_len = max(len(train_history[u]) for u in users)
    ids = torch.zeros((len(users), max_len), dtype=torch.long, device=device)
    mask = torch.zeros((len(users), max_len), dtype=torch.bool, device=device)
    for row, user_id in enumerate(users):
        vals = torch.as_tensor(train_history[user_id], dtype=torch.long, device=device)
        ids[row, : len(vals)] = vals
        mask[row, : len(vals)] = True
    return ids, mask
