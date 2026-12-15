"""Dynamic per-epoch 1:1 uniform negative sampling (Section 3.5)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np


class DynamicNegativeSampler:
    """Sample one negative recipe uniformly per positive pair each epoch."""

    def __init__(
        self,
        num_recipes: int,
        known_positives: Mapping[int, Iterable[int]],
        seed: int,
    ) -> None:
        if num_recipes <= 0:
            raise ValueError("num_recipes must be positive")
        self.num_recipes = int(num_recipes)
        self.known_positives = {
            int(u): frozenset(map(int, items)) for u, items in known_positives.items()
        }
        self.seed = int(seed)
        self._allowed: dict[int, np.ndarray] = {}
        catalog = np.arange(self.num_recipes, dtype=np.int64)
        for user_id, positives in self.known_positives.items():
            allowed = catalog[~np.isin(catalog, list(positives))]
            if len(allowed) == 0:
                raise ValueError(f"No negative candidates remain for user {user_id}")
            self._allowed[user_id] = allowed

    def sample_epoch(
        self, positives: Sequence[tuple[int, int]], epoch: int
    ) -> list[tuple[int, int, int]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch)]))
        triples: list[tuple[int, int, int]] = []
        for user_id, pos_id in positives:
            allowed = self._allowed[int(user_id)]
            neg_id = int(allowed[rng.integers(len(allowed))])
            triples.append((int(user_id), int(pos_id), neg_id))
        return triples
