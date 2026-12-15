"""Knowledge Graph dataset loader supporting plain-text splits and pickle splits."""

from __future__ import annotations

import collections
import pickle as pkl
from pathlib import Path

import numpy as np
import torch


class _SplitReader(pkl.Unpickler):
    """Read trusted NumPy split files across the NumPy 1.x/2.x module rename."""

    def find_class(self, module, name):
        if np.__version__.startswith("1.") and module.startswith("numpy._core."):
            module = module.replace("numpy._core.", "numpy.core.", 1)
        return super().find_class(module, name)


def _load_txt_triples(path: Path) -> np.ndarray:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 3:
                raise ValueError(
                    f"Expected 3 integer columns per line in {path}: {line!r}"
                )
            rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
    arr = np.asarray(rows, dtype=np.int64)
    if arr.size == 0:
        raise ValueError(f"No triples found in {path}")
    if (arr < 0).any():
        raise ValueError(f"Negative entity or relation IDs found in {path}")
    return arr


def _build_filters(
    splits: dict[str, np.ndarray],
    split_names: tuple[str, ...],
    n_base_relations: int,
) -> dict[str, dict]:
    """Build filtered-ranking lookup tables over the specified splits."""
    to_skip: dict[str, dict[tuple[int, int], set[int]]] = {
        "lhs": collections.defaultdict(set),
        "rhs": collections.defaultdict(set),
    }
    for split in split_names:
        for h, r, t in splits[split]:
            h_i, r_i, t_i = int(h), int(r), int(t)
            to_skip["rhs"][(h_i, r_i)].add(t_i)
            to_skip["lhs"][(t_i, r_i + n_base_relations)].add(h_i)
    return {
        side: {key: sorted(vals) for key, vals in mapping.items()}
        for side, mapping in to_skip.items()
    }


class KGDataset:
    """Knowledge Graph dataset with inverse-relation augmentation for training."""

    def __init__(self, data_path: str | Path, debug: bool = False) -> None:
        self.data_path = Path(data_path)
        self.debug = debug
        self.data: dict[str, np.ndarray] = {}

        names = ("train", "valid", "test")
        text = (self.data_path / "train.txt").exists()
        seen = set()
        for split in names:
            if text:
                arr = _load_txt_triples(self.data_path / f"{split}.txt")
            else:
                path = self.data_path / f"{split}.pickle"
                with path.open("rb") as stream:
                    arr = np.asarray(_SplitReader(stream).load())
                if (
                    arr.ndim != 2
                    or arr.shape[1] != 3
                    or not len(arr)
                    or arr.dtype.kind not in "iu"
                    or arr.min() < 0
                    or int(arr.max()) > np.iinfo(np.int64).max
                ):
                    raise ValueError(f"Invalid integer triples in {path}")
                arr = arr.astype(np.int64)
            triples = set(map(tuple, arr))
            if len(triples) != len(arr) or not seen.isdisjoint(triples):
                raise ValueError(f"Duplicate triple within or across splits at {split}")
            seen.update(triples)
            self.data[split] = arr
        all_rows = np.vstack(list(self.data.values()))
        self.n_entities = int(all_rows[:, [0, 2]].max()) + 1
        base = int(all_rows[:, 1].max()) + 1
        self.n_predicates = 2 * base
        self.valid_filters = _build_filters(self.data, names[:2], base)
        self.test_filters = _build_filters(self.data, names, base)
        # Always rank with reconstructed filters. Reject stale caches if supplied.
        cache = self.data_path / "to_skip.pickle"
        if not text and cache.exists():
            with cache.open("rb") as stream:
                saved = _SplitReader(stream).load()
            if saved != self.test_filters:
                raise ValueError("to_skip.pickle disagrees with the KG splits")

    def get_examples(self, split: str, rel_idx: int = -1) -> torch.LongTensor:
        """Return KG triples for a split, adding inverse relations for training."""
        examples = self.data[split]
        if split == "train":
            inverse = np.copy(examples)
            inverse[:, 0], inverse[:, 2] = examples[:, 2], examples[:, 0]
            inverse[:, 1] += self.n_predicates // 2
            examples = np.vstack((examples, inverse))
        if rel_idx >= 0:
            examples = examples[examples[:, 1] == rel_idx]
        if self.debug:
            examples = examples[:1000]
        return torch.from_numpy(examples.astype("int64"))

    def get_filters(self, split: str = "test") -> dict[str, dict]:
        """Return filter dict for filtered link prediction evaluation.

        Uses train+valid triples for ``split="valid"`` (preventing test leakage
        during early stopping) and all known triples for ``split="test"``.
        """
        if split == "valid":
            return self.valid_filters
        if split == "test":
            return self.test_filters
        raise ValueError(f"Unsupported filter split: {split!r}")

    def get_shape(self) -> tuple[int, int, int]:
        """Return (num_entities, num_relations_with_inverses, num_entities)."""
        return self.n_entities, self.n_predicates, self.n_entities
