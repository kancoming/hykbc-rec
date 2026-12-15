"""Shared CSV contracts for the graph and recommendation stages."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd


def read_table(path, *ids):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source), [])
    if len(set(header)) != len(header):
        raise ValueError(f"Duplicate column names in {path}")
    table = pd.read_csv(
        path,
        dtype={key: str for key in ids},
        float_precision="round_trip",
        skip_blank_lines=False,
    )
    if table.empty:
        raise ValueError(f"No rows in {path}")
    for key in ids:
        if key not in table:
            raise ValueError(f"Missing {key} in {path}")
        # Parse IDs as text first, including values beyond float64's exact range.
        raw = table[key].str.strip()
        if not raw.str.fullmatch(r"[0-9]+", na=False).all():
            raise ValueError(f"{key} must contain only non-negative integer IDs")
        values = raw.map(int)
        if values.max() > np.iinfo(np.int64).max:
            raise ValueError(f"{key} exceeds int64")
        table[key] = values.astype(np.int64)
    return table


def check_catalog(ids):
    if not len(ids) or not np.array_equal(np.sort(ids), np.arange(len(ids))):
        raise ValueError("Recipe IDs must cover 0..M-1 exactly once")


def validate_vectors(frame):
    if frame.empty or frame["entity_id"].duplicated().any():
        raise ValueError("Expected a nonempty set of unique entity IDs")
    dims = [col for col in frame if col.startswith("dim_")]
    if not dims:
        raise ValueError("Missing dim_* feature columns")
    if not np.isfinite(frame[dims].to_numpy(dtype=np.float64)).all():
        raise ValueError("Non-finite embedding values")
    return dims


def select_recipes(frame, catalog):
    dims = validate_vectors(frame)
    ids = read_table(catalog, "recipe_id")["recipe_id"]
    check_catalog(ids)
    if not ids.isin(frame["entity_id"]).all():
        raise ValueError("Catalog entries missing from entity embeddings")
    return frame.set_index("entity_id").loc[sorted(ids), dims].reset_index()
