"""Ingredient entity alignment candidate retrieval via text-embedding-ada-002 (Section 3.2).

Encodes raw ingredient names and standard food names (from the China Food
Composition Table) using OpenAI's ``text-embedding-ada-002`` model and retrieves
candidate matches with cosine similarity >= 0.72 for human review.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ADA_MODEL = "text-embedding-ada-002"
DEFAULT_THRESHOLD = 0.72


def encode_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    if not texts or not all(x.strip() for x in texts):
        raise ValueError("Expected nonempty names")
    from openai import OpenAI

    client = OpenAI()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.embeddings.create(model=ADA_MODEL, input=batch)
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend(item.embedding for item in ordered)
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-12)
    return arr / norms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ingredients",
        type=Path,
        required=True,
        help="CSV with a 'name' column of raw ingredient names.",
    )
    parser.add_argument(
        "--standard-foods",
        type=Path,
        required=True,
        help="CSV with 'code' and 'standard_name' columns from the standard food table.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    with args.ingredients.open(encoding="utf-8-sig", newline="") as f:
        ingredients = [
            r["name"].strip() for r in csv.DictReader(f) if r["name"].strip()
        ]
    with args.standard_foods.open(encoding="utf-8-sig", newline="") as f:
        standards = [
            (r["code"].strip(), r["standard_name"].strip())
            for r in csv.DictReader(f)
            if r["standard_name"].strip()
        ]

    if not ingredients or not standards:
        parser.error("Both input tables must contain at least one nonblank name")
    ing_vecs = encode_texts(ingredients)
    std_vecs = encode_texts([name for _, name in standards])
    sim = np.clip(ing_vecs @ std_vecs.T, -1.0, 1.0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "ingredient",
                "rank",
                "standard_code",
                "standard_name",
                "cosine",
                "matched",
            ]
        )
        for ing_name, scores in zip(ingredients, sim):
            order = np.argsort(-scores, kind="stable")
            for rank, idx in enumerate(order, start=1):
                score = float(scores[idx])
                matched = int(score >= args.threshold)
                if rank > args.top_k and not matched:
                    break
                code, std_name = standards[idx]
                writer.writerow(
                    [ing_name, rank, code, std_name, f"{score:.6f}", matched]
                )

    print(
        f"Wrote candidate alignment table for {len(ingredients)} ingredients to {args.out}"
    )


if __name__ == "__main__":
    main()
