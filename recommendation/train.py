"""Train and evaluate HyKBC-Rec on ELDER-RECIPE (Section 3.5 & Section 4.3)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recommendation.data import (
    build_user_history,
    load_interactions,
    load_recipe_embeddings,
    pad_history_ids,
    split_interactions_per_user,
)
from recommendation.metrics import macro_average, metrics_for_user
from recommendation.model import BPRLoss, HyKBCRec
from recommendation.sampling import DynamicNegativeSampler


ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate(
    model: HyKBCRec,
    eval_by_user: dict[int, list[int]],
    train_history: dict[int, list[int]],
    device: torch.device,
    k_values: tuple[int, ...] = (10,),
) -> dict[str, float]:
    model.eval()
    user_ids = sorted(eval_by_user.keys())
    user_tensor = torch.tensor(user_ids, dtype=torch.long, device=device)
    hist_ids, hist_mask = pad_history_ids(user_ids, train_history, device=device)
    scores = model.score_all(user_tensor, hist_ids, hist_mask).cpu().numpy()

    if not np.isfinite(scores).all():
        raise FloatingPointError(
            "Non-finite recommendation scores before history masking"
        )

    rows = []
    for row_idx, user_id in enumerate(user_ids):
        user_scores = scores[row_idx].copy()
        for seen_recipe in train_history[user_id]:
            user_scores[seen_recipe] = -np.inf
        ranked = np.argsort(-user_scores, kind="mergesort")
        rows.append(metrics_for_user(ranked, eval_by_user[user_id], k_values=k_values))
    return macro_average(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interactions",
        type=Path,
        default=ROOT / "data" / "recommendation" / "interactions.csv",
    )
    parser.add_argument("--recipe-embeddings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--aggregator",
        choices=("attention", "mean", "simple_weighted_sum"),
        default="attention",
    )
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--l2-weight", type=float, default=1e-7)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if min(args.batch_size, args.max_epochs, args.patience) < 1:
        parser.error("Batch size, epochs and patience must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use a new or empty output directory for each run")
    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    interactions = load_interactions(args.interactions)
    recipe_embeddings = load_recipe_embeddings(args.recipe_embeddings)
    num_users = int(interactions["user_id"].max()) + 1
    num_recipes, dim = recipe_embeddings.shape

    out_of_range = interactions[
        (interactions["recipe_id"] < 0) | (interactions["recipe_id"] >= num_recipes)
    ]["recipe_id"].unique()
    if len(out_of_range) > 0:
        raise ValueError(
            f"Interactions contain recipe_id values outside embedding catalog [0, {num_recipes - 1}]: "
            f"{sorted(map(int, out_of_range))[:10]}"
        )

    splits = split_interactions_per_user(interactions, seed=args.seed)
    train_pairs = splits["train"]
    train_history = build_user_history(train_pairs)
    valid_by_user = build_user_history(splits["valid"])
    test_by_user = build_user_history(splits["test"])

    model = HyKBCRec(
        num_users=num_users,
        recipe_embeddings=recipe_embeddings,
        dim=dim,
        num_heads=args.num_heads,
        aggregator=args.aggregator,
        freeze_recipe_embeddings=True,
    ).to(device)
    criterion = BPRLoss(l2_weight=args.l2_weight)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    sampler = DynamicNegativeSampler(
        num_recipes=num_recipes,
        known_positives=train_history,
        seed=args.seed,
    )

    best_key = (-1.0, -1.0)
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        triples = sampler.sample_epoch(train_pairs, epoch=epoch)
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch, 1]))
        order = rng.permutation(len(triples))

        for start in range(0, len(order), args.batch_size):
            batch = [triples[i] for i in order[start : start + args.batch_size]]
            users = torch.tensor(
                [u for u, _, _ in batch], dtype=torch.long, device=device
            )
            pos = torch.tensor(
                [p for _, p, _ in batch], dtype=torch.long, device=device
            )
            neg = torch.tensor(
                [n for _, _, n in batch], dtype=torch.long, device=device
            )
            hist_ids, hist_mask = pad_history_ids(
                [u for u, _, _ in batch], train_history, device=device
            )

            optimizer.zero_grad()
            pos_scores, _ = model(users, hist_ids, hist_mask, pos)
            neg_scores, _ = model(users, hist_ids, hist_mask, neg)
            if not (
                torch.isfinite(pos_scores).all() and torch.isfinite(neg_scores).all()
            ):
                raise FloatingPointError("Non-finite recommendation training scores")
            loss = criterion(pos_scores, neg_scores, model.parameters())
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite recommendation training loss")
            loss.backward()
            optimizer.step()

        valid_metrics = evaluate(model, valid_by_user, train_history, device)
        key = (valid_metrics["NDCG@10"], valid_metrics["Recall@10"])
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    model.load_state_dict(best_state)
    valid_best = evaluate(model, valid_by_user, train_history, device)
    test_best = evaluate(model, test_by_user, train_history, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "aggregator": args.aggregator,
        "dim": dim,
        "num_heads": args.num_heads if args.aggregator == "attention" else 0,
        "l2_weight": args.l2_weight,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "valid_metrics": valid_best,
        "test_metrics": test_best,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
