"""Train and evaluate Knowledge Graph embedding models (Section 3.4 & Section 4.2)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recipe_io import check_catalog, read_table, select_recipes, validate_vectors
import models
import optimizers.regularizers as regularizers
from datasets.kg_dataset import KGDataset
from optimizers.kg_optimizer import KGOptimizer


KGE_ROOT = Path(__file__).resolve().parent


MODEL_REGISTRY = {
    "TransE": "TransE",
    "RotatE": "RotatE",
    "ComplEx": "ComplEx",
    "3H-TH": "ThreeH_TH",
    "3H-TH-RH": "ThreeH_TH_RH",
}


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


def extract_entity_embeddings(model: torch.nn.Module) -> np.ndarray:
    return model.entity.weight.detach().cpu().numpy()


def avg_both(mr, mrr, hits):
    def mean(values):
        return (values["lhs"] + values["rhs"]) / 2

    return {"MR": mean(mr), "MRR": mean(mrr), "hits@[1,3,10]": mean(hits)}


def format_metrics(raw: dict) -> dict[str, float]:
    hits = raw["hits@[1,3,10]"]
    return {
        "MR": float(raw["MR"]),
        "MRR": float(raw["MRR"]),
        "Hits@1": float(hits[0]),
        "Hits@3": float(hits[1]),
        "Hits@10": float(hits[2]),
    }


def export_embeddings(
    entity_vectors: np.ndarray,
    output_dir: Path,
    recipe_catalog: Path | None = None,
) -> None:
    columns = [f"dim_{i}" for i in range(entity_vectors.shape[1])]
    entities = pd.DataFrame(entity_vectors, columns=columns)
    entities.insert(0, "entity_id", np.arange(len(entities)))
    recipes = None
    if recipe_catalog is not None:
        recipes = select_recipes(entities, recipe_catalog)
    else:
        validate_vectors(entities)
    entities.to_csv(output_dir / "entity_embeddings.csv", index=False)
    if recipes is not None:
        recipes.to_csv(output_dir / "recipe_embeddings.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=KGE_ROOT.parent / "data" / "kg",
        help="Directory containing train.txt, valid.txt, test.txt (or pickle splits).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=list(MODEL_REGISTRY.keys()),
        default="3H-TH-RH",
    )
    parser.add_argument(
        "--curvature",
        choices=("shared", "relation"),
        default="shared",
        help="Shared scalar curvature (default) or relation-specific curvature.",
    )
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--neg-sample-size", type=int, default=200)
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--valid-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--recipe-catalog",
        type=Path,
        default=None,
        help="Optional recipe_catalog.csv to also export recipe_embeddings.csv.",
    )
    parser.add_argument(
        "--per-relation",
        action="store_true",
        help="Also compute per-relation test link prediction metrics.",
    )
    args = parser.parse_args()

    if (
        min(
            args.batch_size, args.rank, args.max_epochs, args.valid_every, args.patience
        )
        < 1
        or args.neg_sample_size < 0
    ):
        parser.error("Expected positive counts and a non-negative number of negatives")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use a new or empty output directory for each KGE run")
    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    dataset = KGDataset(args.data_dir, debug=False)
    sizes = dataset.get_shape()
    if args.recipe_catalog is not None:
        ids = read_table(args.recipe_catalog, "recipe_id")["recipe_id"]
        check_catalog(ids)
        if len(ids) > sizes[0]:
            raise ValueError("Recipe catalog exceeds graph size")
        mapping = args.data_dir / "entities.csv"
        if mapping.exists():
            entities = read_table(mapping, "ID")
            if not np.array_equal(np.sort(entities["ID"]), np.arange(sizes[0])):
                raise ValueError("Entity table does not match graph IDs")
            recipes = entities["Entity"].str.startswith("Recipe::", na=False)
            if recipes.any() and set(entities.loc[recipes, "ID"]) != set(ids):
                raise ValueError("Catalog differs from Recipe:: entity IDs")
    model_args = SimpleNamespace(
        sizes=sizes,
        rank=args.rank,
        dropout=0.0,
        gamma=0.0,
        dtype="double",
        bias="learn",
        init_size=1e-3,
        multi_c=(args.curvature == "relation"),
    )
    model_cls = getattr(models, MODEL_REGISTRY[args.model])
    model = model_cls(model_args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    regularizer = regularizers.N3(0.0)
    optim_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adagrad(optim_params, lr=args.learning_rate)
    kg_optimizer = KGOptimizer(
        model,
        regularizer,
        optimizer,
        args.batch_size,
        args.neg_sample_size,
        False,
        verbose=False,
    )

    train_examples = dataset.get_examples("train").to(device)
    valid_examples = dataset.get_examples("valid").to(device)
    test_examples = dataset.get_examples("test").to(device)
    valid_filters = dataset.get_filters("valid")
    test_filters = dataset.get_filters("test")

    best_mrr = -1.0
    best_epoch = 0
    best_state = None
    stale_checks = 0

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_loss = float(kg_optimizer.epoch(train_examples))
        if epoch % args.valid_every == 0 or epoch == args.max_epochs:
            model.eval()
            with torch.no_grad():
                valid_metrics = avg_both(
                    *model.compute_metrics(valid_examples, valid_filters)
                )
            valid_mrr = float(valid_metrics["MRR"])
            if not np.isfinite(valid_mrr):
                raise FloatingPointError("Non-finite validation MRR")
            print(
                f"Epoch {epoch:03d} | loss={train_loss:.4f} | "
                f"valid MRR={valid_mrr:.4f} H@10={valid_metrics['hits@[1,3,10]'][2]:.4f}"
            )
            if valid_mrr > best_mrr:
                best_mrr = valid_mrr
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale_checks = 0
            else:
                stale_checks += 1
                if stale_checks >= args.patience:
                    break

    if best_state is None:
        raise RuntimeError("No validated KGE state")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        valid_best = format_metrics(
            avg_both(*model.compute_metrics(valid_examples, valid_filters))
        )
        test_best = format_metrics(
            avg_both(*model.compute_metrics(test_examples, test_filters))
        )

    per_relation_results = {}
    if args.per_relation:
        n_base_relations = sizes[1] // 2
        with torch.no_grad():
            for rel_id in range(n_base_relations):
                rel_examples = dataset.get_examples("test", rel_idx=rel_id).to(device)
                if len(rel_examples) == 0:
                    continue
                per_relation_results[str(rel_id)] = format_metrics(
                    avg_both(*model.compute_metrics(rel_examples, test_filters))
                )

    summary = {
        "model": args.model,
        "curvature": args.curvature,
        "rank": args.rank,
        "num_parameters": n_params,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "valid_metrics": valid_best,
        "test_metrics": test_best,
    }
    if per_relation_results:
        summary["per_relation_test_metrics"] = per_relation_results

    payload = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    parent = args.output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp)
        export_embeddings(extract_entity_embeddings(model), stage, args.recipe_catalog)
        (stage / "metrics.json").write_text(payload + "\n", encoding="utf-8")
        stage.rename(args.output_dir)
    print(payload)


if __name__ == "__main__":
    main()
