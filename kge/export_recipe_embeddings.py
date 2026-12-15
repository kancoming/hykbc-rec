"""Select catalog rows from a KGE entity embedding export."""

import argparse
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recipe_io import read_table, select_recipes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity-embeddings", type=Path, required=True)
    parser.add_argument("--recipe-catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = read_table(args.entity_embeddings, "entity_id")
    selected = select_recipes(frame, args.recipe_catalog)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        selected.to_csv(path, index=False)
        path.replace(args.out)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
