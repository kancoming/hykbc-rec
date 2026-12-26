# ELDER-RECIPE

3H-TH-RH learns recipe representations on a knowledge graph. HyKBC-Rec combines these frozen vectors with each user's training history to rank recipes.

## Setup

Run from the extracted project directory. The CPU workflow was tested with Python 3.11 and PyTorch 2.5.1.

```bash
python -m pip install -r requirements.txt
```

## Bundled sample subset (`data_sample/`)

To support end-to-end reproducibility without redistributing the full third-party recipe collection, this package includes a linked, anonymized real sample subset under `data_sample/`. It is constructed by selecting 10 real contributors (12–14 interactions each), extracting their associated recipes, linked entities, and triples across all 6 entity types and 5 relations, densely remapping all IDs from zero, and splitting triples 80/10/10 with 100% entity and relation coverage in `train.txt`.

| Statistic | Full dataset (paper) | Bundled sample (`data_sample/`) |
| --- | ---: | ---: |
| KG entities | 2,135 | 455 (124 recipes, 292 ingredients, 16 flavors, 13 methods, 6 times, 4 difficulties) |
| KG relations | 5 | 5 |
| KG triples (train / valid / test) | 11,347 (9,075 / 1,132 / 1,140) | 1,394 (1,116 / 139 / 139) |
| Contributors (anonymized users) | 55 | 10 |
| Candidate recipes | 972 | 124 |
| Contributor–recipe interactions | 992 | 125 |

> Metrics computed on `data_sample/` verify pipeline functionality and reproducibility only; they are not directly comparable to the full-dataset results reported in the paper.

## Input file format

You may run directly on `data_sample/` or supply your own data using the same contract. Use nonnegative integer IDs and a common recipe ID space across all files.

| Path | Required format |
| --- | --- |
| `<data>/kg/{train,valid,test}.txt` | Three nonempty, disjoint files of unique triples. Each line contains whitespace-separated head, relation and tail IDs without a header. Use dense, zero-based entity and relation IDs. |
| `<data>/recipe_catalog.csv` | One `recipe_id` per recipe. Recipes occupy graph entity IDs 0 through M−1. Other entities follow them. |
| `<data>/interactions.csv` | Unique `user_id,recipe_id` pairs. Each user needs at least three recipes and at least one candidate outside their training history. Use dense user IDs starting at zero. |

When `train.txt` is absent, the loader reads `train.pickle`, `valid.pickle` and `test.pickle` as integer arrays with three columns. Only use trusted pickle files. Filters are built from the splits. An optional `to_skip.pickle` must match the full filter table.

## Train and evaluate

Use a separate output directory for each run. Add `--max-epochs 1` to each command for a quick setup check.

```bash
python kge/train.py --data-dir data_sample/kg --model 3H-TH-RH --rank 32 \
  --recipe-catalog data_sample/recipe_catalog.csv --output-dir runs/kge \
  --seed 2024 --device cpu

python recommendation/train.py --interactions data_sample/interactions.csv \
  --recipe-embeddings runs/kge/recipe_embeddings.csv --output-dir runs/rec \
  --seed 2024 --device cpu
```

Each stage writes `metrics.json`. The first stage also writes `entity_embeddings.csv` and `recipe_embeddings.csv` with columns `entity_id,dim_0,dim_1,...`. To extract a catalog from an existing entity CSV, use `python kge/export_recipe_embeddings.py --entity-embeddings runs/kge/entity_embeddings.csv --recipe-catalog data_sample/recipe_catalog.csv --out runs/recipes.csv`.

- **Link prediction.** KGE uses float64, shared learned curvature and 200 sampled tails by default. Set `--curvature relation` for relation-specific curvature or `--neg-sample-size 0` for full softmax. Validation filters use train and validation triples. Test filters use all splits. Ties receive the last tied rank. Parameter counts cover registered trainable scalars.
- **Models.** The default applies quaternion rotation, Möbius translation and Householder reflection in order. Quaternion ranks must be multiples of four. A zero rotation block acts as the identity. Alternatives are `3H-TH`, `TransE`, `ComplEx` and `RotatE`. The latter uses unit complex rotation with inner-product scoring and entity biases.
- **Recommendation.** The per-user split targets 60/20/20. Sampling excludes training positives. The model aggregates the full training history, including the current positive during training. Validation and test rank the catalog after masking training positives. Metrics are macro-averaged at 10.

## Optional tools

- Install `networkx>=3` for `python analysis/network_topology.py --kg-dir data_sample/kg`. Supply `entities.csv` with `Entity,ID`, `relations.csv` with `Relation,ID` and `all.txt` with integer triples. Use `Recipe::` to identify typed recipe names.
- Install `openai>=1` and set `OPENAI_API_KEY` for `python preprocessing/ingredient_alignment.py --ingredients ingredients.csv --standard-foods foods.csv --out candidates.csv`. This optional command sends names to the embedding service. The input columns are `name` and `code,standard_name`, respectively. Review candidate matches before merging. The optional ingredient alignment procedure requires user-provided input files (`ingredients.csv` and `foods.csv`), which are not included in the sample dataset. This preprocessing step is not required for running the knowledge graph embedding and recommendation experiments on the provided sample dataset.

## Method credits

The hyperbolic formulation builds on [Chami et al. (2020)](https://aclanthology.org/2020.acl-main.617/) and [Zhu and Shimodaira (2024)](https://aclanthology.org/2024.eacl-long.90/). Other methods include TransE (Bordes et al., 2013), ComplEx (Trouillon et al., 2016), RotatE (Sun et al., 2019), N3 (Lacroix et al., 2018) and BPR (Rendle et al., 2009). External dependencies are installed separately under their respective licenses.
