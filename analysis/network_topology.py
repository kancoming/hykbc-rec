"""Complex network topology analysis of a knowledge graph.

Computes entity/relation counts, Louvain communities and modularity (Section 4.1.1),
degree assortativity and mean average nearest-neighbor degree (Section 4.1.2), and
K-shell core decomposition (Section 4.1.3).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_kg(kg_dir: Path):
    with (kg_dir / "entities.csv").open(encoding="utf-8-sig", newline="") as f:
        entities = {int(r["ID"]): r["Entity"] for r in csv.DictReader(f)}
    with (kg_dir / "relations.csv").open(encoding="utf-8-sig", newline="") as f:
        relations = {int(r["ID"]): r["Relation"] for r in csv.DictReader(f)}
    triples = [
        tuple(map(int, line.split()))
        for line in (kg_dir / "all.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not triples:
        raise ValueError("No graph triples")
    for h, r, t in triples:
        if h not in entities or t not in entities or r not in relations:
            raise ValueError(f"Undeclared entity or relation in triple {(h, r, t)}")
    return entities, relations, triples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kg-dir", type=Path, default=ROOT / "data" / "kg")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    entities, relations, triples = load_kg(args.kg_dir)
    entity_types = Counter(
        name.split("::", 1)[0] if "::" in name else "Entity"
        for name in entities.values()
    )
    relation_counts = Counter(relations[r] for _, r, _ in triples)

    graph = nx.Graph()
    graph.add_nodes_from(entities.keys())
    graph.add_edges_from((h, t) for h, _, t in triples)

    lcc_nodes = max(nx.connected_components(graph), key=len)
    lcc = graph.subgraph(lcc_nodes).copy()

    communities = nx.community.louvain_communities(lcc, seed=args.seed)
    modularity = nx.community.modularity(lcc, communities)
    assortativity = nx.degree_assortativity_coefficient(lcc)
    knn_values = list(nx.average_neighbor_degree(lcc).values())
    core_numbers = nx.core_number(lcc)
    core_hist = Counter(core_numbers.values())
    max_shell = max(core_hist.keys())

    report = {
        "num_entities": len(entities),
        "entity_counts_by_type": dict(entity_types),
        "num_triples": len(triples),
        "triple_counts_by_relation": dict(relation_counts),
        "largest_connected_component_nodes": lcc.number_of_nodes(),
        "largest_connected_component_edges": lcc.number_of_edges(),
        "louvain_num_communities": len(communities),
        "louvain_modularity": round(float(modularity), 4),
        "degree_assortativity": round(float(assortativity), 4),
        "avg_neighbor_degree_mean": round(float(np.mean(knn_values)), 4),
        "max_k_shell": int(max_shell),
        "max_k_shell_node_count": int(core_hist[max_shell]),
        "k_shell_distribution": {str(k): int(v) for k, v in sorted(core_hist.items())},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
