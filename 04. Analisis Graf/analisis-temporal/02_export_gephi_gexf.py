from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from config import COMM_PALETTE_RGB, MONTHS, OUT_PER_SENTIMENT, OUT_TEMPORAL, POLARITIES, SENTIMENT_RGB
from graph_utils import _scale_node_size, export_dynamic_gexf, export_static_gexf

FULL_NODE_ATTRS = [
    ("n1", "mention_count", "integer"),
    ("n2", "weighted_degree", "double"),
    ("n3", "degree_centrality", "double"),
    ("n4", "closeness_centrality", "double"),
    ("n5", "betweenness_centrality", "double"),
    ("n6", "eigenvector_centrality", "double"),
    ("n7", "community", "string"),
    ("n8", "dominant_polarity", "string"),
    ("n9", "avg_polarity_score", "double"),
]

SENTIMENT_NODE_ATTRS = FULL_NODE_ATTRS[:7]


def export_series(
    month_sources: List[Tuple[str, str, str, Path, Path, Path]],
    attr_specs: List[Tuple[str, str, str]],
    dynamic_out: Path,
) -> None:
    node_spells: Dict = {}
    edge_spells: Dict = {}
    node_types: Dict = {}
    edge_types: Dict = {}
    ref_viz: Dict = {}

    for ym, start_d, end_d, nodes_csv, edges_csv, static_gexf in month_sources:
        ndf = pd.read_csv(nodes_csv)
        edf = pd.read_csv(edges_csv)
        export_static_gexf(ndf, edf, attr_specs, static_gexf)

        w_vals = ndf["weighted_degree"].astype(float).tolist() if len(ndf) else [0.0]
        w_min, w_max = min(w_vals), max(w_vals)

        for _, row in ndf.iterrows():
            nid = str(row["Id"])
            node_types[nid] = str(row.get("node_type", "feature"))
            node_spells.setdefault(nid, []).append((start_d, end_d, row.to_dict()))

            cid = int(row["community"]) if str(row.get("community", "0")).isdigit() else 0
            viz = {
                "rgb": SENTIMENT_RGB.get(nid, COMM_PALETTE_RGB[cid % len(COMM_PALETTE_RGB)]),
                "size": _scale_node_size(float(row.get("weighted_degree", 0.0)), w_min, w_max),
            }
            if ym == "2026-09":
                ref_viz[nid] = viz
            else:
                ref_viz.setdefault(nid, viz)

        for _, row in edf.iterrows():
            u, v = sorted([str(row["Source"]), str(row["Target"])])
            edge_types[(u, v)] = str(row.get("edge_type", "feature-feature"))
            edge_spells.setdefault((u, v), []).append((start_d, end_d, float(row["Weight"])))

    export_dynamic_gexf(node_spells, edge_spells, node_types, edge_types, ref_viz, attr_specs, dynamic_out)
    print(f"Tersimpan: {dynamic_out.name} ({len(node_spells)} node, {len(edge_spells)} edge dinamis)")


def main() -> None:
    # Homogeneous (feature_only)
    hom_sources = [
        (
            ym, s_d, e_d,
            OUT_TEMPORAL / ym / "nodes_feature_only.csv",
            OUT_TEMPORAL / ym / "edges_feature_only.csv",
            OUT_TEMPORAL / ym / "graph_feature_only.gexf",
        )
        for ym, s_d, e_d in MONTHS
    ]
    export_series(hom_sources, FULL_NODE_ATTRS, OUT_TEMPORAL / "temporal_dynamic_feature_only.gexf")

    # Heterogeneous (feature + 3 sentiment nodes)
    het_sources = [
        (
            ym, s_d, e_d,
            OUT_TEMPORAL / ym / "nodes_with_3polarity.csv",
            OUT_TEMPORAL / ym / "edges_with_3polarity.csv",
            OUT_TEMPORAL / ym / "graph_with_3polarity.gexf",
        )
        for ym, s_d, e_d in MONTHS
    ]
    export_series(het_sources, FULL_NODE_ATTRS, OUT_TEMPORAL / "temporal_dynamic_with_3polarity.gexf")

    # Homogeneous per sentimen (G+, G0, G-)
    for sent in POLARITIES:
        tag = sent.upper()
        s_dir = OUT_PER_SENTIMENT / tag
        sent_sources = [
            (ym, s_d, e_d, s_dir / f"nodes_{ym}.csv", s_dir / f"edges_{ym}.csv", s_dir / f"{ym}.gexf")
            for ym, s_d, e_d in MONTHS
        ]
        export_series(sent_sources, SENTIMENT_NODE_ATTRS, OUT_PER_SENTIMENT / f"temporal_dynamic_{tag}.gexf")


if __name__ == "__main__":
    main()
