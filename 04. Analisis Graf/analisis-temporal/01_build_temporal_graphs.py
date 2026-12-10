from typing import List

import networkx as nx
import numpy as np
import pandas as pd

from config import (
    DATA_FILE,
    MIN_CLAUSES_PER_MONTH,
    MIN_MENTION_PMI,
    MONTH_LABELS,
    OUT_HETEROGENEOUS,
    OUT_PER_SENTIMENT,
    OUT_TEMPORAL,
    POLARITIES,
)
from graph_utils import (
    build_cooccurrence_graph,
    compute_centralities,
    compute_pmi_table,
    detect_communities,
    parse_features,
)


def load_featured_clauses() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df["feature_list"] = df["extracted_features"].apply(parse_features)
    return df[df["feature_list"].map(len) > 0].copy()


def build_homogeneous_monthly(df_feat: pd.DataFrame, periods: List[str]) -> None:
    summaries, all_nodes, all_comms, all_pmi = [], [], [], []

    for ym in periods:
        sub = df_feat[df_feat["year_month"] == ym]
        month_dir = OUT_TEMPORAL / ym
        month_dir.mkdir(parents=True, exist_ok=True)

        G_hom, meta = build_cooccurrence_graph(sub, include_sentiment_nodes=False)
        comm_map, comms, mod_q = detect_communities(G_hom)
        cent = compute_centralities(G_hom)

        node_rows = []
        for node, attrs in G_hom.nodes(data=True):
            node_rows.append({
                "Id": node,
                "Label": node,
                "node_type": attrs["node_type"],
                "community": comm_map[node],
                "mention_count": attrs["mention_count"],
                **cent[node],
                "dominant_polarity": attrs["dominant_polarity"],
                "avg_polarity_score": attrs["avg_polarity_score"],
                "period": ym,
            })

        edge_rows = [
            {
                "Source": u,
                "Target": v,
                "Type": "Undirected",
                "Weight": int(d["weight"]),
                "distance": round(d["distance"], 6),
                "period": ym,
            }
            for u, v, d in G_hom.edges(data=True)
        ]

        pd.DataFrame(node_rows).to_csv(month_dir / "nodes_feature_only.csv", index=False)
        pd.DataFrame(edge_rows).to_csv(month_dir / "edges_feature_only.csv", index=False)

        for cid, members in enumerate(comms):
            sorted_m = sorted(members, key=lambda m: -meta["feat_counts"][m])
            avg_pol = float(np.mean([G_hom.nodes[m]["avg_polarity_score"] for m in members]))
            all_comms.append({
                "period": ym,
                "community_id": cid,
                "size": len(members),
                "avg_polarity_score": round(avg_pol, 4),
                "top_features": "; ".join(sorted_m[:8]),
                "all_features": "; ".join(sorted_m),
            })

        summaries.append({
            "period": ym,
            "clauses_with_feature": len(sub),
            "feat_nodes": G_hom.number_of_nodes(),
            "feat_edges": G_hom.number_of_edges(),
            "density": round(nx.density(G_hom), 4) if G_hom.number_of_nodes() > 1 else 0.0,
            "louvain_communities": len(comms),
            "louvain_modularity_Q": round(mod_q, 4),
        })
        all_nodes.extend(node_rows)
        all_pmi.extend(compute_pmi_table(ym, meta["feat_counts"], meta["fs_edges"], meta["pol_totals"]))

    pd.DataFrame(summaries).to_csv(OUT_TEMPORAL / "temporal_graph_summary.csv", index=False)
    pd.DataFrame(all_nodes).to_csv(OUT_TEMPORAL / "temporal_node_metrics.csv", index=False)
    pd.DataFrame(all_comms).to_csv(OUT_TEMPORAL / "temporal_community_summary.csv", index=False)
    pd.DataFrame(all_pmi).to_csv(OUT_TEMPORAL / "temporal_3polarity_affinity.csv", index=False)


def build_per_sentiment_monthly(df_feat: pd.DataFrame, periods: List[str]) -> None:
    OUT_PER_SENTIMENT.mkdir(parents=True, exist_ok=True)
    summaries, all_nodes = [], []

    for sent in POLARITIES:
        sent_dir = OUT_PER_SENTIMENT / sent.upper()
        sent_dir.mkdir(parents=True, exist_ok=True)

        for ym in periods:
            sub = df_feat[(df_feat["year_month"] == ym) & (df_feat["sentiment_polarity"] == sent)]
            G_s, _ = build_cooccurrence_graph(sub, include_sentiment_nodes=False)
            comm_map, comms, mod_q = detect_communities(G_s)
            cent = compute_centralities(G_s)

            summaries.append({
                "sentiment": sent,
                "period": ym,
                "clauses_with_features": len(sub),
                "nodes": G_s.number_of_nodes(),
                "edges": G_s.number_of_edges(),
                "density": round(nx.density(G_s), 4) if G_s.number_of_nodes() > 1 else 0.0,
                "n_communities": len(comms),
                "modularity_q": round(mod_q, 4),
            })

            node_rows = []
            for node in sorted(G_s.nodes()):
                row = {
                    "Id": node,
                    "Label": node,
                    "node_type": "feature",
                    "mention_count": G_s.nodes[node]["mention_count"],
                    **cent[node],
                    "community": comm_map[node],
                }
                node_rows.append(row)
                all_nodes.append({"sentiment": sent, "period": ym, "node": node, **row})

            edge_rows = [
                {"Source": u, "Target": v, "Weight": int(d["weight"]), "edge_type": "feature-feature"}
                for u, v, d in G_s.edges(data=True)
            ]
            pd.DataFrame(node_rows).to_csv(sent_dir / f"nodes_{ym}.csv", index=False)
            pd.DataFrame(edge_rows).to_csv(sent_dir / f"edges_{ym}.csv", index=False)

    pd.DataFrame(summaries).to_csv(OUT_PER_SENTIMENT / "temporal_per_sentiment_graph_summary.csv", index=False)
    pd.DataFrame(all_nodes).to_csv(OUT_PER_SENTIMENT / "temporal_per_sentiment_node_metrics.csv", index=False)


def build_heterogeneous_monthly(df_feat: pd.DataFrame, periods: List[str]) -> None:
    OUT_HETEROGENEOUS.mkdir(parents=True, exist_ok=True)
    summaries, all_metrics, sent_comms = [], [], []

    for ym in periods:
        sub = df_feat[df_feat["year_month"] == ym]
        month_dir = OUT_TEMPORAL / ym
        month_dir.mkdir(parents=True, exist_ok=True)

        G_het, _ = build_cooccurrence_graph(sub, include_sentiment_nodes=True)
        comm_map, comms, mod_q = detect_communities(G_het)
        cent = compute_centralities(G_het)
        tot_w = sum(c["weighted_degree"] for c in cent.values())

        n_ff = sum(1 for _, _, d in G_het.edges(data=True) if d["edge_type"] == "feature-feature")
        n_fs = G_het.number_of_edges() - n_ff

        summaries.append({
            "period": ym,
            "nodes": G_het.number_of_nodes(),
            "edges_total": G_het.number_of_edges(),
            "edges_feature_feature": n_ff,
            "edges_feature_sentiment": n_fs,
            "density": round(nx.density(G_het), 4),
            "n_communities": len(comms),
            "modularity_q": round(mod_q, 4),
        })

        het_nodes = []
        for node, attrs in G_het.nodes(data=True):
            row = {
                "Id": node,
                "Label": node,
                "node_type": attrs["node_type"],
                "community": comm_map[node],
                "mention_count": attrs["mention_count"],
                **cent[node],
                "dominant_polarity": attrs["dominant_polarity"],
                "avg_polarity_score": attrs["avg_polarity_score"],
                "period": ym,
            }
            het_nodes.append(row)
            all_metrics.append({
                "period": ym,
                "node": node,
                "node_type": attrs["node_type"],
                "community": comm_map[node],
                "weighted_degree": cent[node]["weighted_degree"],
                "weighted_degree_share_pct": round(100.0 * cent[node]["weighted_degree"] / tot_w, 2) if tot_w else 0.0,
                "closeness_centrality": cent[node]["closeness_centrality"],
                "betweenness_centrality": cent[node]["betweenness_centrality"],
                "eigenvector_centrality": cent[node]["eigenvector_centrality"],
            })

        het_edges = [
            {
                "Source": u,
                "Target": v,
                "Type": "Undirected",
                "Weight": int(d["weight"]),
                "edge_type": d["edge_type"],
                "distance": round(d["distance"], 6),
                "period": ym,
            }
            for u, v, d in G_het.edges(data=True)
        ]

        pd.DataFrame(het_nodes).to_csv(month_dir / "nodes_with_3polarity.csv", index=False)
        pd.DataFrame(het_edges).to_csv(month_dir / "edges_with_3polarity.csv", index=False)

        for sent in POLARITIES:
            cid = comm_map[sent]
            members = [m for m in comms[cid] if m not in POLARITIES]
            members_by_wd = sorted(members, key=lambda m: -cent[m]["weighted_degree"])
            sent_comms.append({
                "period": ym,
                "sentiment_node": sent,
                "community_id": cid,
                "n_feature_members": len(members),
                "top_members_by_weighted_degree": "; ".join(members_by_wd[:8]),
            })

    met_df = pd.DataFrame(all_metrics)
    pd.DataFrame(summaries).to_csv(OUT_HETEROGENEOUS / "hetero_graph_summary.csv", index=False)
    met_df.to_csv(OUT_HETEROGENEOUS / "hetero_node_metrics.csv", index=False)
    met_df[met_df["node_type"] == "sentiment"].to_csv(OUT_HETEROGENEOUS / "hetero_sentiment_node_metrics.csv", index=False)
    pd.DataFrame(sent_comms).to_csv(OUT_HETEROGENEOUS / "hetero_sentiment_community.csv", index=False)

    aff = pd.read_csv(OUT_TEMPORAL / "temporal_3polarity_affinity.csv")
    aff_filtered = aff[aff["feature_total_mentions"] >= MIN_MENTION_PMI]
    top_pmi = (
        aff_filtered.sort_values("pmi", ascending=False)
        .groupby(["period", "polarity_node"])
        .head(5)
        .sort_values(["period", "polarity_node", "pmi"], ascending=[True, True, False])
    )
    top_pmi.to_csv(OUT_HETEROGENEOUS / "hetero_top_pmi_per_polarity.csv", index=False)


def main() -> None:
    df_feat = load_featured_clauses()
    month_counts = df_feat["year_month"].value_counts()
    valid_months = [m for m in MONTH_LABELS if month_counts.get(m, 0) >= MIN_CLAUSES_PER_MONTH]

    build_homogeneous_monthly(df_feat, valid_months)
    build_per_sentiment_monthly(df_feat, valid_months)
    build_heterogeneous_monthly(df_feat, valid_months)
    print(f"Selesai membangun jaringan temporal untuk {len(valid_months)} bulan: {valid_months[0]} s.d. {valid_months[-1]}")


if __name__ == "__main__":
    main()
