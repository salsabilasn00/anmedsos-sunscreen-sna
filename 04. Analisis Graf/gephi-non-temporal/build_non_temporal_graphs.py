import itertools
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = REPO_ROOT / "data" / "sunscreen_clauses_final_3polarity.csv"
OUT_DIR = BASE_DIR / "output"

POLARITIES = ["Negatif", "Netral", "Positif"]
POLARITY_SCORE = {"Negatif": -1, "Netral": 0, "Positif": 1}
LOUVAIN_SEED = 42


def parse_features(val) -> List[str]:
    if pd.isna(val) or not str(val).strip():
        return []
    return list(dict.fromkeys([f.strip() for f in str(val).split(";") if f.strip()]))


def build_and_export_graph(
    sub_df: pd.DataFrame,
    out_folder: Path,
    label: str,
    include_polarity_nodes: bool = True,
) -> Tuple[Dict, List[Dict], List[Dict], List[Dict]]:
    out_folder.mkdir(parents=True, exist_ok=True)
    feat_counts = Counter()
    feat_scores = defaultdict(list)
    feat_pol_counts = defaultdict(Counter)
    ff_edges = Counter()
    fp_edges = Counter()
    pol_totals = Counter()

    for feats, pol in zip(sub_df["feature_list"], sub_df["sentiment_polarity"]):
        score = POLARITY_SCORE[pol]
        for feat in feats:
            feat_counts[feat] += 1
            feat_scores[feat].append(score)
            feat_pol_counts[feat][pol] += 1
            fp_edges[(feat, pol)] += 1
            pol_totals[pol] += 1
        if len(feats) >= 2:
            for u, v in itertools.combinations(sorted(feats), 2):
                ff_edges[(u, v)] += 1

    graph = nx.Graph()
    for feat, cnt in feat_counts.items():
        dom_pol = feat_pol_counts[feat].most_common(1)[0][0]
        avg_sc = round(float(np.mean(feat_scores[feat])), 4)
        graph.add_node(
            feat,
            Label=feat,
            node_type="feature",
            mention_count=int(cnt),
            dominant_polarity=dom_pol,
            avg_polarity_score=avg_sc,
        )
    for (u, v), w in ff_edges.items():
        graph.add_edge(u, v, weight=int(w), distance=round(1.0 / w, 6))

    communities = (
        nx.community.louvain_communities(graph, weight="weight", seed=LOUVAIN_SEED)
        if graph.number_of_nodes() > 0
        else []
    )
    communities = sorted(communities, key=lambda c: (-len(c), sorted(c)[0]))
    comm_map = {m: cid for cid, members in enumerate(communities) for m in members}
    mod_q = float(nx.community.modularity(graph, communities, weight="weight")) if graph.number_of_edges() > 0 else 0.0

    w_deg = dict(graph.degree(weight="weight"))
    u_deg = nx.degree_centrality(graph) if graph.number_of_nodes() > 1 else {n: 0.0 for n in graph.nodes()}
    clo = nx.closeness_centrality(graph, distance="distance") if graph.number_of_nodes() > 1 else {n: 0.0 for n in graph.nodes()}
    bet = nx.betweenness_centrality(graph, weight="distance", normalized=True) if graph.number_of_nodes() > 2 else {n: 0.0 for n in graph.nodes()}

    if graph.number_of_edges() > 0:
        try:
            eig = nx.eigenvector_centrality(graph, weight="weight", max_iter=2000, tol=1e-6)
        except nx.PowerIterationFailedConvergence:
            eig = nx.eigenvector_centrality_numpy(graph, weight="weight")
    else:
        eig = {n: 0.0 for n in graph.nodes()}

    nodes_rows = [
        {
            "Id": n,
            "Label": n,
            "node_type": "feature",
            "community": comm_map[n],
            "mention_count": graph.nodes[n]["mention_count"],
            "weighted_degree": w_deg[n],
            "degree_centrality": round(u_deg[n], 6),
            "closeness_centrality": round(clo[n], 6),
            "betweenness_centrality": round(bet[n], 6),
            "eigenvector_centrality": round(eig[n], 6),
            "dominant_polarity": graph.nodes[n]["dominant_polarity"],
            "avg_polarity_score": graph.nodes[n]["avg_polarity_score"],
            "period": label,
        }
        for n in graph.nodes()
    ]
    edges_rows = [
        {
            "Source": u,
            "Target": v,
            "Type": "Undirected",
            "Weight": d["weight"],
            "distance": d["distance"],
            "period": label,
        }
        for u, v, d in graph.edges(data=True)
    ]
    pd.DataFrame(nodes_rows).to_csv(out_folder / "nodes_feature_only.csv", index=False)
    pd.DataFrame(edges_rows).to_csv(out_folder / "edges_feature_only.csv", index=False)

    comm_rows = []
    for cid, members in enumerate(communities):
        m_sorted = sorted(members, key=lambda x: -feat_counts[x])
        avg_cs = float(np.mean([graph.nodes[m]["avg_polarity_score"] for m in members]))
        comm_rows.append({
            "period": label,
            "community_id": cid,
            "size": len(members),
            "avg_polarity_score": round(avg_cs, 4),
            "top_features": "; ".join(m_sorted[:8]),
            "all_features": "; ".join(m_sorted),
        })

    affinity_rows = []
    if include_polarity_nodes:
        g_het = graph.copy()
        for p_node in POLARITIES:
            g_het.add_node(p_node, Label=p_node, node_type="sentiment", mention_count=int(pol_totals[p_node]))
        for u, v in graph.edges():
            g_het[u][v]["edge_type"] = "feature-feature"
        for (f, p_node), w in fp_edges.items():
            g_het.add_edge(f, p_node, weight=int(w), distance=round(1.0 / w, 6), edge_type="feature-sentiment")

        het_comms = sorted(
            nx.community.louvain_communities(g_het, weight="weight", seed=LOUVAIN_SEED),
            key=lambda c: (-len(c), sorted(c)[0]),
        )
        het_cmap = {m: cid for cid, members in enumerate(het_comms) for m in members}
        het_wdeg = dict(g_het.degree(weight="weight"))

        het_nodes = [
            {
                "Id": n,
                "Label": n,
                "node_type": attrs["node_type"],
                "community": het_cmap[n],
                "mention_count": attrs["mention_count"],
                "weighted_degree": het_wdeg[n],
                "dominant_polarity": attrs.get("dominant_polarity", n),
                "avg_polarity_score": attrs.get("avg_polarity_score", float(POLARITY_SCORE.get(n, 0.0))),
                "period": label,
            }
            for n, attrs in g_het.nodes(data=True)
        ]
        het_edges = [
            {
                "Source": u,
                "Target": v,
                "Type": "Undirected",
                "Weight": d["weight"],
                "edge_type": d.get("edge_type", "feature-feature"),
                "distance": d["distance"],
                "period": label,
            }
            for u, v, d in g_het.edges(data=True)
        ]
        pd.DataFrame(het_nodes).to_csv(out_folder / "nodes_with_3polarity.csv", index=False)
        pd.DataFrame(het_edges).to_csv(out_folder / "edges_with_3polarity.csv", index=False)

        total_fp = sum(fp_edges.values())
        for (f, p_node), w in fp_edges.items():
            p_fp = w / total_fp
            p_f = feat_counts[f] / total_fp
            p_p = pol_totals[p_node] / total_fp
            pmi = float(np.log2(p_fp / (p_f * p_p))) if (p_f > 0 and p_p > 0) else 0.0
            affinity_rows.append({
                "period": label,
                "feature": f,
                "polarity_node": p_node,
                "edge_weight": int(w),
                "feature_total_mentions": int(feat_counts[f]),
                "polarity_share_pct": round((w / feat_counts[f]) * 100.0, 2),
                "pmi": round(pmi, 4),
            })

    summary = {
        "period": label,
        "clauses_with_feature": len(sub_df),
        "feat_nodes": graph.number_of_nodes(),
        "feat_edges": graph.number_of_edges(),
        "density": round(nx.density(graph), 4) if graph.number_of_nodes() > 1 else 0.0,
        "louvain_communities": len(communities),
        "louvain_modularity_Q": round(mod_q, 4),
    }
    return summary, nodes_rows, comm_rows, affinity_rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_FILE)
    df["feature_list"] = df["extracted_features"].apply(parse_features)
    df_feat = df[df["feature_list"].map(len) > 0].copy()

    summaries = []
    subsets = [
        ("G_ALL", pd.Series(True, index=df_feat.index), True),
        ("G_POSITIF", df_feat["sentiment_polarity"] == "Positif", False),
        ("G_NEGATIF", df_feat["sentiment_polarity"] == "Negatif", False),
        ("G_NETRAL", df_feat["sentiment_polarity"] == "Netral", False),
    ]
    for label, mask, inc_pol in subsets:
        summary, n_rows, c_rows, a_rows = build_and_export_graph(
            df_feat[mask], OUT_DIR / label, label=label, include_polarity_nodes=inc_pol
        )
        summaries.append(summary)
        if label == "G_ALL":
            pd.DataFrame(n_rows).to_csv(OUT_DIR / "non_temporal_all_node_metrics.csv", index=False)
            pd.DataFrame(c_rows).to_csv(OUT_DIR / "non_temporal_all_communities.csv", index=False)
            pd.DataFrame(a_rows).to_csv(OUT_DIR / "non_temporal_3polarity_affinity.csv", index=False)

    pd.DataFrame(summaries).to_csv(OUT_DIR / "non_temporal_summary.csv", index=False)
    print("Selesai membangun seluruh graf non-temporal.")


if __name__ == "__main__":
    main()
