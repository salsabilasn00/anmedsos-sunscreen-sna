import itertools
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
from xml.dom import minidom

import networkx as nx
import numpy as np
import pandas as pd

from config import COMM_PALETTE_RGB, LOUVAIN_SEED, POLARITIES, POLARITY_SCORE, SENTIMENT_RGB

GEXF_NS = "http://gexf.net/1.3"
VIZ_NS = "http://gexf.net/1.3/viz"
ET.register_namespace("", GEXF_NS)
ET.register_namespace("viz", VIZ_NS)


def parse_features(raw_value) -> List[str]:
    if pd.isna(raw_value) or not str(raw_value).strip():
        return []
    items = [part.strip() for part in str(raw_value).split(";") if part.strip()]
    return sorted(set(items))


def build_cooccurrence_graph(sub_df: pd.DataFrame, include_sentiment_nodes: bool = False) -> Tuple[nx.Graph, Dict]:
    feat_counts = Counter()
    feat_scores = defaultdict(list)
    feat_pol_counts = defaultdict(Counter)
    ff_edges = Counter()
    fs_edges = Counter()
    pol_totals = Counter()

    for feats, pol in zip(sub_df["feature_list"], sub_df["sentiment_polarity"]):
        if not feats:
            continue
        score = POLARITY_SCORE[pol]
        for feat in feats:
            feat_counts[feat] += 1
            feat_scores[feat].append(score)
            feat_pol_counts[feat][pol] += 1
            fs_edges[(feat, pol)] += 1
            pol_totals[pol] += 1
        if len(feats) >= 2:
            for u, v in itertools.combinations(feats, 2):
                ff_edges[(u, v)] += 1

    graph = nx.Graph()
    for feat, count in feat_counts.items():
        dom_pol = feat_pol_counts[feat].most_common(1)[0][0]
        avg_score = round(float(np.mean(feat_scores[feat])), 4)
        graph.add_node(
            feat,
            node_type="feature",
            mention_count=int(count),
            dominant_polarity=dom_pol,
            avg_polarity_score=avg_score,
        )

    for (u, v), weight in ff_edges.items():
        graph.add_edge(u, v, weight=float(weight), distance=1.0 / weight, edge_type="feature-feature")

    if include_sentiment_nodes:
        for pol in POLARITIES:
            graph.add_node(
                pol,
                node_type="sentiment",
                mention_count=int(pol_totals[pol]),
                dominant_polarity=pol,
                avg_polarity_score=float(POLARITY_SCORE[pol]),
            )
        for (feat, pol), weight in fs_edges.items():
            graph.add_edge(feat, pol, weight=float(weight), distance=1.0 / weight, edge_type="feature-sentiment")

    meta = {
        "feat_counts": feat_counts,
        "fs_edges": fs_edges,
        "pol_totals": pol_totals,
    }
    return graph, meta


def detect_communities(graph: nx.Graph, seed: int = LOUVAIN_SEED) -> Tuple[Dict[str, int], List[set], float]:
    if graph.number_of_nodes() == 0:
        return {}, [], 0.0
    if graph.number_of_edges() == 0:
        comms = [{n} for n in sorted(graph.nodes())]
        return {n: i for i, n in enumerate(sorted(graph.nodes()))}, comms, 0.0

    raw_comms = nx.community.louvain_communities(graph, weight="weight", seed=seed)
    comms = sorted(raw_comms, key=lambda c: (-len(c), sorted(c)[0]))
    comm_map = {node: cid for cid, members in enumerate(comms) for node in members}
    mod_q = float(nx.community.modularity(graph, comms, weight="weight"))
    return comm_map, comms, mod_q


def compute_centralities(graph: nx.Graph) -> Dict[str, Dict[str, float]]:
    nodes = list(graph.nodes())
    n_nodes = len(nodes)
    w_deg = dict(graph.degree(weight="weight"))
    deg_c = nx.degree_centrality(graph) if n_nodes > 1 else {n: 0.0 for n in nodes}
    clo_c = nx.closeness_centrality(graph, distance="distance") if n_nodes > 1 else {n: 0.0 for n in nodes}
    bet_c = nx.betweenness_centrality(graph, weight="distance", normalized=True) if n_nodes > 2 else {n: 0.0 for n in nodes}

    if graph.number_of_edges() > 0:
        try:
            eig_c = nx.eigenvector_centrality(graph, weight="weight", max_iter=2000, tol=1e-6)
        except Exception:
            try:
                eig_c = nx.eigenvector_centrality_numpy(graph, weight="weight")
            except Exception:
                eig_c = {n: 0.0 for n in nodes}
    else:
        eig_c = {n: 0.0 for n in nodes}

    return {
        n: {
            "weighted_degree": float(w_deg.get(n, 0.0)),
            "degree_centrality": round(float(deg_c.get(n, 0.0)), 6),
            "closeness_centrality": round(float(clo_c.get(n, 0.0)), 6),
            "betweenness_centrality": round(float(bet_c.get(n, 0.0)), 6),
            "eigenvector_centrality": round(float(eig_c.get(n, 0.0)), 6),
        }
        for n in nodes
    }


def compute_pmi_table(period: str, feat_counts: Counter, fs_edges: Counter, pol_totals: Counter) -> List[Dict]:
    total = sum(fs_edges.values())
    if total == 0:
        return []
    rows = []
    for (feat, pol), weight in fs_edges.items():
        p_fp = weight / total
        p_f = feat_counts[feat] / total
        p_p = pol_totals[pol] / total
        pmi = float(np.log2(p_fp / (p_f * p_p))) if (p_f > 0 and p_p > 0) else 0.0
        rows.append({
            "period": period,
            "feature": feat,
            "polarity_node": pol,
            "edge_weight": int(weight),
            "feature_total_mentions": int(feat_counts[feat]),
            "polarity_share_pct": round((weight / feat_counts[feat]) * 100.0, 2),
            "pmi": round(pmi, 4),
        })
    return rows


def _scale_node_size(val: float, w_min: float, w_max: float) -> float:
    if w_max <= w_min:
        return 25.0
    return round(16.0 + 44.0 * ((val - w_min) / (w_max - w_min)), 2)


def _format_attr_value(val, atype: str, node_id: str, title: str) -> str:
    if pd.isna(val):
        if title == "avg_polarity_score":
            val = float(POLARITY_SCORE.get(node_id, 0.0))
        else:
            val = 0 if atype != "string" else ""
    if atype == "integer":
        return str(int(round(float(val))))
    if atype == "double":
        return f"{float(val):.6f}"
    return str(val)


def export_static_gexf(nodes_df: pd.DataFrame, edges_df: pd.DataFrame, attr_specs: List[Tuple[str, str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gexf = ET.Element("gexf", {"xmlns": GEXF_NS, "xmlns:viz": VIZ_NS, "version": "1.3"})
    graph = ET.SubElement(gexf, "graph", {"mode": "static", "defaultedgetype": "undirected"})

    n_attrs = ET.SubElement(graph, "attributes", {"class": "node", "mode": "static"})
    ET.SubElement(n_attrs, "attribute", {"id": "n0", "title": "node_type", "type": "string"})
    for aid, title, atype in attr_specs:
        ET.SubElement(n_attrs, "attribute", {"id": aid, "title": title, "type": atype})

    e_attrs = ET.SubElement(graph, "attributes", {"class": "edge", "mode": "static"})
    ET.SubElement(e_attrs, "attribute", {"id": "e0", "title": "edge_type", "type": "string"})

    w_vals = nodes_df["weighted_degree"].astype(float).tolist() if len(nodes_df) else [0.0]
    w_min, w_max = min(w_vals), max(w_vals)

    nodes_el = ET.SubElement(graph, "nodes")
    for _, row in nodes_df.iterrows():
        nid = str(row["Id"])
        n_el = ET.SubElement(nodes_el, "node", {"id": nid, "label": nid})
        av = ET.SubElement(n_el, "attvalues")
        ET.SubElement(av, "attvalue", {"for": "n0", "value": str(row.get("node_type", "feature"))})
        for aid, title, atype in attr_specs:
            sval = _format_attr_value(row.get(title), atype, nid, title)
            ET.SubElement(av, "attvalue", {"for": aid, "value": sval})

        cid = int(row["community"]) if str(row.get("community", "0")).isdigit() else 0
        r_c, g_c, b_c = SENTIMENT_RGB.get(nid, COMM_PALETTE_RGB[cid % len(COMM_PALETTE_RGB)])
        size_val = _scale_node_size(float(row.get("weighted_degree", 0.0)), w_min, w_max)
        ET.SubElement(n_el, "viz:color", {"r": str(r_c), "g": str(g_c), "b": str(b_c), "a": "1.0"})
        ET.SubElement(n_el, "viz:size", {"value": str(size_val)})

    edges_el = ET.SubElement(graph, "edges")
    for eid, (_, row) in enumerate(edges_df.iterrows()):
        u, v = sorted([str(row["Source"]), str(row["Target"])])
        e_el = ET.SubElement(edges_el, "edge", {"id": str(eid), "source": u, "target": v, "weight": str(float(row["Weight"]))})
        av = ET.SubElement(e_el, "attvalues")
        ET.SubElement(av, "attvalue", {"for": "e0", "value": str(row.get("edge_type", "feature-feature"))})

    xml_bytes = minidom.parseString(ET.tostring(gexf, encoding="utf-8")).toprettyxml(indent="  ", encoding="utf-8")
    out_path.write_bytes(xml_bytes)


def export_dynamic_gexf(
    node_spells: Dict[str, List[Tuple[str, str, Dict]]],
    edge_spells: Dict[Tuple[str, str], List[Tuple[str, str, float]]],
    node_types: Dict[str, str],
    edge_types: Dict[Tuple[str, str], str],
    ref_viz: Dict[str, Dict],
    attr_specs: List[Tuple[str, str, str]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gexf = ET.Element("gexf", {"xmlns": GEXF_NS, "xmlns:viz": VIZ_NS, "version": "1.3"})
    graph = ET.SubElement(gexf, "graph", {"mode": "dynamic", "defaultedgetype": "undirected", "timeformat": "date"})

    n_static = ET.SubElement(graph, "attributes", {"class": "node", "mode": "static"})
    ET.SubElement(n_static, "attribute", {"id": "n0", "title": "node_type", "type": "string"})
    n_dyn = ET.SubElement(graph, "attributes", {"class": "node", "mode": "dynamic"})
    for aid, title, atype in attr_specs:
        ET.SubElement(n_dyn, "attribute", {"id": aid, "title": title, "type": atype})

    e_static = ET.SubElement(graph, "attributes", {"class": "edge", "mode": "static"})
    ET.SubElement(e_static, "attribute", {"id": "e0", "title": "edge_type", "type": "string"})
    e_dyn = ET.SubElement(graph, "attributes", {"class": "edge", "mode": "dynamic"})
    ET.SubElement(e_dyn, "attribute", {"id": "weight", "title": "Weight", "type": "double"})

    nodes_el = ET.SubElement(graph, "nodes")
    for nid in sorted(node_spells.keys()):
        n_el = ET.SubElement(nodes_el, "node", {"id": nid, "label": nid})
        av = ET.SubElement(n_el, "attvalues")
        ET.SubElement(av, "attvalue", {"for": "n0", "value": node_types.get(nid, "feature")})
        sp = ET.SubElement(n_el, "spells")
        for start_d, end_d, row in node_spells[nid]:
            ET.SubElement(sp, "spell", {"start": start_d, "end": end_d})
            for aid, title, atype in attr_specs:
                sval = _format_attr_value(row.get(title), atype, nid, title)
                ET.SubElement(av, "attvalue", {"for": aid, "value": sval, "start": start_d, "end": end_d})

        if nid in ref_viz:
            r_c, g_c, b_c = ref_viz[nid]["rgb"]
            ET.SubElement(n_el, "viz:color", {"r": str(r_c), "g": str(g_c), "b": str(b_c), "a": "1.0"})
            ET.SubElement(n_el, "viz:size", {"value": str(ref_viz[nid]["size"])})

    edges_el = ET.SubElement(graph, "edges")
    for eid, ((u, v), spells) in enumerate(sorted(edge_spells.items())):
        e_el = ET.SubElement(edges_el, "edge", {"id": str(eid), "source": u, "target": v})
        av = ET.SubElement(e_el, "attvalues")
        ET.SubElement(av, "attvalue", {"for": "e0", "value": edge_types.get((u, v), "feature-feature")})
        sp = ET.SubElement(e_el, "spells")
        for start_d, end_d, weight in spells:
            ET.SubElement(sp, "spell", {"start": start_d, "end": end_d})
            ET.SubElement(av, "attvalue", {"for": "weight", "value": str(weight), "start": start_d, "end": end_d})

    xml_bytes = minidom.parseString(ET.tostring(gexf, encoding="utf-8")).toprettyxml(indent="  ", encoding="utf-8")
    out_path.write_bytes(xml_bytes)
