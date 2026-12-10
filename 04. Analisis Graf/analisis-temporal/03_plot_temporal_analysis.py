from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    DATA_FILE,
    MIN_MENTION_PMI,
    MONTH_LABELS,
    OUT_HETEROGENEOUS,
    OUT_PER_SENTIMENT,
    OUT_TEMPORAL,
    POLARITIES,
    SENTIMENT_HEX,
)
from graph_utils import parse_features

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 200


def plot_bump_chart(nodes_df: pd.DataFrame, metric: str, title: str, out_path: Path) -> None:
    ranked = nodes_df.copy()
    ranked["rank"] = ranked.groupby("period")[metric].rank(ascending=False, method="min")
    focus = (
        ranked[ranked["rank"] <= 7]
        .groupby("Id")["rank"]
        .count()
        .sort_values(ascending=False)
        .head(8)
        .index.tolist()
    )
    sub = ranked[ranked["Id"].isin(focus)]
    palette = sns.color_palette("tab10", len(focus))

    fig, ax = plt.subplots(figsize=(12.5, 6))
    for feat, color in zip(focus, palette):
        fdf = sub[sub["Id"] == feat].sort_values("period")
        ax.plot(fdf["period"], fdf["rank"], marker="o", linewidth=2.5, markersize=7.5, label=feat, color=color)
        last = fdf.iloc[-1]
        if last["rank"] <= 10:
            ax.text(len(MONTH_LABELS) - 0.92, last["rank"], f" {feat} (#{int(last['rank'])})",
                    va="center", fontsize=9, fontweight="bold", color=color)

    ax.invert_yaxis()
    ax.set_ylim(10.5, 0.5)
    ax.set_yticks(range(1, 11))
    ax.set_xlim(-0.2, len(MONTH_LABELS) + 1.3)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Peringkat (1 = Tertinggi)")
    ax.set_xlabel("Periode")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=3, fontsize=8.5, frameon=False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_homogeneous_figures() -> None:
    fig_dir = OUT_TEMPORAL / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(OUT_TEMPORAL / "temporal_graph_summary.csv")
    nodes = pd.read_csv(OUT_TEMPORAL / "temporal_node_metrics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    specs = [
        ("feat_edges", "Evolusi Jumlah Edge per Bulan", "Jumlah Edge", "o", "#2563eb", "{:.0f}"),
        ("density", "Evolusi Graph Density per Bulan", "Density", "s", "#0d9488", "{:.2f}"),
        ("louvain_modularity_Q", "Evolusi Louvain Modularity (Q)", "Modularity (Q)", "^", "#d97706", "{:.3f}"),
    ]
    for ax, (col, title, ylabel, marker, color, fmt) in zip(axes, specs):
        ax.plot(summary["period"], summary[col], marker=marker, linewidth=2.4, color=color)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
        for x, y in zip(summary["period"], summary[col]):
            ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

    plt.suptitle("Evolusi Struktur Makro Jaringan Fitur Sunscreen (Apr–Okt 2026)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(fig_dir / "01_evolusi_struktur_global.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    bump_specs = [
        ("weighted_degree", "Evolusi Peringkat Weighted Degree (Apr–Okt 2026)", "02_bump_weighted_degree.png"),
        ("closeness_centrality", "Evolusi Peringkat Closeness Centrality (Apr–Okt 2026)", "03_bump_closeness_centrality.png"),
        ("betweenness_centrality", "Evolusi Peringkat Betweenness Centrality (Apr–Okt 2026)", "04_bump_betweenness_centrality.png"),
        ("eigenvector_centrality", "Evolusi Peringkat Eigenvector Centrality (Apr–Okt 2026)", "05_bump_eigenvector_centrality.png"),
    ]
    for col, title, fname in bump_specs:
        plot_bump_chart(nodes, col, title, fig_dir / fname)


def plot_per_sentiment_figures() -> None:
    fig_dir = OUT_PER_SENTIMENT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(OUT_PER_SENTIMENT / "temporal_per_sentiment_graph_summary.csv")
    metrics = pd.read_csv(OUT_PER_SENTIMENT / "temporal_per_sentiment_node_metrics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (col, title, ylabel) in zip(axes, [
        ("edges", "Jumlah Edges", "Jumlah Edges"),
        ("density", "Graph Density", "Density"),
        ("modularity_q", "Louvain Modularity (Q)", "Modularity Q"),
    ]):
        for sent in POLARITIES:
            sub = summary[summary["sentiment"] == sent].set_index("period").reindex(MONTH_LABELS)
            ax.plot(MONTH_LABELS, sub[col], marker="o", linewidth=2.2, label=sent, color=SENTIMENT_HEX[sent])
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35, labelsize=8.5)
        ax.legend(fontsize=8.5)
    fig.suptitle("Evolusi Struktur Jaringan Homogeneous per Sentimen (Apr–Okt 2026)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "01_evolusi_struktur_per_sentimen.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0))
    for ax, (sent, cmap, title) in zip(axes, [
        ("Positif", "Greens", "Top 10 Fitur Jaringan Positif (% Share Weighted Degree)"),
        ("Negatif", "Reds", "Top 10 Fitur Jaringan Negatif (% Share Weighted Degree)"),
    ]):
        sub = metrics[metrics["sentiment"] == sent].copy()
        tot = sub.groupby("period")["weighted_degree"].transform("sum").replace(0, np.nan)
        sub["share_pct"] = (sub["weighted_degree"] / tot) * 100.0
        top10 = sub.groupby("node")["weighted_degree"].sum().nlargest(10).index.tolist()
        piv = sub[sub["node"].isin(top10)].pivot_table(index="node", columns="period", values="share_pct", fill_value=0.0)
        piv = piv.reindex(index=top10, columns=MONTH_LABELS, fill_value=0.0)
        sns.heatmap(piv, annot=True, fmt=".1f", cmap=cmap, ax=ax, linewidths=0.5, cbar_kws={"label": "% Share"})
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=30, labelsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "02_heatmap_top_fitur_positif_vs_negatif.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    colors = sns.color_palette("tab10", 6)
    for ax, (sent, title) in zip(axes, [
        ("Positif", "Top 6 Fitur Betweenness — Jaringan Positif"),
        ("Negatif", "Top 6 Fitur Betweenness — Jaringan Negatif"),
    ]):
        sub = metrics[metrics["sentiment"] == sent]
        top6 = sub.groupby("node")["betweenness_centrality"].mean().nlargest(6).index.tolist()
        for feat, color in zip(top6, colors):
            fsub = sub[sub["node"] == feat].set_index("period").reindex(MONTH_LABELS)
            ax.plot(MONTH_LABELS, fsub["betweenness_centrality"].fillna(0.0), marker="o", linewidth=2.1, label=feat, color=color)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Betweenness Centrality")
        ax.tick_params(axis="x", rotation=30, labelsize=8.5)
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_dir / "03_evolusi_betweenness_positif_vs_negatif.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    raw = pd.read_csv(DATA_FILE)
    raw["has_feat"] = raw["extracted_features"].apply(lambda x: len(parse_features(x)) > 0)
    sub_raw = raw[raw["year_month"].isin(MONTH_LABELS) & raw["has_feat"]]
    ct = pd.crosstab(sub_raw["year_month"], sub_raw["sentiment_polarity"]).reindex(index=MONTH_LABELS, columns=POLARITIES, fill_value=0)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8))
    bottom = np.zeros(len(MONTH_LABELS))
    for sent in POLARITIES:
        ax1.bar(MONTH_LABELS, ct[sent].values, bottom=bottom, label=sent, color=SENTIMENT_HEX[sent], alpha=0.88)
        bottom += ct[sent].values
        ax2.plot(MONTH_LABELS, pct[sent].values, marker="o", linewidth=2.2, label=sent, color=SENTIMENT_HEX[sent])
    ax1.set_title("Volume Klausa Berfitur per Bulan", fontweight="bold")
    ax1.set_ylabel("Jumlah Klausa")
    ax2.set_title("Proporsi (%) Sentimen per Bulan", fontweight="bold")
    ax2.set_ylabel("Persentase (%)")
    for ax in (ax1, ax2):
        ax.tick_params(axis="x", rotation=30, labelsize=8.5)
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "04_volume_dan_proporsi_sentimen_bulanan.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_heterogeneous_figures() -> None:
    fig_dir = OUT_HETEROGENEOUS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(OUT_HETEROGENEOUS / "hetero_graph_summary.csv")
    sent_df = pd.read_csv(OUT_HETEROGENEOUS / "hetero_sentiment_node_metrics.csv")
    aff = pd.read_csv(OUT_TEMPORAL / "temporal_3polarity_affinity.csv")
    aff = aff[aff["feature_total_mentions"] >= MIN_MENTION_PMI]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    axes[0].bar(MONTH_LABELS, summary["edges_feature_feature"], label="feature–feature", color="#60A5FA")
    axes[0].bar(MONTH_LABELS, summary["edges_feature_sentiment"], bottom=summary["edges_feature_feature"],
                label="feature–sentiment", color="#F59E0B")
    axes[0].set_title("Komposisi Edge per Bulan", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[1].plot(MONTH_LABELS, summary["density"], marker="o", color="#7C3AED", linewidth=2.2)
    axes[1].set_title("Graph Density", fontweight="bold")
    axes[2].plot(MONTH_LABELS, summary["modularity_q"], marker="o", color="#DB2777", linewidth=2.2)
    axes[2].set_title("Louvain Modularity (Q)", fontweight="bold")
    for ax in axes:
        ax.tick_params(axis="x", rotation=30, labelsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "01_hetero_struktur_makro.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))
    for ax, (col, title) in zip(axes, [
        ("weighted_degree_share_pct", "Weighted Degree (% share)"),
        ("closeness_centrality", "Closeness (d = 1/w)"),
        ("betweenness_centrality", "Betweenness (d = 1/w)"),
        ("eigenvector_centrality", "Eigenvector"),
    ]):
        for sent in POLARITIES:
            sub = sent_df[sent_df["node"] == sent].set_index("period").reindex(MONTH_LABELS)
            ax.plot(MONTH_LABELS, sub[col], marker="o", linewidth=2.2, label=sent, color=SENTIMENT_HEX[sent])
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    axes[0].legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "02_hetero_sentralitas_node_sentimen.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(21.5, 6.2))
    for ax, (sent, cmap, title) in zip(axes, [
        ("Positif", "Greens", "Top 10 Fitur — Asosiasi Sentimen Positif (PMI)"),
        ("Netral", "Blues", "Top 10 Fitur — Asosiasi Sentimen Netral (PMI)"),
        ("Negatif", "Reds", "Top 10 Fitur — Asosiasi Sentimen Negatif (PMI)"),
    ]):
        sub = aff[aff["polarity_node"] == sent]
        top = sub.groupby("feature")["pmi"].mean().nlargest(10).index
        piv = sub[sub["feature"].isin(top)].pivot_table(index="feature", columns="period", values="pmi")
        piv = piv.reindex(index=top, columns=MONTH_LABELS)
        sns.heatmap(piv, annot=True, fmt=".2f", cmap=cmap, ax=ax, linewidths=0.5, annot_kws={"size": 8}, cbar_kws={"label": "PMI"})
        ax.set_title(title, fontweight="bold", fontsize=11, pad=10)
        ax.set_ylabel("")
        ax.set_xlabel("Bulan")
        ax.tick_params(axis="x", rotation=30, labelsize=8.5)
    fig.suptitle(f"Heatmap Asosiasi Fitur–Sentimen per Bulan Berdasarkan PMI (fitur >= {MIN_MENTION_PMI} mention/bulan)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "03_hetero_pmi_3polaritas.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_homogeneous_figures()
    plot_per_sentiment_figures()
    plot_heterogeneous_figures()
    print("Seluruh visualisasi temporal berhasil disimpan.")


if __name__ == "__main__":
    main()
