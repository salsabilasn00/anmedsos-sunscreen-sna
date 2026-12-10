from collections import Counter
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix

ROOT_DIR = Path(__file__).resolve().parents[2]
ANNOT_XLSX = ROOT_DIR / "anotasi-sample-1000_ronde3.xlsx"
GT_R2_600 = ROOT_DIR / "outputs" / "validation" / "ground_truth_600_round2.csv"
GEMINI_EVAL_1000 = ROOT_DIR / "outputs" / "validation" / "llm_gemini_1000_eval.csv"
OUT_DIR = ROOT_DIR / "FINAL_OUTPUTS" / "02_validasi_dan_evaluasi"

ANNOTATORS = ["ase", "imbo", "fai"]
POLARITIES = ["Negatif", "Netral", "Positif"]
POLARITY_SCORE = {"Negatif": -1, "Netral": 0, "Positif": 1}


def score_to_polarity(score: int) -> str:
    if score > 0:
        return "Positif"
    if score < 0:
        return "Negatif"
    return "Netral"


def compute_fleiss_kappa(ratings_df: pd.DataFrame, categories: List[str]) -> Tuple[int, float, float, float]:
    n_items, n_raters = ratings_df.shape
    counts = np.zeros((n_items, len(categories)), dtype=float)
    for j, cat in enumerate(categories):
        counts[:, j] = (ratings_df.values == cat).sum(axis=1)

    p_j = counts.sum(axis=0) / (n_items * n_raters)
    p_i = (np.sum(counts ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j ** 2))
    kappa = (p_bar - p_e) / (1.0 - p_e)
    return n_items, round(p_bar, 4), round(p_e, 4), round(kappa, 4)


def load_annotations() -> pd.DataFrame:
    base = pd.read_excel(ANNOT_XLSX, sheet_name="ase")[
        ["sample_id", "clause_id", "platform", "content", "extracted_features"]
    ].copy()

    for name in ANNOTATORS:
        sheet = pd.read_excel(ANNOT_XLSX, sheet_name=name)
        base[f"final_{name}"] = pd.to_numeric(sheet["human_sentiment"], errors="coerce")

    gt_r2 = pd.read_csv(GT_R2_600).set_index("clause_id")
    for idx, row in base.iterrows():
        cid = row["clause_id"]
        if cid in gt_r2.index:
            for name in ANNOTATORS:
                base.at[idx, f"final_{name}"] = int(gt_r2.loc[cid, f"final_{name}"])

    r3 = pd.read_excel(ANNOT_XLSX, sheet_name="ronde_3")
    for _, row in r3.iterrows():
        mask = base["clause_id"] == row["clause_id"]
        for name in ANNOTATORS:
            val = pd.to_numeric(row[f"r3_{name}"], errors="coerce")
            if pd.notna(val):
                base.loc[mask, f"final_{name}"] = int(val)

    for name in ANNOTATORS:
        base[f"final_{name}"] = base[f"final_{name}"].astype(int)
        base[f"pol_{name}"] = base[f"final_{name}"].apply(score_to_polarity)

    return base


def build_ground_truth(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    def majority_vote(row):
        votes = [row["pol_ase"], row["pol_imbo"], row["pol_fai"]]
        label, count = Counter(votes).most_common(1)[0]
        if count == 3:
            status = "Sepakat Penuh (3/3)"
        elif count == 2:
            status = "Mayoritas (2/3)"
        else:
            status = "Seri (1-1-1)"
        return pd.Series([label, status])

    out = df.copy()
    out[["ground_truth_polarity", "pol_agreement_status"]] = out.apply(majority_vote, axis=1)

    n_items, p_bar, p_e, kappa = compute_fleiss_kappa(out[["pol_ase", "pol_imbo", "pol_fai"]], POLARITIES)
    summary = pd.DataFrame([{
        "skema": "3 Polaritas (Negatif, Netral, Positif) - Final Ronde 3",
        "N_sampel": n_items,
        "n_anotator": len(ANNOTATORS),
        "observed_agreement_Pbar": p_bar,
        "chance_agreement_Pe": p_e,
        "fleiss_kappa": kappa,
        "sepakat_penuh_3_3": int((out["pol_agreement_status"] == "Sepakat Penuh (3/3)").sum()),
        "mayoritas_2_3": int((out["pol_agreement_status"] == "Mayoritas (2/3)").sum()),
        "seri_1_1_1": int((out["pol_agreement_status"] == "Seri (1-1-1)").sum()),
    }])
    return out, summary


def evaluate_gemini(gt_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
    pred = pd.read_csv(GEMINI_EVAL_1000)[["clause_id", "gemini_polarity"]]
    merged = pred.merge(gt_df[["sample_id", "clause_id", "ground_truth_polarity"]], on="clause_id", how="inner")

    y_true = merged["ground_truth_polarity"]
    y_pred = merged["gemini_polarity"]

    acc = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    qwk = cohen_kappa_score(y_true.map(POLARITY_SCORE), y_pred.map(POLARITY_SCORE), weights="quadratic")

    report = (
        pd.DataFrame(classification_report(y_true, y_pred, labels=POLARITIES, output_dict=True))
        .T.reset_index()
        .rename(columns={"index": "kelas"})
    )
    for col in ("precision", "recall", "f1-score"):
        report[col] = report[col].round(4)
    report["cohen_kappa"] = round(kappa, 4)
    report["qwk"] = round(qwk, 4)

    cm = confusion_matrix(y_true, y_pred, labels=POLARITIES)
    cm_df = pd.DataFrame(cm, index=[f"GT: {p}" for p in POLARITIES], columns=[f"Gemini: {p}" for p in POLARITIES])
    metrics = {"n": len(merged), "acc": acc, "kappa": kappa, "qwk": qwk}
    return report, cm_df, cm, metrics


def save_confusion_matrix(cm: np.ndarray, metrics: dict, out_path: Path) -> None:
    plt.figure(figsize=(6.8, 5.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=POLARITIES, yticklabels=POLARITIES, annot_kws={"size": 12})
    plt.title(
        f"Confusion Matrix Gemini 3 Flash — 3 Polaritas (N={metrics['n']})\n"
        f"Accuracy={metrics['acc']:.2%} | Cohen Kappa={metrics['kappa']:.4f} | QWK={metrics['qwk']:.4f}",
        fontweight="bold",
    )
    plt.xlabel("Prediksi Gemini")
    plt.ylabel("Ground Truth")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_annotations()
    gt_df, fk_summary = build_ground_truth(raw_df)

    gt_cols = [
        "sample_id", "clause_id", "platform", "content", "extracted_features",
        "pol_ase", "pol_imbo", "pol_fai", "pol_agreement_status", "ground_truth_polarity",
    ]
    fk_summary.to_csv(OUT_DIR / "fleiss_kappa_3polarity_summary.csv", index=False)
    gt_df[gt_cols].to_csv(OUT_DIR / "ground_truth_1000_3polarity.csv", index=False)
    gt_df[gt_cols].to_excel(OUT_DIR / "ground_truth_1000_3polarity.xlsx", index=False)

    report_df, cm_df, cm, metrics = evaluate_gemini(gt_df)
    report_df.to_csv(OUT_DIR / "f1_score_gemini_1000_3polarity.csv", index=False)

    with pd.ExcelWriter(OUT_DIR / "evaluasi_gemini_1000_3polarity.xlsx", engine="openpyxl") as writer:
        fk_summary.to_excel(writer, sheet_name="Fleiss_Kappa_3Pol", index=False)
        report_df.to_excel(writer, sheet_name="Evaluasi_Gemini_F1", index=False)
        cm_df.to_excel(writer, sheet_name="Confusion_Matrix_3Pol")

    save_confusion_matrix(cm, metrics, OUT_DIR / "confusion_matrix_gemini_1000_3polarity.png")
    print(f"Fleiss Kappa (N={fk_summary.loc[0, 'N_sampel']}): {fk_summary.loc[0, 'fleiss_kappa']}")
    print(f"Gemini Eval (N={metrics['n']}): Acc={metrics['acc']:.4f}, Kappa={metrics['kappa']:.4f}, QWK={metrics['qwk']:.4f}")


if __name__ == "__main__":
    main()
