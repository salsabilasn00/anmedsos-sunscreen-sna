"""Batch sentiment labeling using Google Gemini API with multi-key rotation,
checkpointing, Ground Truth evaluation, and split-part full labeling (supports large batches e.g. 300)."""

import argparse
import json
import os
import re
import time

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix

DEFAULT_MODEL = "gemini-3.5-flash-lite"

SCORE_TO_LABEL = {
    2: "Sangat Positif",
    1: "Positif",
    0: "Netral",
    -1: "Negatif",
    -2: "Sangat Negatif",
}


def score_to_polarity(score: int) -> str:
    if score > 0:
        return "Positif"
    if score < 0:
        return "Negatif"
    return "Netral"


def call_gemini_batch(api_keys: list[str], key_idx_ref: list[int], system_prompt: str, batch_rows: list[dict], model: str) -> dict[str, int]:
    """Send one batch of clauses to Gemini API (rotates API key automatically on 429)."""
    use_v2_keys = '"score"' in system_prompt and '"sentiment_score"' not in system_prompt
    feat_key = "features" if use_v2_keys else "extracted_features"
    score_key = "score" if use_v2_keys else "sentiment_score"

    payload_items = [
        {
            "clause_id": str(r["clause_id"]),
            "content": str(r["content"]),
            feat_key: "" if pd.isna(r.get("extracted_features")) else str(r.get("extracted_features")),
        }
        for r in batch_rows
    ]
    user_msg = (
        f"Nilai skor sentimen (-2, -1, 0, 1, atau 2) untuk SEMUA {len(payload_items)} klausa berikut tanpa ada yang terlewat.\n"
        f'Kembalikan JSON object dengan format persis: {{"results": [{{"clause_id": "...", "{score_key}": 0}}]}}\n\n'
        + json.dumps(payload_items, ensure_ascii=False)
    )

    gen_cfg = {
        "temperature": 0.0,
        "maxOutputTokens": 65536,
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "OBJECT",
            "properties": {
                "results": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "clause_id": {"type": "STRING"},
                            score_key: {"type": "INTEGER"},
                        },
                        "required": ["clause_id", score_key],
                    },
                }
            },
            "required": ["results"],
        },
    }
    if "lite" not in model.lower():
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 512}

    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": gen_cfg,
    }

    max_attempts = max(10, len(api_keys) * 4)
    for attempt in range(1, max_attempts + 1):
        cur_key = api_keys[key_idx_ref[0] % len(api_keys)]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={cur_key}"
        try:
            resp = requests.post(url, json=body, timeout=180)
        except requests.exceptions.RequestException as exc:
            wait_s = min(30, 2 ** min(attempt, 4))
            print(f"[Network error] {exc}. Retry in {wait_s}s...")
            time.sleep(wait_s)
            continue

        if resp.status_code == 200:
            data = resp.json()
            try:
                parts = data["candidates"][0]["content"]["parts"]
                text_content = [p["text"] for p in parts if "text" in p][-1]
                parsed = json.loads(text_content)
                items = parsed.get("results", parsed) if isinstance(parsed, dict) else parsed
                out = {}
                for item in items:
                    cid = str(item["clause_id"])
                    raw_sc = item.get(score_key, item.get("sentiment_score", item.get("score", 0)))
                    sc = int(raw_sc)
                    if sc not in (-2, -1, 0, 1, 2):
                        sc = max(-2, min(2, sc))
                    out[cid] = sc
                return out
            except (KeyError, IndexError, json.JSONDecodeError, ValueError) as exc:
                print(f"[Parse warning] Gagal baca JSON batch (attempt {attempt}): {exc}. Retrying...")
                time.sleep(3)
                continue

        if resp.status_code == 400 and ("thinkingConfig" in body["generationConfig"] or "maxOutputTokens" in body["generationConfig"]):
            body["generationConfig"].pop("thinkingConfig", None)
            body["generationConfig"].pop("maxOutputTokens", None)
            continue

        if resp.status_code == 429:
            if len(api_keys) > 1:
                key_idx_ref[0] = (key_idx_ref[0] + 1) % len(api_keys)
                print(f"[HTTP 429] Pindah ke API Key #{key_idx_ref[0] + 1}/{len(api_keys)}...")
                time.sleep(2.5)
            else:
                wait_s = min(60, 6 * attempt)
                print(f"[HTTP 429] Rate limit. Tunggu {wait_s}s...")
                time.sleep(wait_s)
        elif resp.status_code in (500, 502, 503, 504):
            wait_s = min(45, 5 * attempt)
            print(f"[HTTP {resp.status_code}] Server sibuk. Tunggu {wait_s}s...")
            time.sleep(wait_s)
        else:
            raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text[:400]}")

    raise RuntimeError("Gagal setelah batas percobaan maksimum. Tenang, progres sudah tersimpan di checkpoint!")


def run_batch_inference(
    df: pd.DataFrame,
    checkpoint_path: str,
    api_keys: list[str],
    system_prompt: str,
    model: str,
    batch_size: int,
    sleep_s: float,
) -> pd.DataFrame:
    """Run batched inference with automatic resume from checkpoint."""
    done_map: dict[str, int] = {}
    if os.path.exists(checkpoint_path):
        prev = pd.read_csv(checkpoint_path)
        done_map = dict(zip(prev["clause_id"].astype(str), prev["llm_score"].astype(int)))
        print(f"Melanjutkan dari checkpoint: {len(done_map)} / {len(df)} klausa sudah dilabeli.")

    todo_df = df[~df["clause_id"].astype(str).isin(done_map)].copy()
    records = todo_df.to_dict(orient="records")
    total_batches = (len(records) + batch_size - 1) // batch_size
    key_idx_ref = [0]
    t0 = time.time()

    for b_idx in range(total_batches):
        chunk = records[b_idx * batch_size : (b_idx + 1) * batch_size]
        preds = call_gemini_batch(api_keys, key_idx_ref, system_prompt, chunk, model=model)
        done_map.update(preds)

        # Jika ada clause_id terlewat pada batch besar (misal 300), otomatis tambal sisanya!
        missing_chunk = [r for r in chunk if str(r["clause_id"]) not in done_map]
        if missing_chunk:
            print(f"  [Auto-Tambal] {len(missing_chunk)} clause_id terlewat di batch {b_idx + 1}, menambal...")
            for sub_i in range(0, len(missing_chunk), 50):
                sub_m = missing_chunk[sub_i : sub_i + 50]
                time.sleep(max(1.5, sleep_s))
                preds_retry = call_gemini_batch(api_keys, key_idx_ref, system_prompt, sub_m, model=model)
                done_map.update(preds_retry)

        ckpt_df = pd.DataFrame([{"clause_id": k, "llm_score": v} for k, v in done_map.items()])
        ckpt_df.to_csv(checkpoint_path, index=False)

        elapsed_m = (time.time() - t0) / 60.0
        rate = (b_idx + 1) / max(elapsed_m, 1e-6)
        eta_m = (total_batches - (b_idx + 1)) / max(rate, 1e-6)
        print(
            f"Batch {b_idx + 1}/{total_batches} selesai | "
            f"Total: {len(done_map)}/{len(df)} | ETA: ~{eta_m:.1f} menit"
        )
        if b_idx + 1 < total_batches and sleep_s > 0:
            time.sleep(sleep_s)

    out_df = df.copy()
    out_df["llm_score"] = out_df["clause_id"].astype(str).map(done_map)
    missing = out_df["llm_score"].isna().sum()
    if missing > 0:
        print(f"[WARNING] {missing} baris kosong; diisi 0 (Netral).")
        out_df["llm_score"] = out_df["llm_score"].fillna(0)
    out_df["llm_score"] = out_df["llm_score"].astype(int)
    out_df["llm_label"] = out_df["llm_score"].map(SCORE_TO_LABEL)
    out_df["llm_polarity"] = out_df["llm_score"].map(score_to_polarity)
    return out_df


def save_and_print_evaluation(eval_df: pd.DataFrame, prefix: str) -> None:
    """Print & export classification_report.csv, confusion_matrix.png, and confusion_matrix.xlsx."""
    labels_5 = [-2, -1, 0, 1, 2]
    names_5 = ["Sangat Negatif (-2)", "Negatif (-1)", "Netral (0)", "Positif (+1)", "Sangat Positif (+2)"]
    acc_5 = accuracy_score(eval_df["ground_truth_score"], eval_df["llm_score"])
    kappa_5 = cohen_kappa_score(eval_df["ground_truth_score"], eval_df["llm_score"])
    cm_5 = confusion_matrix(eval_df["ground_truth_score"], eval_df["llm_score"], labels=labels_5)
    rep_5 = classification_report(
        eval_df["ground_truth_score"], eval_df["llm_score"],
        labels=labels_5, target_names=names_5, digits=4, output_dict=True, zero_division=0
    )

    labels_3 = ["Negatif", "Netral", "Positif"]
    acc_3 = accuracy_score(eval_df["ground_truth_polarity"], eval_df["llm_polarity"])
    kappa_3 = cohen_kappa_score(eval_df["ground_truth_polarity"], eval_df["llm_polarity"])
    cm_3 = confusion_matrix(eval_df["ground_truth_polarity"], eval_df["llm_polarity"], labels=labels_3)
    rep_3 = classification_report(
        eval_df["ground_truth_polarity"], eval_df["llm_polarity"],
        labels=labels_3, digits=4, output_dict=True, zero_division=0
    )

    print(f"\n=== EVALUASI {prefix.upper()} vs GROUND TRUTH: 5 KELAS (-2 s.d. +2) ===")
    print(f"Accuracy    : {acc_5:.4f}")
    print(f"Cohen Kappa : {kappa_5:.4f}")
    print(classification_report(eval_df["ground_truth_score"], eval_df["llm_score"], labels=labels_5, target_names=names_5, digits=4, zero_division=0))

    print(f"\n=== EVALUASI {prefix.upper()} vs GROUND TRUTH: 3 POLARITAS ===")
    print(f"Accuracy    : {acc_3:.4f}")
    print(f"Cohen Kappa : {kappa_3:.4f}")
    print(classification_report(eval_df["ground_truth_polarity"], eval_df["llm_polarity"], labels=labels_3, digits=4, zero_division=0))

    rows_csv = []
    for k in names_5 + ["accuracy", "macro avg", "weighted avg"]:
        if k == "accuracy":
            rows_csv.append({
                "skema": "5 Kelas (-2 s.d. +2)", "kelas": "accuracy",
                "precision": round(acc_5, 4), "recall": round(acc_5, 4),
                "f1-score": round(acc_5, 4), "support": acc_5, "cohen_kappa": round(kappa_5, 4),
            })
        else:
            d = rep_5[k]
            rows_csv.append({
                "skema": "5 Kelas (-2 s.d. +2)", "kelas": k,
                "precision": round(d["precision"], 4), "recall": round(d["recall"], 4),
                "f1-score": round(d["f1-score"], 4), "support": d["support"], "cohen_kappa": round(kappa_5, 4),
            })

    for k in labels_3 + ["accuracy", "macro avg", "weighted avg"]:
        if k == "accuracy":
            rows_csv.append({
                "skema": "3 Polaritas", "kelas": "accuracy",
                "precision": round(acc_3, 4), "recall": round(acc_3, 4),
                "f1-score": round(acc_3, 4), "support": acc_3, "cohen_kappa": round(kappa_3, 4),
            })
        else:
            d = rep_3[k]
            rows_csv.append({
                "skema": "3 Polaritas", "kelas": k,
                "precision": round(d["precision"], 4), "recall": round(d["recall"], 4),
                "f1-score": round(d["f1-score"], 4), "support": d["support"], "cohen_kappa": round(kappa_3, 4),
            })

    rep_path = f"{prefix}_classification_report.csv"
    pd.DataFrame(rows_csv).to_csv(rep_path, index=False)

    cm5_df = pd.DataFrame(cm_5, index=names_5, columns=names_5)
    cm3_df = pd.DataFrame(cm_3, index=labels_3, columns=labels_3)
    xlsx_path = f"{prefix}_confusion_matrix.xlsx"
    with pd.ExcelWriter(xlsx_path) as writer:
        cm5_df.to_excel(writer, sheet_name="5_Kelas")
        cm3_df.to_excel(writer, sheet_name="3_Polaritas")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=160)
    sns.heatmap(cm5_df, annot=True, fmt="d", cmap="Blues", ax=axes[0])
    axes[0].set_title(f"Confusion Matrix 5 Kelas (Acc={acc_5 * 100:.2f}%)", fontweight="bold")
    axes[0].set_ylabel("Ground Truth Manusia")
    axes[0].set_xlabel("Prediksi LLM")
    axes[0].tick_params(axis="x", rotation=25)

    sns.heatmap(cm3_df, annot=True, fmt="d", cmap="Greens", ax=axes[1])
    axes[1].set_title(f"Confusion Matrix 3 Polaritas (Acc={acc_3 * 100:.2f}%)", fontweight="bold")
    axes[1].set_ylabel("Ground Truth Manusia")
    axes[1].set_xlabel("Prediksi LLM")

    plt.tight_layout()
    png_path = f"{prefix}_confusion_matrix.png"
    plt.savefig(png_path)
    plt.close(fig)

    print(f"\n[SUKSES] Semua file hasil disimpan:")
    print(f" - {rep_path}")
    print(f" - {png_path}")
    print(f" - {xlsx_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["test600", "full"], default="test600")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="prompt_anot_llm_v2.txt", help="File teks system prompt")
    parser.add_argument("--input", default="", help="Nama file CSV input (misal part3_fai.csv)")
    parser.add_argument("--output", default="", help="Opsional: nama file CSV output")
    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument("--sleep", type=float, default=3.0)
    parser.add_argument("--fresh", action="store_true", help="Mulai ulang dari 0 (abaikan checkpoint lama)")
    args = parser.parse_args()

    load_dotenv()
    load_dotenv("../.env")
    raw_keys = os.getenv("GEMINI_API_KEY", "").strip()
    api_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
    if not api_keys:
        raise ValueError("GEMINI_API_KEY belum ditemukan di .env!")
    print(f"Loaded {len(api_keys)} API Key(s) | Model: {args.model} | Prompt: {args.prompt} | Batch size: {args.batch_size}")

    with open(args.prompt, "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()

    safe_tag = re.sub(r"[^a-zA-Z0-9]+", "_", args.model.lower()).strip("_")
    prompt_base = os.path.splitext(os.path.basename(args.prompt))[0]
    if prompt_base != "prompt":
        prompt_slug = re.sub(r"[^a-zA-Z0-9]+", "_", prompt_base.lower()).strip("_")
        safe_tag = f"{safe_tag}_{prompt_slug}"
    safe_tag = f"{safe_tag}_b{args.batch_size}"

    if args.mode == "test600":
        in_csv = args.input or ("ground_truth.csv" if os.path.exists("ground_truth.csv") else "outputs/validation/ground_truth_600_round2.csv")
        gt_df = pd.read_csv(in_csv)
        prefix = f"llm_{safe_tag}_600"
        ckpt = f"{prefix}_checkpoint.csv"
        if args.fresh and os.path.exists(ckpt):
            os.remove(ckpt)
        res_df = run_batch_inference(gt_df, ckpt, api_keys, system_prompt, args.model, args.batch_size, args.sleep)
        eval_path = f"{prefix}_eval.csv"
        res_df.to_csv(eval_path, index=False)
        print("Saved:", eval_path)
        save_and_print_evaluation(res_df, prefix)
    else:
        in_csv = args.input or (
            "part3_fai.csv"
            if os.path.exists("part3_fai.csv")
            else "clauses_features_sentiment_rule based.csv"
        )
        in_base = os.path.splitext(os.path.basename(in_csv))[0]
        full_df = pd.read_csv(in_csv)
        ckpt = f"{in_base}_{safe_tag}_checkpoint.csv"
        if args.fresh and os.path.exists(ckpt):
            os.remove(ckpt)
        res_df = run_batch_inference(full_df, ckpt, api_keys, system_prompt, args.model, args.batch_size, args.sleep)

        res_df["sentiment_score"] = res_df["llm_score"]
        res_df["sentiment_label"] = res_df["llm_label"]
        res_df["sentiment_polarity"] = res_df["llm_polarity"]

        out_path = args.output or f"{in_base}_llm_b{args.batch_size}_labeled.csv"
        res_df.to_csv(out_path, index=False)
        print(f"\n[SELESAI 100%!] File hasil pelabelan penuh disimpan di: {out_path}")
        print("\nDistribusi Sentimen Final:")
        print(res_df["sentiment_label"].value_counts().to_string())
        print("\nDistribusi 3 Polaritas Final:")
        print(res_df["sentiment_polarity"].value_counts().to_string())


if __name__ == "__main__":
    main()
