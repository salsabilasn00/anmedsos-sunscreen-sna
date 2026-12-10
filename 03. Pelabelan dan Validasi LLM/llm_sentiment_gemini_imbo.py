"""Batch sentiment labeling for Imbo's dataset using Google Gemini API & prompt_anot_llm_v2.txt."""

import argparse
import json
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix

DEFAULT_MODEL = "gemini-3-flash-preview"
DEFAULT_PROMPT = "prompt_anot_llm_v2.txt"
DEFAULT_INPUT = "outputs/llm_split/part2_imbo.csv"
DEFAULT_OUTPUT = "outputs/llm_split/hasil_part2_imbo_gemini.csv"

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


def call_gemini_batch(
    api_key: str,
    system_prompt: str,
    batch_rows: list[dict],
    model: str,
    thinking_level: str = "LOW",
) -> dict[str, int]:
    """Send one batch of clauses to Gemini REST API and return {clause_id: score}."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    payload_items = [
        {
            "clause_id": str(r["clause_id"]),
            "content": str(r["content"]),
            "features": "" if pd.isna(r.get("extracted_features")) else str(r.get("extracted_features")),
        }
        for r in batch_rows
    ]
    user_msg = (
        "Berikan skor sentimen untuk seluruh klausa berikut sesuai instruksi dan format JSON wajib:\n"
        + json.dumps(payload_items, ensure_ascii=False)
    )

    gen_cfg = {
        "temperature": 0.0,
        "maxOutputTokens": 16384,
        "responseMimeType": "application/json",
    }
    if "gemini-3" in model:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}

    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": gen_cfg,
    }

    for attempt in range(1, 8):
        try:
            resp = requests.post(url, json=body, timeout=180)
        except requests.exceptions.RequestException as exc:
            wait_s = min(60, 2 ** attempt)
            print(f"[Network error] {exc}. Retry in {wait_s}s...")
            time.sleep(wait_s)
            continue

        if resp.status_code == 200:
            try:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if text.startswith("```"):
                    text = text.strip("`")
                    if text.startswith("json"):
                        text = text[4:].strip()
                parsed = json.loads(text)
                items = parsed.get("results", parsed) if isinstance(parsed, dict) else parsed
                out = {}
                for item in items:
                    cid = str(item["clause_id"])
                    raw_sc = item.get("score", item.get("sentiment_score"))
                    sc = int(raw_sc)
                    if sc not in (-2, -1, 0, 1, 2):
                        sc = max(-2, min(2, sc))
                    out[cid] = sc
                return out
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                if len(batch_rows) > 20:
                    mid = len(batch_rows) // 2
                    print(f"[JSON parse error] {exc}. Splitting batch ({len(batch_rows)} -> {mid} + {len(batch_rows)-mid})...")
                    left = call_gemini_batch(api_key, system_prompt, batch_rows[:mid], model=model, thinking_level=thinking_level)
                    right = call_gemini_batch(api_key, system_prompt, batch_rows[mid:], model=model, thinking_level=thinking_level)
                    left.update(right)
                    return left
                wait_s = min(30, 2 ** attempt)
                print(f"[JSON parse error] {exc}. Retry in {wait_s}s...")
                time.sleep(wait_s)
                continue

        if resp.status_code in (429, 500, 502, 503):
            retry_after = resp.headers.get("retry-after")
            wait_s = float(retry_after) + 1.0 if retry_after else min(65, 2 ** attempt * 2)
            print(f"[HTTP {resp.status_code}] Rate limit / server busy. Retry in {wait_s:.1f}s...")
            time.sleep(wait_s)
        else:
            raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text[:400]}")

    raise RuntimeError("Failed after 7 retries.")


def run_batch_inference(
    df: pd.DataFrame,
    checkpoint_path: str,
    api_key: str,
    system_prompt: str,
    model: str,
    batch_size: int,
    sleep_s: float,
    thinking_level: str = "LOW",
) -> pd.DataFrame:
    """Run batched inference with automatic resume from checkpoint."""
    done_map: dict[str, int] = {}
    if os.path.exists(checkpoint_path):
        prev = pd.read_csv(checkpoint_path)
        done_map = dict(zip(prev["clause_id"].astype(str), prev["llm_score"].astype(int)))
        print(f"Resuming from checkpoint: {len(done_map)} / {len(df)} already labeled.")

    todo_df = df[~df["clause_id"].astype(str).isin(done_map)].copy()
    records = todo_df.to_dict(orient="records")
    total_batches = (len(records) + batch_size - 1) // batch_size

    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)

    for b_idx in range(total_batches):
        chunk = records[b_idx * batch_size : (b_idx + 1) * batch_size]
        preds = call_gemini_batch(api_key, system_prompt, chunk, model=model, thinking_level=thinking_level)
        done_map.update(preds)

        # Retry any missing clause_ids in this chunk
        missing_chunk = [r for r in chunk if str(r["clause_id"]) not in done_map]
        if missing_chunk:
            print(f"  [Retry] {len(missing_chunk)} missing clause_ids in batch {b_idx + 1}, retrying...")
            time.sleep(sleep_s)
            preds_retry = call_gemini_batch(api_key, system_prompt, missing_chunk, model=model, thinking_level=thinking_level)
            done_map.update(preds_retry)

        ckpt_df = pd.DataFrame([{"clause_id": k, "llm_score": v} for k, v in done_map.items()])
        tmp_ckpt = checkpoint_path + ".tmp"
        ckpt_df.to_csv(tmp_ckpt, index=False)
        os.replace(tmp_ckpt, checkpoint_path)
        print(f"Batch {b_idx + 1}/{total_batches} done | Total labeled: {len(done_map)}/{len(df)}")
        if b_idx + 1 < total_batches and sleep_s > 0:
            time.sleep(sleep_s)

    out_df = df.copy()
    out_df["llm_score"] = out_df["clause_id"].astype(str).map(done_map)
    missing = out_df["llm_score"].isna().sum()
    if missing > 0:
        print(f"[WARNING] {missing} rows missing from Gemini output; filling with 0 (Netral).")
        out_df["llm_score"] = out_df["llm_score"].fillna(0)
    out_df["llm_score"] = out_df["llm_score"].astype(int)
    out_df["llm_label"] = out_df["llm_score"].map(SCORE_TO_LABEL)
    out_df["llm_polarity"] = out_df["llm_score"].map(score_to_polarity)
    return out_df


def evaluate_against_ground_truth(eval_df: pd.DataFrame) -> None:
    """Print 5-class and 3-polarity evaluation metrics against Ground Truth."""
    labels_5 = [-2, -1, 0, 1, 2]
    names_5 = ["Sangat Negatif (-2)", "Negatif (-1)", "Netral (0)", "Positif (+1)", "Sangat Positif (+2)"]
    print("\n=== EVALUASI GEMINI vs GROUND TRUTH: 5 KELAS (-2 s.d. +2) ===")
    print(f"Accuracy    : {accuracy_score(eval_df['ground_truth_score'], eval_df['llm_score']):.4f}")
    print(f"Cohen Kappa : {cohen_kappa_score(eval_df['ground_truth_score'], eval_df['llm_score']):.4f}")
    print(classification_report(eval_df["ground_truth_score"], eval_df["llm_score"], labels=labels_5, target_names=names_5, digits=4))
    print(pd.DataFrame(confusion_matrix(eval_df["ground_truth_score"], eval_df["llm_score"], labels=labels_5), index=names_5, columns=names_5).to_string())

    labels_3 = ["Negatif", "Netral", "Positif"]
    print("\n=== EVALUASI GEMINI vs GROUND TRUTH: 3 POLARITAS ===")
    print(f"Accuracy    : {accuracy_score(eval_df['ground_truth_polarity'], eval_df['llm_polarity']):.4f}")
    print(f"Cohen Kappa : {cohen_kappa_score(eval_df['ground_truth_polarity'], eval_df['llm_polarity']):.4f}")
    print(classification_report(eval_df["ground_truth_polarity"], eval_df["llm_polarity"], labels=labels_3, digits=4))
    print(pd.DataFrame(confusion_matrix(eval_df["ground_truth_polarity"], eval_df["llm_polarity"], labels=labels_3), index=labels_3, columns=labels_3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["imbo", "test600"], default="imbo")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument("--sleep", type=float, default=2.0)
    parser.add_argument("--thinking-level", choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"], default="LOW")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY tidak ditemukan di .env! Tambahkan GEMINI_API_KEY=... terlebih dahulu.")

    with open(args.prompt, "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()

    if args.mode == "test600":
        gt_df = pd.read_csv("outputs/validation/ground_truth_600_round2.csv")
        ckpt = "outputs/validation/llm_gemini_600_checkpoint.csv"
        res_df = run_batch_inference(gt_df, ckpt, api_key, system_prompt, args.model, args.batch_size, args.sleep, args.thinking_level)
        out_path = "outputs/validation/llm_gemini_600_eval.csv"
        res_df.to_csv(out_path, index=False)
        print("Saved:", out_path)
        evaluate_against_ground_truth(res_df)
    else:
        df_in = pd.read_csv(args.input)
        ckpt = args.checkpoint or (args.output.rsplit(".", 1)[0] + "_checkpoint.csv")
        res_df = run_batch_inference(df_in, ckpt, api_key, system_prompt, args.model, args.batch_size, args.sleep, args.thinking_level)
        res_df["sentiment_score"] = res_df["llm_score"]
        res_df["sentiment_label"] = res_df["llm_label"]
        res_df["sentiment_polarity"] = res_df["llm_polarity"]
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        res_df.to_csv(args.output, index=False)
        print(f"Selesai! Hasil Imbo tersimpan di: {args.output} ({len(res_df)} baris)")


if __name__ == "__main__":
    main()
