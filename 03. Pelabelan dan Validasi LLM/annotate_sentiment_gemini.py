import os
import re
import json
import time
import argparse
import threading
from pathlib import Path
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

load_dotenv()

DEFAULT_INPUT_CSV = r"data/part1_ase.csv"
DEFAULT_OUTPUT_CSV = r"data/part1_ase_sentiment_gemini.csv"
DEFAULT_CHECKPOINT = r"data/part1_ase_gemini_checkpoint.jsonl"

SCORE_TO_LABEL = {
    2: ("Sangat Positif", "Positif"),
    1: ("Positif", "Positif"),
    0: ("Netral", "Netral"),
    -1: ("Negatif", "Negatif"),
    -2: ("Sangat Negatif", "Negatif"),
}

SYSTEM_PROMPT = """[ROLE]
Anda adalah anotator ahli (expert annotator) di bidang Natural Language Processing (NLP) dan industri skincare/kosmetik Indonesia, khususnya produk tabir surya (sunscreen).

[TASK]
Berikan satu skor sentimen integer (-2, -1, 0, 1, atau 2) untuk setiap klausa ulasan pengguna yang diberikan dalam input JSON berdasarkan muatan evaluasi pada `content` terkait fitur di `features`.

[CONTEXT & RUBRIK PENILAIAN]
Data berasal dari ulasan media sosial Indonesia (X/Twitter dan Threads) yang sudah dipecah per klausa (clause-level). Bahasa bersifat informal, mengandung slang kecantikan (wc=whitecast, bo=breakout, ss=sunscreen, dempul, kilang minyak, kucel, mantul, gacor) dan campur kode Indonesia-Inggris (Indlish: nge-pill, greasy, patchy, dewy, reapply).

Skala 5 kelas sentimen:
-  2 (Sangat Positif):
   * Pujian sangat kuat, sangat puas, antusias, status "holy grail"/"kecintaan"/"juara"/"tahta tertinggi"/"best ever"/"mantul banget"/"cakep pol", atau pujian disertai kata penguat kuat (banget, pol, super, parah bagusnya, sumpah, wajib coba).
   * Bukti loyalitas / pemakaian berulang jangka panjang: misal "sudah habis ber-tube-tube / 10 tube", "tube kesekian", "botolnya sampai copel saking seringnya dipakai", "bertahun-tahun pakai", "selalu balik lagi / repeat order".
-  1 (Positif):
   * Apresiasi atau kepuasan standar (cocok, nyaman, ringan, enak dipakai, bagus, aman, affordable/murah, worth it, praktis).
   * Frasa negasi atas efek buruk (misal: "gak lengket", "no white cast", "tidak perih di mata", "tidak bikin kusam", "tidak berminyak", "non-comedogenic", "no alcohol / fragrance-free").
   * Menyebutkan manfaat/keunggulan fungsional produk atau saran fitur yang positif (misal: "wudhu friendly", "bantu hilangin bekas jerawat", "dilengkapi SPF 50 PA++++ & bahan aktif", "cocok buat kulit sensitif/oily", "bisa lirik/pertimbangkan formula ringan & oil-free").
-  0 (Netral):
   * Pertanyaan minta rekomendasi atau pertanyaan biasa ("rekomendasi ss buat acne prone dong", "lengket tidak kak?", "waterproof gak?").
   * Hanya menyebut nama merek, varian, jenis UV filter, atau rutinitas pemakaian TANPA menyebutkan manfaat, keunggulan, atau keluhan (misal: "aku pakai wardah physical sunscreen", "1. physical sunscreen", "pakai skin aqua tutup putih kak", "2. chemical sunscreen: azarine").
   * Pernyataan deskriptif kondisi kulit sendiri tanpa menilai produk ("tipe kulitku berminyak dan acne prone"), atau topik di luar sunscreen (promo tiket bioskop, produk lain seperti liptint/bedak/toner tanpa membahas sunscreen).
- -1 (Negatif):
   * Keluhan standar, kurang cocok, kekurangan ringan-sedang (agak greasy/berminyak, sedikit oxidize/kusam, lumayan pricey/mahal, white cast/belang, kurang suka, bikin komedo/beruntusan/jerawat, perih di mata, packaging kurang nyaman).
   * Peringatan untuk menghindari suatu kandungan/format (misal: "hindari kandungan alkohol/fragrance").
- -2 (Sangat Negatif):
   * Keluhan berat, kekecewaan ekstrem, reaksi kulit serius (breakout parah/segaban-gaban, iritasi/gatal/perih banget, kusam oily parah, abu-abu kayak donat gula).
   * Ekspresi frustrasi kuat/kasar/kapok/trauma (misal: "kapok", "trauma", "zonk parah", "pr banget", "malah kusam njir", "kecil dan mahal", "nyesel beli").

Aturan Kritis:
1. Bedakan dengan teliti antara 0 (hanya menyebut nama produk/varian/pertanyaan) vs +1 (menyebutkan manfaat/keunggulan fitur atau negasi efek buruk).
2. Bukti repeat purchase / habis banyak tube / pakai bertahun-tahun WAJIB diberi skor +2.
3. Fokus hanya pada klausa `content` yang sedang dinilai.

[FEW-SHOT EXAMPLES]
Input:
[
  {"clause_id": "ex1", "content": "teksturnya ringan banget dan cepet meresap, sudah habis 5 tube holy grail aku!", "features": "Ringan / Lightweight; Mudah Meresap / Cepat Meresap"},
  {"clause_id": "ex2", "content": "semua varian wardah wudhu friendly dan gak bikin perih di mata", "features": "Waterproof / Tahan Air; Perih di Mata / Eye Stinging"},
  {"clause_id": "ex3", "content": "aku pakai labore physical sunscreen spf 35 kak", "features": "Tipe UV Filter; SPF & PA Rating"},
  {"clause_id": "ex4", "content": "guys rekomendasiin sunscreen yang gak bikin bruntusan buat oily acne prone dong", "features": "Bruntusan / Fungal Acne; Jerawatan / Breakout"},
  {"clause_id": "ex5", "content": "tapi sayangnya agak greasy dan lumayan pricey", "features": "Berminyak / Greasy; Harga Mahal / Overpriced"},
  {"clause_id": "ex6", "content": "zonk parah, bikin breakout segaban-gaban dan kusam oily parah kapok beli", "features": "Jerawatan / Breakout; Kusam / Oksidasi"}
]
Output:
{"results": [{"clause_id": "ex1", "score": 2}, {"clause_id": "ex2", "score": 1}, {"clause_id": "ex3", "score": 0}, {"clause_id": "ex4", "score": 0}, {"clause_id": "ex5", "score": -1}, {"clause_id": "ex6", "score": -2}]}

[OUTPUT FORMAT & SPECIFICATION]
- Balas HANYA dengan satu objek JSON valid tanpa markdown fence (```), tanpa penjelasan, dan tanpa teks tambahan.
- Struktur wajib: {"results": [{"clause_id": "<id_persis_input>", "score": <int_-2_sd_2>}]}
- Setiap `clause_id` pada input WAJIB muncul tepat satu kali di output dengan urutan yang sama."""

write_lock = threading.Lock()
stop_event = threading.Event()


class SentimentItem(BaseModel):
    clause_id: str = Field(description="ID unik klausa sesuai input.")
    score: int = Field(description="Skor sentimen integer: -2, -1, 0, 1, atau 2.")


class SentimentBatchResponse(BaseModel):
    results: List[SentimentItem]


def load_checkpoint(checkpoint_path: Path) -> dict:
    done = {}
    if not checkpoint_path.exists():
        return done
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = str(obj["clause_id"])
                score = int(obj["score"])
                if score in SCORE_TO_LABEL:
                    done[cid] = score
            except Exception:
                continue
    return done


def parse_llm_json(raw_text: str) -> dict:
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            text = text[start : end + 1]

    data = json.loads(text)
    parsed = {}
    for item in data.get("results", []):
        cid = str(item.get("clause_id", "")).strip()
        try:
            score = int(item.get("score"))
        except (TypeError, ValueError):
            continue
        if cid and score in SCORE_TO_LABEL:
            parsed[cid] = score
    return parsed


def process_batch(
    batch_idx: int,
    total_batches: int,
    batch_rows: list,
    api_key: str,
    model: str,
    checkpoint_path: Path,
    thinking_level: str = "low",
) -> tuple:
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=120_000))
    payload = [
        {
            "clause_id": str(r["clause_id"]),
            "content": str(r["content"]) if pd.notna(r["content"]) else "",
            "features": str(r["extracted_features"]) if pd.notna(r["extracted_features"]) else "",
        }
        for r in batch_rows
    ]
    expected_ids = {p["clause_id"] for p in payload}
    user_msg = f"Data ulasan:\n{json.dumps(payload, ensure_ascii=False)}"

    for attempt in range(1, 5):
        if stop_event.is_set():
            return batch_idx, 0, len(expected_ids)
        try:
            resp = client.models.generate_content(
                model=model,
                contents=user_msg,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=SentimentBatchResponse,
                    thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
                ),
            )
            raw_text = resp.text or ""
            parsed = parse_llm_json(raw_text)
            valid = {cid: sc for cid, sc in parsed.items() if cid in expected_ids}

            if valid:
                with write_lock:
                    with open(checkpoint_path, "a", encoding="utf-8") as f:
                        for cid, sc in valid.items():
                            f.write(json.dumps({"clause_id": cid, "score": sc}, ensure_ascii=False) + "\n")
                return batch_idx, len(valid), len(expected_ids)

            print(f"  [!] Batch {batch_idx}/{total_batches} attempt {attempt}: hasil JSON kosong.")
        except Exception as e:
            err = str(e)
            print(f"  [!] Batch {batch_idx}/{total_batches} attempt {attempt} error: {err[:220]}")
            err_low = err.lower()
            if any(k in err_low for k in ["api_key_invalid", "invalid api key", "permission_denied"]):
                print("  [!] Auth error terdeteksi, menghentikan proses...")
                stop_event.set()
                return batch_idx, 0, len(expected_ids)
            if "429" in err_low or "resource_exhausted" in err_low or "quota" in err_low:
                if "perday" in err_low or "per_day" in err_low or "daily" in err_low:
                    print("  [!] Kuota harian (RPD) habis, menghentikan proses dengan aman...")
                    stop_event.set()
                    return batch_idx, 0, len(expected_ids)
                wait_s = 15 * attempt
                print(f"  [*] Rate limit (RPM), menunggu {wait_s}s sebelum retry...")
                time.sleep(wait_s)
                continue
            time.sleep(3 * attempt)

    return batch_idx, 0, len(expected_ids)


def export_final_csv(df: pd.DataFrame, done_map: dict, output_csv: Path):
    out_df = df.copy()
    cids = out_df["clause_id"].astype(str)
    out_df["llm_sentiment_score"] = cids.map(done_map)
    out_df["llm_sentiment_label"] = out_df["llm_sentiment_score"].map(
        lambda x: SCORE_TO_LABEL[int(x)][0] if pd.notna(x) else None
    )
    out_df["llm_sentiment_polarity"] = out_df["llm_sentiment_score"].map(
        lambda x: SCORE_TO_LABEL[int(x)][1] if pd.notna(x) else None
    )
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")


def run_annotation(
    input_csv: str,
    output_csv: str,
    checkpoint_file: str,
    model: str,
    batch_size: int,
    workers: int,
    limit: int,
    delay: float = 0.0,
):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY belum diset di .env")

    in_path = Path(input_csv)
    out_path = Path(output_csv)
    ckpt_path = Path(checkpoint_file)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path, encoding="utf-8-sig", on_bad_lines="skip")
    done_map = load_checkpoint(ckpt_path)
    pending_df = df[~df["clause_id"].astype(str).isin(done_map)]
    if limit > 0:
        pending_df = pending_df.head(limit)

    print(f"[*] Model: {model}")
    print(f"[*] Input: {in_path} | Total: {len(df):,} | Checkpoint: {len(done_map):,} | Sisa: {len(pending_df):,}")

    if len(pending_df) > 0:
        records = pending_df[["clause_id", "content", "extracted_features"]].to_dict(orient="records")
        batches = [records[i : i + batch_size] for i in range(0, len(records), batch_size)]
        total_batches = len(batches)
        print(f"[*] Menjalankan {total_batches} batch (batch_size={batch_size}, workers={workers}, delay={delay}s)...")

        completed_rows = 0
        t0 = time.time()
        if workers == 1:
            for idx, b in enumerate(batches):
                if stop_event.is_set():
                    break
                b_t0 = time.time()
                b_idx, got, exp = process_batch(idx + 1, total_batches, b, api_key, model, ckpt_path)
                completed_rows += got
                elapsed = time.time() - t0
                print(f"  [+] Batch {b_idx}/{total_batches} selesai: {got}/{exp} | Total baru: {completed_rows:,} ({elapsed:.1f}s)")
                if delay > 0 and not stop_event.is_set() and idx + 1 < total_batches:
                    rem = delay - (time.time() - b_t0)
                    if rem > 0:
                        time.sleep(rem)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {
                    ex.submit(process_batch, idx + 1, total_batches, b, api_key, model, ckpt_path): idx + 1
                    for idx, b in enumerate(batches)
                }
                for fut in as_completed(futures):
                    b_idx, got, exp = fut.result()
                    completed_rows += got
                    elapsed = time.time() - t0
                    print(f"  [+] Batch {b_idx}/{total_batches} selesai: {got}/{exp} | Total baru: {completed_rows:,} ({elapsed:.1f}s)")

    final_map = load_checkpoint(ckpt_path)
    export_final_csv(df, final_map, out_path)
    print(f"\n[*] Selesai! Total teranotasi di checkpoint: {len(final_map):,}/{len(df):,}")
    print(f"[*] Output tersimpan di: {out_path.resolve()}")


if __name__ == "__main__":
    default_model = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model", type=str, default=default_model)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--delay", type=float, default=12.5)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    run_annotation(
        input_csv=args.input,
        output_csv=args.output,
        checkpoint_file=args.checkpoint,
        model=args.model,
        batch_size=args.batch_size,
        workers=args.workers,
        limit=args.limit,
        delay=args.delay,
    )
