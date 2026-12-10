import os
import re
import io
import json
import pandas as pd

# ==============================================================================
# KONFIGURASI PATH FILE (MODUL 1 - SALAMY)
# ==============================================================================
INPUT_CSV_PATH = "data/reviews_clauses_llm.csv"
TAXONOMY_JSON_PATH = "features_taxonomy.json"
OUTPUT_CSV_PATH = "data/clauses_features_sentiment.csv"

# ==============================================================================
# 1. ORIENTASI POLARITAS DASAR SETIAP FITUR TAKSONOMI (+1, 0, -1)
# ==============================================================================
# +1 : Fitur bernilai keunggulan/kepuasan positif secara bawaan
# -1 : Fitur bernilai keluhan/efek samping negatif secara bawaan (kecuali dinegasikan)
#  0 : Fitur deskriptif/atribut netral (bergantung pada kata opini di klausa)
FEATURE_BASE_POLARITY = {
    # Category 1: Sensory and Texture
    "Tekstur Watery / Cair": 0,
    "Tekstur Gel": 0,
    "Tekstur Creamy / Lotion": 0,
    "Tekstur Serum": 0,
    "Ringan / Lightweight": 1,
    "Berat / Dempul": -1,
    "Mudah Meresap / Cepat Meresap": 1,
    "Lama Meresap": -1,
    "Mudah Diblend / Diratakan": 1,
    "Susah Diblend / Seret": -1,
    "Melembapkan / Hydrating": 1,
    "Tidak Lengket": 1,
    "Sticky / Lengket": -1,
    "Berminyak / Greasy": -1,
    "Pilling / Peeling": -1,
    "Nyaman di Kulit": 1,

    # Category 2: Skin Finish and Visual
    "White Cast": -1,
    "No White Cast": 1,
    "Tone-Up Effect": 1,
    "Tinted / Coverage": 1,
    "Matte Finish / Oil Control": 1,
    "Dewy / Glowing Finish": 1,
    "Kusam / Oksidasi": -1,

    # Category 3: Skin Reaction and Tolerance
    "Jerawatan / Breakout": -1,
    "Bruntusan / Fungal Acne": -1,
    "Komedo / Pore Clogging": -1,
    "Non-Comedogenic / Aman Pori": 1,
    "Iritasi / Kemerahan & Gatal": -1,
    "Sensasi Panas / Sunburn": -1,
    "Perih di Mata / Eye Stinging": -1,
    "Kulit Kering Ketarik / Mengelupas": -1,
    "Soothing / Calming": 1,

    # Category 4: Wearability and Performance
    "Luntur / Meleleh": -1,
    "Sweatproof / Tahan Keringat": 1,
    "Waterproof / Tahan Air": 1,
    "Under-Makeup Friendly": 1,
    "Reapply Friendly": 1,
    "Efek Gerah / Sumuk": -1,

    # Category 5: Protection and Ingredients
    "SPF & PA Rating": 1,
    "Tipe UV Filter": 0,
    "Kandungan Alkohol": 0,
    "Kandungan Parfum / Fragrance": 0,
    "Active Skincare Ingredients": 1,

    # Category 6: Packaging and Value
    "Kemasan Pump": 0,
    "Kemasan Tube / Botol": 0,
    "Kemasan Spray / Mist": 0,
    "Kemasan Stick / Roll On": 0,
    "Kemasan Cushion / Compact": 0,
    "Higienis": 1,
    "Kebocoran / Kerusakan Kemasan": -1,
    "Travel Friendly / Praktis": 1,
    "Harga Murah / Terjangkau": 1,
    "Harga Mahal / Overpriced": -1,
    "Isi Hemat / Awet & Ukuran Besar": 1,
    "Cepat Habis / Boros": -1,
}

# ==============================================================================
# 2. KAMUS LEKSIKON OPINI, NEGASI, DAN PENGUAT INTENSITAS (ID & EN/INDLISH)
# ==============================================================================
POSITIVE_OPINION_WORDS = [
    # Bahasa Indonesia
    "bagus", "baik", "cocok", "suka", "cinta", "nyaman", "enak", "mantap", "mantul",
    "rekomen", "recommended", "worth", "terbaik", "juara", "andalan", "favorit",
    "aman", "ampuh", "efektif", "membantu", "lembut", "halus", "segar", "cerah",
    "glowing", "flawless", "ramah", "hemat", "awet", "praktis", "higienis", "puas",
    "repurchase", "approved", "sukak", "luv", "pw", "the best", "top", "oke", "ok",
    # English / Indlish
    "good", "great", "best", "love", "loved", "loving", "like", "nice", "amazing",
    "awesome", "perfect", "favorite", "favourite", "holy grail", "hg", "comfortable",
    "comfy", "smooth", "gentle", "safe", "effective", "worth it", "affordable",
    "recommend", "works well", "suits", "hydrating", "soothing", "calming", "fresh"
]

NEGATIVE_OPINION_WORDS = [
    # Bahasa Indonesia
    "jelek", "buruk", "parah", "zonk", "kecewa", "nyesel", "menyesal", "kapok",
    "benci", "gak suka", "ga suka", "enggak suka", "tidak suka", "gak cocok",
    "ga cocok", "enggak cocok", "tidak cocok", "kurang cocok", "kurang suka",
    "mahal", "kemahalan", "overpriced", "boros", "lengket", "pliket", "berminyak",
    "kusam", "kusem", "abu-abu", "belang", "perih", "pedih", "panas", "gatal",
    "gatel", "iritasi", "jerawatan", "breakout", "bruntusan", "komedoan", "dempul",
    "berat", "sumpek", "gerah", "sumuk", "luntur", "longsor", "bocor", "rusak",
    "bau", "menyengat", "nyengat", "pilling", "mengelupas", "ketarik", "susah",
    "sulit", "ribet", "lama", "basah", "becek", "minyak", "mengganggu", "ganggu",
    # English / Indlish
    "bad", "worst", "terrible", "horrible", "hate", "hated", "dislike", "disappointed",
    "regret", "waste", "expensive", "overpriced", "sticky", "greasy", "oily", "heavy",
    "stuffy", "dull", "ashy", "sting", "stings", "stinging", "burn", "burns", "burning",
    "itchy", "irritation", "irritating", "breakout", "breakouts", "clogs", "clogging",
    "peeling", "patchy", "cakey", "uncomfortable", "annoying", "awful", "weird"
]

# Pre-compile regex negasi & intensifier untuk eksekusi cepat
NEGATION_REGEX = re.compile(
    r"\b(tidak|tak|tiada|tanpa|bukan|gak|ga|enggak|engga|nggak|ngga|gk|kagak|kaga|"
    r"anti|bebas|minim|kurang|no|not|non|never|without|doesn't|don't|didn't|isn't|aren't|won't|free)\b",
    re.IGNORECASE
)

INTENSIFIER_REGEX = re.compile(
    r"\b(banget|bgt|bgtt+|parah|pol|poll+|sangat|super|benar-benar|bener-bener|bener2|"
    r"beneran|amat|terlalu|kelewatan|gila|juara|terbaik|terburuk|maksimal|total|"
    r"sekali|kali|sumpah|asli|mantul|holy grail|hg|the best|top tier|auto|cinta mati|"
    r"zonk parah|so much|so good|so bad|extremely|really|very|too|insanely|absolutely|"
    r"totally|completely|highly|best|worst|ever|at all|way too|ultra|most)\b|10/10|100%|1000%",
    re.IGNORECASE
)

# Pre-compile daftar kata opini positif dan negatif
COMPILED_POS_OPINIONS = [
    (w, re.compile(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", re.IGNORECASE))
    for w in POSITIVE_OPINION_WORDS
]
COMPILED_NEG_OPINIONS = [
    (w, re.compile(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", re.IGNORECASE))
    for w in NEGATIVE_OPINION_WORDS
]


def load_clauses_csv_safely(input_path):
    """
    Membaca file CSV klausa sekaligus memperbaiki baris yang tidak sengaja
    menyatu tanpa enter (newline) saat proses penggabungan data Threads & X
    (misal pada baris 28258: '...0.08d1c975a5aa9c56e_c1,...').
    """
    with open(input_path, "r", encoding="utf-8", errors="replace") as f:
        raw_text = f.read()

    # Pisahkan baris yang menempel antara angka desimal kolom views (misal 0.0)
    # dengan clause_id baru (16 karakter hex diikuti _c1 / _c2)
    fixed_text = re.sub(
        r"(\d+\.\d+)([0-9a-f]{16}_c\d+,)",
        r"\1\n\2",
        raw_text
    )
    return pd.read_csv(io.StringIO(fixed_text), on_bad_lines="warn")


def load_taxonomy_index(taxonomy_path):
    """
    Memuat features_taxonomy.json dan mengurutkan seluruh keyword berdasarkan
    panjang karakter secara menurun (Longest-Phrase-First) agar frasa spesifik/negasi
    seperti 'enggak murah' atau 'tidak lengket' diekstraksi lebih dulu dan tidak
    bocor ke kata dasar 'murah' atau 'lengket'.
    """
    with open(taxonomy_path, "r", encoding="utf-8") as f:
        taxonomy = json.load(f)

    keyword_entries = []
    feature_to_category = {}

    for category_name, features in taxonomy.get("categories", {}).items():
        for feat_obj in features:
            feature_name = feat_obj["feature_name"]
            feature_to_category[feature_name] = category_name
            for kw in feat_obj.get("keywords", []):
                kw_clean = kw.strip().lower()
                if not kw_clean:
                    continue
                pattern = re.compile(r"(?<![a-z0-9])" + re.escape(kw_clean) + r"(?![a-z0-9])", re.IGNORECASE)
                keyword_entries.append({
                    "keyword": kw_clean,
                    "length": len(kw_clean),
                    "feature_name": feature_name,
                    "category": category_name,
                    "pattern": pattern
                })

    # Urutkan dari frasa terpanjang ke terpendek (Longest-Phrase-First)
    keyword_entries.sort(key=lambda x: x["length"], reverse=True)
    return keyword_entries, feature_to_category


def is_negated_in_context(text_lower, match_start, matched_keyword):
    """
    Mengecek apakah keyword yang ditemukan sudah mengandung kata negasi di dalamnya
    ATAU didahului oleh kata negasi dalam jendela 3 kata sebelum posisi keyword.
    """
    if NEGATION_REGEX.search(matched_keyword):
        return True

    window_start = max(0, match_start - 25)
    preceding_text = text_lower[window_start:match_start]
    tokens = preceding_text.strip().split()[-3:]
    preceding_snippet = " ".join(tokens)
    if NEGATION_REGEX.search(preceding_snippet):
        return True

    return False


def extract_features_from_clause(text, keyword_entries):
    """
    Mengekstraksi fitur taksonomi dari satu klausa menggunakan algoritma
    Longest-Phrase-First dan Character Span Masking.
    """
    if not isinstance(text, str) or not text.strip():
        return [], [], [], 0

    text_lower = text.lower()
    occupied_mask = [False] * len(text_lower)

    extracted_features = []
    extracted_categories = []
    matched_keywords = []
    feature_polarity_sum = 0

    for entry in keyword_entries:
        kw_text = entry["keyword"]
        # Fast C-level substring filter sebelum regex word-boundary
        if kw_text not in text_lower:
            continue

        for match in entry["pattern"].finditer(text_lower):
            start, end = match.span()
            # Lewati jika rentang karakter ini sudah diambil oleh frasa yang lebih panjang
            if any(occupied_mask[start:end]):
                continue

            # Tandai rentang karakter sebagai sudah terpakai (Span Masking)
            for idx in range(start, end):
                occupied_mask[idx] = True

            feat_name = entry["feature_name"]
            cat_name = entry["category"]

            base_pol = FEATURE_BASE_POLARITY.get(feat_name, 0)
            negated = is_negated_in_context(text_lower, start, kw_text)

            # Penanganan Negasi pada Atribut Negatif sesuai Bab II Landasan Teori:
            # Jika fitur masalah tunggal (misal 'Perih di Mata', 'Kusam / Oksidasi',
            # 'Jerawatan / Breakout', 'Pilling / Peeling') didahului negasi
            # (misal 'tidak perih di mata', 'gak bikin kusam'), maka bernilai Positif (+1)
            if base_pol == -1 and negated:
                if feat_name in [
                    "Pilling / Peeling", "Kusam / Oksidasi", "Jerawatan / Breakout",
                    "Bruntusan / Fungal Acne", "Iritasi / Kemerahan & Gatal",
                    "Sensasi Panas / Sunburn", "Perih di Mata / Eye Stinging",
                    "Efek Gerah / Sumuk", "Kandungan Alkohol", "Kandungan Parfum / Fragrance"
                ]:
                    effective_pol = 1
                else:
                    effective_pol = -1
            elif base_pol == 1 and negated:
                if "uncomfortable" in kw_text or "hate" in kw_text or "longsor" in kw_text:
                    effective_pol = -1
                else:
                    effective_pol = 1
            else:
                effective_pol = base_pol

            feature_polarity_sum += effective_pol

            if feat_name not in extracted_features:
                extracted_features.append(feat_name)
            if cat_name not in extracted_categories:
                extracted_categories.append(cat_name)
            matched_keywords.append(f"{feat_name} ({kw_text})")

    return extracted_features, extracted_categories, matched_keywords, feature_polarity_sum


def compute_lexical_opinion_score(text):
    """
    Menghitung skor opini leksikal tambahan dari kata sifat positif/negatif umum
    di dalam klausa (dengan mempertimbangkan negasi lokal).
    """
    if not isinstance(text, str) or not text.strip():
        return 0

    text_lower = text.lower()
    score = 0

    for neg_word, pat in COMPILED_NEG_OPINIONS:
        if neg_word not in text_lower:
            continue
        for m in pat.finditer(text_lower):
            if is_negated_in_context(text_lower, m.start(), neg_word) and not any(
                n in neg_word for n in ["gak", "ga ", "enggak", "tidak", "kurang"]
            ):
                score += 1
            else:
                score -= 1

    for pos_word, pat in COMPILED_POS_OPINIONS:
        if pos_word not in text_lower:
            continue
        for m in pat.finditer(text_lower):
            if is_negated_in_context(text_lower, m.start(), pos_word):
                score -= 1
            else:
                score += 1

    return score


def has_lexical_intensifier(text):
    """
    Mendeteksi apakah klausa memuat kata penguat intensitas (seperti 'banget',
    'parah', 'super', 'benar-benar', 'pol', 'extremely', dll).
    """
    if not isinstance(text, str) or not text.strip():
        return False
    return bool(INTENSIFIER_REGEX.search(text))


def main():
    # Fallback lokasi file otomatis jika dijalankan dari folder berbeda
    input_candidates = [
        INPUT_CSV_PATH,
        "reviews_clauses_llm.csv",
        os.path.expanduser("~/Downloads/reviews_clauses_llm.csv"),
        r"C:\Users\PANJI PRASETYO\Downloads\reviews_clauses_llm.csv"
    ]
    input_path = next((p for p in input_candidates if os.path.exists(p)), INPUT_CSV_PATH)

    taxonomy_candidates = [
        TAXONOMY_JSON_PATH,
        os.path.join("data", "features_taxonomy.json"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "features_taxonomy.json"),
        os.path.expanduser("~/Downloads/features_taxonomy.json")
    ]
    taxonomy_path = next((p for p in taxonomy_candidates if os.path.exists(p)), TAXONOMY_JSON_PATH)

    print(f"[1/4] Memuat kamus taksonomi fitur dari: {taxonomy_path}")
    keyword_entries, _ = load_taxonomy_index(taxonomy_path)
    print(f"      Total entri variasi keyword terindeks: {len(keyword_entries)} frasa")

    print(f"[2/4] Membaca dataset klausa dari: {input_path}")
    df = load_clauses_csv_safely(input_path)
    print(f"      Total baris klausa: {len(df):,}")

    # ==========================================================================
    # HITUNG DOMINASI LIKES PER POSTINGAN (SOCIAL ENGAGEMENT CONSENSUS)
    # ==========================================================================
    # Komentar dianggap mendominasi likes di postingan tersebut apabila:
    # 1. Jumlah likes >= kuartil atas (persentil ke-85 seluruh dataset, min 3 likes), DAN
    # 2. Likes klausa tersebut >= 50% dari nilai likes tertinggi pada post_id yang sama
    df["likes_clean"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0)
    post_max_likes = df.groupby("post_id")["likes_clean"].transform("max")
    global_likes_q85 = max(3.0, float(df["likes_clean"].quantile(0.85)))

    likes_dominant_flags = (
        (df["likes_clean"] >= global_likes_q85) &
        (post_max_likes > 0) &
        (df["likes_clean"] >= 0.5 * post_max_likes)
    ).tolist()

    # ==========================================================================
    # EKSTRAKSI FITUR & KLASIFIKASI SENTIMEN BERINTENSITAS
    # ==========================================================================
    print("[3/4] Mengekstraksi fitur taksonomi & mengklasifikasikan sentimen klausa...")

    extracted_features_col = []
    extracted_categories_col = []
    matched_keywords_col = []
    feature_count_col = []
    sentiment_label_col = []
    sentiment_score_col = []
    sentiment_polarity_col = []
    intensifier_source_col = []

    contents = df["content"].fillna("").astype(str).tolist()

    for idx, text in enumerate(contents):
        feats, cats, kws, feat_pol_sum = extract_features_from_clause(text, keyword_entries)
        lex_pol_score = compute_lexical_opinion_score(text)

        # Gabungkan sinyal polaritas fitur taksonomi (bobot utama) & kata opini umum
        total_raw_polarity = (feat_pol_sum * 2) + lex_pol_score

        if total_raw_polarity > 0:
            base_direction = 1
        elif total_raw_polarity < 0:
            base_direction = -1
        else:
            base_direction = 0

        # Cek penguat intensitas dari Keyword dan Dominasi Likes
        kw_intense = has_lexical_intensifier(text)
        likes_intense = likes_dominant_flags[idx]

        if kw_intense and likes_intense:
            int_source = "Keyword & Likes"
            is_intense = True
        elif kw_intense:
            int_source = "Keyword"
            is_intense = True
        elif likes_intense:
            int_source = "Likes_Dominance"
            is_intense = True
        else:
            int_source = "None"
            is_intense = False

        # Pemetaan ke 5 label sentimen (Sangat Positif, Positif, Netral, Negatif, Sangat Negatif)
        if base_direction == 1:
            polarity_group = "Positif"
            if is_intense or total_raw_polarity >= 4:
                sent_label = "Sangat Positif"
                sent_score = 2
            else:
                sent_label = "Positif"
                sent_score = 1
        elif base_direction == -1:
            polarity_group = "Negatif"
            if is_intense or total_raw_polarity <= -4:
                sent_label = "Sangat Negatif"
                sent_score = -2
            else:
                sent_label = "Negatif"
                sent_score = -1
        else:
            polarity_group = "Netral"
            sent_label = "Netral"
            sent_score = 0
            int_source = "None"

        extracted_features_col.append("; ".join(feats))
        extracted_categories_col.append("; ".join(cats))
        matched_keywords_col.append("; ".join(kws))
        feature_count_col.append(len(feats))
        sentiment_label_col.append(sent_label)
        sentiment_score_col.append(sent_score)
        sentiment_polarity_col.append(polarity_group)
        intensifier_source_col.append(int_source)

    # Hapus kolom bantuan sementara
    df.drop(columns=["likes_clean"], inplace=True)

    # Tambahkan kolom hasil ekstraksi Modul 1
    df["extracted_features"] = extracted_features_col
    df["extracted_categories"] = extracted_categories_col
    df["matched_keywords"] = matched_keywords_col
    df["feature_count"] = feature_count_col
    df["sentiment_label"] = sentiment_label_col
    df["sentiment_score"] = sentiment_score_col
    df["sentiment_polarity"] = sentiment_polarity_col
    df["intensifier_trigger"] = intensifier_source_col

    # Pastikan direktori output tersedia
    out_dir = os.path.dirname(OUTPUT_CSV_PATH)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"[4/4] Selesai! File output berhasil disimpan ke: {OUTPUT_CSV_PATH}")

    # Ringkasan Statistik Hasil Ekstraksi
    print("\n=== RINGKASAN DISTRIBUSI SENTIMEN KLAUSA ===")
    print(df["sentiment_label"].value_counts())
    print(f"\nTotal klausa yang memuat >= 1 fitur taksonomi: {(df['feature_count'] >= 1).sum():,} ({(df['feature_count'] >= 1).mean()*100:.1f}%)")
    print(f"Total klausa ko-okurensi (>= 2 fitur dalam 1 klausa): {(df['feature_count'] >= 2).sum():,} ({(df['feature_count'] >= 2).mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
