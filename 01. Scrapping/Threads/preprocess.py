import re
import json
from pathlib import Path
from typing import Dict, Any
import pandas as pd

CONFIG_FILE = Path("config.json")
SLANG_DICT_FILE = Path("slang_dict.json")

DEFAULT_SLANG_JSON = {
    "description": "Kamus normalisasi slang Twitter Indonesia dan domain skincare/sunscreen",
    "version": "1.1",
    "slang_map": {
        "ss": "sunscreen", "sc": "sunscreen", "sunblok": "sunscreen", "sunblock": "sunscreen",
        "sunscren": "sunscreen", "suncren": "sunscreen", "sunscreenya": "sunscreen nya",
        "sunscreennya": "sunscreen nya", "feelsnya": "teksturnya", "finishnya": "finish nya",
        "bgt": "banget", "bgtt": "banget", "bgtz": "banget", "bgtss": "banget", "bgtu": "begitu",
        "tp": "tapi", "tpi": "tapi", "tapiy": "tapi", "tapinya": "tapi",
        "gak": "tidak", "ga": "tidak", "ngga": "tidak", "nggak": "tidak", "ndak": "tidak",
        "tdk": "tidak", "kagak": "tidak", "enggak": "tidak", "g": "tidak", "gk": "tidak",
        "udh": "sudah", "uda": "sudah", "udah": "sudah", "sdh": "sudah", "dah": "sudah",
        "krn": "karena", "krna": "karena", "karna": "karena", "coz": "karena",
        "kalo": "kalau", "klo": "kalau", "kl": "kalau", "klu": "kalau",
        "dr": "dari", "dri": "dari", "yg": "yang", "yng": "yang",
        "dgn": "dengan", "dg": "dengan", "sm": "sama", "sma": "sama",
        "bikin": "membuat", "bikinn": "membuat", "nyerep": "meresap", "nyerap": "meresap",
        "cepet": "cepat", "cepett": "cepat", "cpt": "cepat", "minyakan": "berminyak",
        "jerawatan": "berjerawat", "bruntusan": "beruntusan", "bruntus": "beruntusan",
        "jumbo": "ukuran besar", "gentong": "ukuran besar", "gede": "besar", "bogel": "ukuran kecil",
        "kemasan": "packaging", "abis": "habis", "abiss": "habis", "dapet": "dapat", "dpt": "dapat",
        "pake": "pakai", "pkai": "pakai", "pakek": "pakai", "make": "memakai", "makenya": "memakainya",
        "bener": "benar", "bnr": "benar", "beneran": "benar", "mayan": "lumayan",
        "gampang": "mudah", "gmpng": "mudah", "nemuin": "menemukan", "nemu": "menemukan",
        "diaku": "di aku", "daku": "di aku", "bisaa": "bisa", "bisaaa": "bisa",
        "amannn": "aman", "bagusss": "bagus", "bagussss": "bagus", "seger": "segar",
        "blm": "belum", "belom": "belum", "lom": "belum", "emang": "memang", "emng": "memang",
        "drpd": "daripada", "mending": "lebih baik", "tbtb": "tiba-tiba",
        "gt": "begitu", "gitu": "begitu", "gituloh": "begitu", "jd": "jadi", "jdi": "jadi",
        "bbrp": "beberapa", "beberap": "beberapa", "wangi": "aroma", "wanginya": "aromanya",
        "satset": "praktis", "jajan": "beli", "nyoba": "mencoba", "cobaa": "coba",
        "muka": "wajah", "mukak": "wajah", "pedih": "perih", "bangettt": "banget",
        "bangetttt": "banget", "suka bgt": "sangat suka", "glowyyyy": "glowing", "glowy": "glowing",
        "abu2": "abu-abu", "abu": "abu-abu", "whitecast": "white cast", "toneup": "tone up",
        "worthit": "sepadan", "worth": "sepadan", "greasy": "berminyak", "oil": "minyak",
        "oily": "berminyak", "dry": "kering", "acne": "jerawat", "sensitive": "sensitif",
        "plg": "paling", "rekomend": "rekomendasi", "rekomen": "rekomendasi", "rekom": "rekomendasi",
        "racun": "rekomendasi", "ngeracunin": "merekomendasikan", "repurchase": "beli ulang",
        "beli lg": "beli lagi", "tekstur": "tekstur", "lengket": "lengket", "ngelupas": "mengelupas",
        "peeling": "pilling", "daki": "pilling", "dakian": "pilling", "overpriced": "terlalu mahal",
        "affordable": "terjangkau", "murce": "murah", "mehil": "mahal", "mehong": "mahal",
        "kusam": "kusam", "oxidize": "oksidasi", "oksidize": "oksidasi", "awet": "tahan lama",
        "tahan": "tahan lama", "adem": "menenangkan", "sejuk": "menenangkan",
        "soothing": "menenangkan", "calming": "menenangkan", "cooling": "sensasi dingin",
        "lg": "lagi", "gini": "begini", "giniii": "begini", "simpen": "simpan", "medok": "tebal",
        "kek": "seperti", "si": "sih", "alcohol-free": "bebas alkohol", "22nya": "dua-duanya",
        "2in1": "two in one", "pgn": "pengen", "pgen": "pengen",
        "nyampah": "buang sampah", "nyampah2": "buang sampah"
    }
}


def load_slang_dictionary(filepath: Path = SLANG_DICT_FILE) -> Dict[str, str]:
    if not filepath.exists():
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_SLANG_JSON, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Otomatis membuat file '{filepath.name}' di folder kamu!")
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("slang_map", {})


class TextPreprocessor:
    def __init__(self, slang_map: Dict[str, str]):
        self.slang_map = slang_map
        self.emoji_pattern = re.compile(
            r"[\U00010000-\U0010ffff]|[\u2600-\u27bf]|[\u2300-\u23ff]|[\u2b50-\u2b55]|[\u200d\ufe0f\u2026\u2022]",
            flags=re.UNICODE
        )
        self.emoticon_pattern = re.compile(
            r"(?::\)+|:\(+|;\)+|;\(+|:d|:p|:o|:v|:\/|:\\|:\'\(|:\'\)|<3|\bxd\b|=d|=p|8\)|8d|:\)\)+|:\(\(+|\b:\)\b|\b:\(\b)",
            flags=re.IGNORECASE
        )
        self.protected_words = {"ss", "free", "saat", "maaf", "keadaan", "agree", "coffee"}
        self.phrase_map = {k: v for k, v in self.slang_map.items() if " " in k}
        self.single_word_map = {k: v for k, v in self.slang_map.items() if " " not in k}

    def de_elongate(self, word: str) -> str:
        if any(char.isdigit() for char in word):
            return word
        w_lower = word.lower()
        if len(word) <= 2 or w_lower in self.protected_words:
            return word
        w = re.sub(r"([a-zA-Z])\1{2,}", r"\1", word)
        if len(w) > 3:
            w = re.sub(r"([b-df-hj-np-tv-z])\1+$", r"\1", w, flags=re.IGNORECASE)
            w = re.sub(r"([aiuoy])\1+$", r"\1", w, flags=re.IGNORECASE)
        return w

    def clean(self, text: Any) -> str:
        if pd.isna(text) or not str(text).strip():
            return ""
        t = str(text)
        t = re.sub(r"https?://\s*", "https://", t, flags=re.IGNORECASE)
        t = re.sub(r"https?://\S+", " ", t, flags=re.IGNORECASE)
        t = re.sub(r"\b(?:s\.shopee\.co\.id|shopee\.co\.id|tokopedia\.com|tiktok\.com|x\.com|twitter\.com|threads\.com|threads\.net|t\.co|bit\.ly)/\S*", " ", t, flags=re.IGNORECASE)
        t = re.sub(r"/?[\w_]+/(?:status|post)/\S+", " ", t, flags=re.IGNORECASE)
        t = t.lower()
        t = re.sub(r"@[\w_.]+", " ", t)
        t = re.sub(r"[\r\n\t\xa0\ufeff\u2026\u2022]+", " ", t)
        t = self.emoji_pattern.sub(" ", t)
        t = self.emoticon_pattern.sub(" ", t)
        t = re.sub(r"[\.]{2,}", " ", t)
        t = re.sub(r"[,]{2,}", " ", t)
        t = re.sub(r"[!]{2,}", " ", t)
        t = re.sub(r"[\?]{2,}", " ", t)
        t = re.sub(r"[~]{1,}", " ", t)
        t = re.sub(r"-nya\b", " nya", t)
        t = re.sub(r"-ku\b", " ku", t)
        t = re.sub(r"-mu\b", " mu", t)
        t = re.sub(r"-lah\b", " lah", t)
        t = re.sub(r"-kah\b", " kah", t)
        t = re.sub(r"[^\w\s-]", " ", t)
        t = re.sub(r"\s+-\s+", " ", t)
        t = re.sub(r"-{2,}", " ", t)

        for phrase, replacement in self.phrase_map.items():
            pattern = r"\b" + re.escape(phrase) + r"\b"
            t = re.sub(pattern, replacement, t)

        words = t.split()
        normalized_words = []
        for w in words:
            clean_w = self.de_elongate(w)
            norm_w = self.single_word_map.get(clean_w, clean_w)
            normalized_words.append(norm_w)

        t = " ".join(normalized_words)
        return re.sub(r"\s+", " ", t).strip()


def run_preprocessing():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    out_dir = Path(cfg.get("output_dir", "data"))
    slang_map = load_slang_dictionary(SLANG_DICT_FILE)
    preprocessor = TextPreprocessor(slang_map)

    for kw in cfg.get("keywords", []):
        slug = re.sub(r"[^a-z0-9]+", "_", kw.lower()).strip("_")
        in_post = out_dir / f"post_{slug}.csv"
        in_comm = out_dir / f"comment_{slug}.csv"
        out_post = out_dir / f"post_{slug}_clean.csv"
        out_comm = out_dir / f"comment_{slug}_clean.csv"

        if in_post.exists():
            df_p = pd.read_csv(in_post, encoding="utf-8-sig")
            df_p["content"] = df_p["content"].apply(preprocessor.clean)
            df_p.to_csv(out_post, index=False, encoding="utf-8-sig")
            print(f"✅ [SUKSES] -> {out_post.name} ({len(df_p)} baris)")

        if in_comm.exists():
            df_c = pd.read_csv(in_comm, encoding="utf-8-sig")
            if len(df_c) > 0:
                df_c["content"] = df_c["content"].apply(preprocessor.clean)
            df_c.to_csv(out_comm, index=False, encoding="utf-8-sig")
            print(f"✅ [SUKSES] -> {out_comm.name} ({len(df_c)} baris)")


if __name__ == "__main__":
    run_preprocessing()
