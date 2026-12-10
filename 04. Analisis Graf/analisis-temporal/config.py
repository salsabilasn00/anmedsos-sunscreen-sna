from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = REPO_ROOT / "data" / "sunscreen_clauses_final_3polarity.csv"

OUT_TEMPORAL = BASE_DIR / "output"
OUT_PER_SENTIMENT = OUT_TEMPORAL / "per_sentiment"
OUT_HETEROGENEOUS = OUT_TEMPORAL / "heterogeneous"

MONTHS = [
    ("2026-04", "2026-04-01", "2026-04-30"),
    ("2026-05", "2026-05-01", "2026-05-31"),
    ("2026-06", "2026-06-01", "2026-06-30"),
    ("2026-07", "2026-07-01", "2026-07-31"),
    ("2026-08", "2026-08-01", "2026-08-31"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-31"),
]
MONTH_LABELS = [m[0] for m in MONTHS]

POLARITIES = ["Positif", "Netral", "Negatif"]
POLARITY_SCORE = {"Negatif": -1, "Netral": 0, "Positif": 1}

MIN_CLAUSES_PER_MONTH = 500
MIN_MENTION_PMI = 20
LOUVAIN_SEED = 42

SENTIMENT_HEX = {
    "Positif": "#16A34A",
    "Netral": "#475569",
    "Negatif": "#DC2626",
}

COMM_PALETTE_RGB = [
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (148, 103, 189),
    (214, 39, 40),
    (23, 190, 207),
    (227, 119, 194),
    (188, 189, 34),
    (140, 86, 75),
    (127, 127, 127),
]

SENTIMENT_RGB = {
    "Positif": (22, 163, 74),
    "Netral": (100, 116, 139),
    "Negatif": (220, 38, 38),
}
