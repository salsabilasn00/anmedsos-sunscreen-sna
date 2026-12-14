# Analisis Jaringan Co-Occurrence Fitur Sunscreen Lokal

Repository kode sumber, dataset final berlabel sentimen, hasil validasi, dan keluaran analisis jaringan (statis & temporal) untuk proyek akhir Analisis Media Sosial.

## Struktur Direktori

- `data/`
  - `sunscreen_clauses_final_3polarity.csv` — dataset final 28.336 klausa ulasan sunscreen lokal (X & Threads) yang sudah diekstraksi 55 fitur produk dan diberi label sentimen 3 polaritas (Positif, Netral, Negatif) menggunakan Gemini.
- `01. Scrapping/`
  - `X/` — script pengambilan data ulasan dari X (`auth.py`, `login_manual.py`, `scraper.py`, `config.json`).
  - `Threads/` — script pengambilan data ulasan & komentar dari Threads (`scraper.py`, `data_comment.py`, `split_data.py`, `preprocess.py`, `config.json`, `slang_dict.json`).
- `02. Preprocessing & Extraction/` — normalisasi teks, kamus taksonomi 55 fitur (`features_taxonomy.json`), dan ekstraksi fitur (`preprocess.py`, `extract_features_sentiment.py`).
- `03. Pelabelan dan Validasi LLM/`
  - Script anotasi sentimen 3 polaritas (`llm_sentiment_gemini_imbo.py`, `prompt_anot_llm_v2.txt`) dan validasi Fleiss' Kappa serta evaluasi F1 (`validasi_fleiss_kappa_dan_eval_gemini.py`).
  - `output_validasi/` — Ground Truth 1.000 sampel (Fleiss' Kappa = 0,9323), laporan F1 & Cohen's Kappa Gemini (Weighted F1 = 0,8817), serta confusion matrix.
- `04. Analisis Graf/`
  - `gephi-non-temporal/` — script pembangun graf statis (`build_non_temporal_graphs.py`), output CSV sentralitas/komunitas/PMI (`output/`), file Gephi, dan visualisasi jaringan non-temporal.
  - `analisis-temporal/` — pipeline modular analisis jaringan temporal April–Oktober 2026 (homogeneous, per sentimen, dan heterogeneous), dilengkapi `output/` berisi seluruh tabel CSV metrik, file `.gexf` Gephi, dan grafik visualisasi.

## Menjalankan Analisis Temporal

```bash
pip install pandas numpy networkx matplotlib seaborn openpyxl scikit-learn
cd "04. Analisis Graf/analisis-temporal"
python run_all.py
```
