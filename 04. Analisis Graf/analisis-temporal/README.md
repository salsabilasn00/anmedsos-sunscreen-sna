# Analisis Temporal (April–Oktober 2026)

Struktur modul:
- `config.py` — konfigurasi path (`../../data/sunscreen_clauses_final_3polarity.csv` dan `output/`), periode 7 bulan, `LOUVAIN_SEED = 42`, dan palet warna.
- `graph_utils.py` — pembangun graf *co-occurrence*, 4 metrik sentralitas (`weighted_degree`, `closeness`, `betweenness`, `eigenvector`), deteksi komunitas Louvain, PMI, serta ekspor GEXF 1.3.
- `01_build_temporal_graphs.py` — membangun seluruh tabel CSV metrik untuk graf homogeneous, per sentimen (`G+`, `G0`, `G-`), dan heterogeneous.
- `02_export_gephi_gexf.py` — mengekspor file `.gexf` dinamis dan bulanan untuk visualisasi di Gephi.
- `03_plot_temporal_analysis.py` — membuat grafik struktur makro, bump chart sentralitas, perbandingan per sentimen, dan heatmap PMI 3 polaritas.
- `run_all.py` — menjalankan seluruh pipeline (`01` -> `02` -> `03`).
- `output/` — seluruh hasil CSV, file `.gexf` Gephi, dan gambar grafik analisis.

## Cara Menjalankan
```bash
pip install pandas numpy networkx matplotlib seaborn openpyxl scikit-learn
python run_all.py
```
