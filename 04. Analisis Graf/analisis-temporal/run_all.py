import importlib


def main() -> None:
    steps = [
        "01_build_temporal_graphs",
        "02_export_gephi_gexf",
        "03_plot_temporal_analysis",
    ]
    for module_name in steps:
        print(f"Menjalankan {module_name}...")
        mod = importlib.import_module(module_name)
        mod.main()
    print("Pipeline analisis temporal selesai.")


if __name__ == "__main__":
    main()
