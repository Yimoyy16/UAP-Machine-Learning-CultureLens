"""Generate an Interactive Python Notebook (.ipynb) documenting the full ML workflow."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_DIR / "notebooks" / "model_training_and_evaluation.ipynb"


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    cells = [
        _md(
            "# Ujian Akhir Pembelajaran Mesin — Klasifikasi Gambar 4 Kelas\n"
            "**Laboratorium Informatika Universitas Muhammadiyah Malang (Modul v2.0)**\n\n"
            "Notebook ini mendokumentasikan alur lengkap mulai dari pemuatan dataset bersih (`34.125` gambar, 4 kelas), "
            "pelatihan **3 model Deep Learning** (`Custom CNN`, `MobileNetV2`, `ResNet50`), optimasi **Weighted Soft-Voting Ensemble**, "
            "hingga evaluasi pada *test set* (`3.413` gambar)."
        ),
        _code(
            "import json\n"
            "from pathlib import Path\n\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "PROJECT_DIR = Path('..').resolve()\n"
            "RESULTS_DIR = PROJECT_DIR / 'results'\n"
            "REPORTS_DIR = PROJECT_DIR / 'reports'"
        ),
        _md("## 1. Ringkasan Dataset & Stratified Split (80% / 10% / 10%)"),
        _code(
            "summary = json.loads((REPORTS_DIR / 'dataset_summary.json').read_text(encoding='utf-8'))\n"
            "print('Total gambar unik bersih:', summary['total_unique_labeled'])\n"
            "print('Duplikat identik dihapus:', summary['skipped_exact_duplicates'])\n"
            "print('Split totals:', summary['split_totals'])\n"
            "print('Kebocoran antar-split:', summary['leakage_check'])\n"
            "pd.DataFrame(summary['splits'])"
        ),
        _md(
            "## 2. Pelatihan & Evaluasi Model (`Custom CNN`, `MobileNetV2`, `ResNet50`, `Ensemble`)\n"
            "Skrip pelatihan penuh tersedia di `scripts/train_models.py`."
        ),
        _code(
            "# Untuk melatih ulang seluruh model:\n"
            "# !python ../scripts/train_models.py\n\n"
            "comp_df = pd.read_csv(RESULTS_DIR / 'model_comparison.csv')\n"
            "comp_df"
        ),
        _md("## 3. Visualisasi Kurva Training, Perbandingan Model, & Confusion Matrix"),
        _code(
            "display(Image(filename=str(RESULTS_DIR / 'charts' / 'model_comparison.png')))\n"
            "for model_key in ['custom_cnn', 'mobilenetv2', 'resnet50']:\n"
            "    display(Image(filename=str(RESULTS_DIR / 'charts' / f'{model_key}_history.png')))\n"
            "for model_key in ['custom_cnn', 'mobilenetv2', 'resnet50', 'ensemble']:\n"
            "    display(Image(filename=str(RESULTS_DIR / 'charts' / f'{model_key}_confusion_matrix.png')))"
        ),
        _md("## 4. Laporan Klasifikasi Per-Kelas (Weighted Ensemble)"),
        _code(
            "pd.read_csv(RESULTS_DIR / 'ensemble_classification_report.csv', index_col=0).round(4)"
        ),
        _md("## 5. Kalibrasi Detektor Out-of-Distribution (Tidak Cocok)"),
        _code(
            "# Kalibrasi PCA-128 Mahalanobis & Residual Norm (scripts/build_ood_detector.py)\n"
            "ood = np.load(PROJECT_DIR / 'models' / 'ood_stats.npz')\n"
            "print('Mahalanobis threshold (p99.7):', float(ood['maha_threshold'][0]))\n"
            "print('Residual norm threshold (p99.7):', float(ood['res_threshold'][0]))"
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated notebook: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
