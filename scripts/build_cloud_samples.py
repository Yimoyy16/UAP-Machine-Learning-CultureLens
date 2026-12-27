"""Create a lightweight curated image sample pack for GitHub & Streamlit Community Cloud.

Includes:
- 15 labeled test samples per class (60 total) for Tab 1 'Sampel Uji Terlabel (Test Split)'
- 6 samples per class for train and val (48 total) for Tab 3 'Galeri Sampel Dataset Bersih'
- First 6 misclassified test images per model for Tab 2 'Error Analysis'
"""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
from dataset_loader import load_manifest

CLOUD_DIR = PROJECT_DIR / "data" / "cloud_samples"
MANIFESTS_DIR = PROJECT_DIR / "manifests"
RESULTS_DIR = PROJECT_DIR / "results"
MAX_SIDE = 512


def _save_web_copy(src: Path, dst: Path) -> tuple[int, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if max(w, h) > MAX_SIDE:
            rgb.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        rgb.save(dst, format="JPEG", quality=88, optimize=True)
        return rgb.size


def main() -> None:
    if CLOUD_DIR.exists():
        shutil.rmtree(CLOUD_DIR)
    CLOUD_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    added_keys: set[tuple[str, str]] = set()

    def _add_row(split: str, rec) -> None:
        orig_rel = rec["filepath"]  # e.g. data/test/architecture/arch_xxx.jpg
        src = PROJECT_DIR / orig_rel
        if not src.is_file():
            return
        key = (split, orig_rel)
        if key in added_keys:
            return
        added_keys.add(key)

        cls = rec["class_name"]
        stem = Path(orig_rel).stem
        cloud_rel = f"data/cloud_samples/{split}/{cls}/{stem}.jpg"
        w, h = _save_web_copy(src, PROJECT_DIR / cloud_rel)
        rows.append(
            {
                "filepath": cloud_rel,
                "original_filepath": orig_rel,
                "split": split,
                "class_name": cls,
                "class_id": int(rec["class_id"]),
                "width": w,
                "height": h,
                "format": "JPEG",
            }
        )

    # 1. Gallery & labeled test samples per class
    per_class_quota = {"train": 6, "val": 6, "test": 15}
    for split, limit in per_class_quota.items():
        df = load_manifest(split)
        for cls in sorted(df["class_name"].unique()):
            sub = df[df["class_name"] == cls].head(limit)
            for _, rec in sub.iterrows():
                _add_row(split, rec)

    # 2. First 6 misclassified test images per model for Tab 2 Error Analysis
    pred_npz = RESULTS_DIR / "test_predictions.npz"
    if pred_npz.exists():
        preds = np.load(pred_npz)
        y_true = preds["y_test"]
        test_df = load_manifest("test")
        for model_key in ("custom_cnn", "mobilenetv2", "resnet50", "ensemble"):
            if model_key not in preds:
                continue
            y_pred = np.argmax(preds[model_key], axis=1)
            mis_idx = np.where(y_true != y_pred)[0][:6]
            for idx in mis_idx:
                _add_row("test", test_df.iloc[int(idx)])

    out_csv = MANIFESTS_DIR / "cloud_samples.csv"
    fieldnames = [
        "filepath",
        "original_filepath",
        "split",
        "class_name",
        "class_id",
        "width",
        "height",
        "format",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total_kb = sum(p.stat().st_size for p in CLOUD_DIR.rglob("*") if p.is_file()) / 1024.0
    print(f"Created {len(rows)} cloud samples in {CLOUD_DIR} ({total_kb:.1f} KB total)")


if __name__ == "__main__":
    main()
