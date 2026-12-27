"""Verify dataset integrity, split isolation, manifests, and Keras loading."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from dataset_loader import get_label_map, load_keras_datasets, load_manifest


def main() -> None:
    label_map = get_label_map()
    classes = label_map["classes"]
    print("Classes:", classes)

    all_df = load_manifest("all")
    train_df = load_manifest("train")
    val_df = load_manifest("val")
    test_df = load_manifest("test")
    unlabeled_df = load_manifest("unlabeled_predict")

    assert len(all_df) == len(train_df) + len(val_df) + len(test_df), "Manifest count mismatch"

    # Check every referenced file exists on disk
    missing = [p for p in all_df["abs_path"] if not Path(p).is_file()]
    assert not missing, f"Missing files: {missing[:5]}"
    missing_unlabeled = [p for p in unlabeled_df["abs_path"] if not Path(p).is_file()]
    assert not missing_unlabeled, f"Missing unlabeled files: {missing_unlabeled[:5]}"

    # Check zero SHA-256 leakage across splits
    train_shas = set(train_df["sha256"])
    val_shas = set(val_df["sha256"])
    test_shas = set(test_df["sha256"])
    assert not (train_shas & val_shas), "Train/val leakage detected"
    assert not (train_shas & test_shas), "Train/test leakage detected"
    assert not (val_shas & test_shas), "Val/test leakage detected"

    # Verify Keras image_dataset_from_directory can decode batches cleanly
    train_ds, val_ds, test_ds, ds_classes = load_keras_datasets(image_size=(224, 224), batch_size=32)
    assert ds_classes == classes

    for name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        images, labels = next(iter(ds.take(1)))
        print(f"{name} batch: images={images.shape}, dtype={images.dtype}, labels={labels.shape}")

    summary = {
        "total_labeled": len(all_df),
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "unlabeled_predict": len(unlabeled_df),
        "class_distribution": {
            split: df["class_name"].value_counts().to_dict()
            for split, df in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
        "leakage_verified_zero": True,
        "keras_batch_verified": True,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
