"""Reusable dataset loader for TensorFlow/Keras and CSV-based ML pipelines."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MANIFESTS_DIR = PROJECT_DIR / "manifests"


def get_label_map() -> dict:
    """Return class names and label mappings."""
    return json.loads((MANIFESTS_DIR / "label_map.json").read_text(encoding="utf-8"))


def load_manifest(split: str = "all") -> pd.DataFrame:
    """Load dataset manifest DataFrame for 'train', 'val', 'test', 'unlabeled_predict', or 'all'."""
    name = "all_samples.csv" if split == "all" else f"{split}.csv"
    df = pd.read_csv(MANIFESTS_DIR / name)
    df["abs_path"] = df["filepath"].apply(lambda p: str(PROJECT_DIR / p))
    return df


def load_keras_datasets(
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    seed: int = 42,
):
    """Load train, val, and test tf.data.Dataset objects via tf.keras.utils."""
    os.environ.setdefault("KERAS_HOME", str(PROJECT_DIR / ".keras"))
    import tensorflow as tf

    class_names = get_label_map()["classes"]
    common = {
        "labels": "inferred",
        "label_mode": "int",
        "class_names": class_names,
        "image_size": image_size,
        "batch_size": batch_size,
        "seed": seed,
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train", shuffle=True, **common
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val", shuffle=False, **common
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test", shuffle=False, **common
    )

    autotune = tf.data.AUTOTUNE
    return (
        train_ds.prefetch(autotune),
        val_ds.prefetch(autotune),
        test_ds.prefetch(autotune),
        class_names,
    )
