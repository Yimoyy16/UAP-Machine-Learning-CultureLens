"""Train, tune, compare, and ensemble 3 Deep Learning models on the cleaned dataset."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
os.environ.setdefault("KERAS_HOME", str(PROJECT_DIR / ".keras"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from dataset_loader import get_label_map, load_manifest

MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
CACHE_DIR = RESULTS_DIR / "cache"

SEED = 42
tf.keras.utils.set_random_seed(SEED)


def build_path_dataset(
    df: pd.DataFrame,
    image_size: tuple[int, int],
    batch_size: int,
    preprocess_fn,
    horizontal_flip: bool = False,
) -> tf.data.Dataset:
    """Create a deterministic batched tf.data.Dataset from a manifest DataFrame."""
    paths = df["abs_path"].tolist()
    labels = df["class_id"].astype("int32").tolist()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _load(path, label):
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, image_size, method="bilinear")
        if horizontal_flip:
            img = tf.image.flip_left_right(img)
        img = tf.cast(img, tf.float32)
        if preprocess_fn is not None:
            img = preprocess_fn(img)
        return img, label

    ds = ds.map(_load, num_parallel_calls=4)
    return ds.batch(batch_size).prefetch(2)


def build_cached_cnn_dataset(
    df: pd.DataFrame,
    cache_prefix: str,
    image_size: tuple[int, int] = (96, 96),
    batch_size: int = 128,
    shuffle: bool = False,
) -> tf.data.Dataset:
    """Disk-cache uint8 resized images so epochs 2..N require zero JPEG decoding and low RAM."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / cache_prefix
    done_flag = CACHE_DIR / f"{cache_prefix}.done"
    if not done_flag.exists():
        for p in CACHE_DIR.glob(f"{cache_prefix}*"):
            p.unlink(missing_ok=True)

    # Shuffle the DataFrame globally BEFORE caching so classes are uniformly mixed
    if shuffle:
        df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    paths = df["abs_path"].tolist()
    labels = df["class_id"].astype("int32").tolist()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _load_uint8(path, label):
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, image_size, method="bilinear")
        return tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8), label

    ds = ds.map(_load_uint8, num_parallel_calls=4)
    ds = ds.cache(str(cache_path))

    if not done_flag.exists():
        for _ in ds:
            pass
        done_flag.write_text("ok", encoding="utf-8")

    if shuffle:
        ds = ds.shuffle(buffer_size=4096, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=4)
    return ds.batch(batch_size).prefetch(2)


def extract_or_load_features(
    backbone_name: str,
    backbone_fn,
    preprocess_fn,
    manifests: dict[str, pd.DataFrame],
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Extract pooled ImageNet bottleneck features (plus flipped train view) with caching."""
    cache_file = CACHE_DIR / f"features_{backbone_name}.npz"
    if cache_file.exists():
        print(f"[{backbone_name}] Loading cached features from {cache_file}...", flush=True)
        data = np.load(cache_file)
        return {k: data[k] for k in data.files}

    print(f"[{backbone_name}] Building ImageNet feature extractor...", flush=True)
    backbone = backbone_fn(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
        pooling="avg",
    )
    backbone.trainable = False

    out: dict[str, np.ndarray] = {}
    for split_name in ("train", "val", "test"):
        df = manifests[split_name]
        ds = build_path_dataset(df, (224, 224), batch_size, preprocess_fn)
        t0 = time.perf_counter()
        feats = backbone.predict(ds, verbose=0).astype("float32")
        elapsed = time.perf_counter() - t0
        out[f"X_{split_name}"] = feats
        out[f"y_{split_name}"] = df["class_id"].to_numpy(dtype="int32")
        print(f"[{backbone_name}] {split_name}: {feats.shape} extracted in {elapsed:.1f}s", flush=True)

    ds_flip = build_path_dataset(
        manifests["train"], (224, 224), batch_size, preprocess_fn, horizontal_flip=True
    )
    t0 = time.perf_counter()
    out["X_train_flip"] = backbone.predict(ds_flip, verbose=0).astype("float32")
    print(f"[{backbone_name}] train_flip extracted in {time.perf_counter() - t0:.1f}s", flush=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, **out)
    del backbone
    tf.keras.backend.clear_session()
    gc.collect()
    return out


def build_classifier_head(
    feature_dim: int,
    num_classes: int,
    hidden_units: int,
    dropout_rate: float,
    l2_reg: float,
    learning_rate: float,
    label_smoothing: float = 0.05,
) -> tf.keras.Model:
    """Build a regularized MLP head for transfer learning."""
    reg = tf.keras.regularizers.l2(l2_reg)
    inputs = tf.keras.Input(shape=(feature_dim,), name="features")
    x = tf.keras.layers.BatchNormalization()(inputs)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.Dense(hidden_units, activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout_rate * 0.75)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", kernel_regularizer=reg)(x)

    model = tf.keras.Model(inputs, outputs)
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def train_transfer_head(
    model_key: str,
    feats: dict[str, np.ndarray],
    num_classes: int,
    hidden_units: int,
    dropout_rate: float,
    l2_reg: float,
    learning_rate: float,
    epochs: int = 25,
    batch_size: int = 128,
) -> tuple[int, pd.DataFrame, np.ndarray, np.ndarray]:
    """Train a tuned transfer-learning head with flip-augmented features."""
    X_train = np.concatenate([feats["X_train"], feats["X_train_flip"]], axis=0)
    y_train_idx = np.concatenate([feats["y_train"], feats["y_train"]], axis=0)
    y_train_oh = tf.keras.utils.to_categorical(y_train_idx, num_classes)

    X_val = feats["X_val"]
    y_val_oh = tf.keras.utils.to_categorical(feats["y_val"], num_classes)
    X_test = feats["X_test"]

    head = build_classifier_head(
        feature_dim=X_train.shape[1],
        num_classes=num_classes,
        hidden_units=hidden_units,
        dropout_rate=dropout_rate,
        l2_reg=l2_reg,
        learning_rate=learning_rate,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]

    print(f"[{model_key}] Training classification head on {len(X_train)} samples...", flush=True)
    history = head.fit(
        X_train,
        y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    hist_df = pd.DataFrame(history.history)
    hist_df.insert(0, "epoch", range(1, len(hist_df) + 1))
    hist_df.to_csv(RESULTS_DIR / f"{model_key}_history.csv", index=False)

    head_path = MODELS_DIR / f"{model_key}_head.keras"
    head.save(head_path)
    val_probs = head.predict(X_val, batch_size=256, verbose=0)
    test_probs = head.predict(X_test, batch_size=256, verbose=0)
    head_params = head.count_params()

    del head, X_train, y_train_oh
    tf.keras.backend.clear_session()
    gc.collect()
    return head_params, hist_df, val_probs, test_probs


def train_custom_cnn(
    manifests: dict[str, pd.DataFrame],
    num_classes: int,
    epochs: int = 8,
    batch_size: int = 128,
) -> tuple[int, pd.DataFrame, np.ndarray, np.ndarray, float]:
    """Train a 4-block SeparableConv2D Custom CNN from scratch at 96x96 with disk cache."""
    print("[custom_cnn] Preparing disk-cached 96x96 datasets...", flush=True)
    t_prep = time.perf_counter()
    train_ds = build_cached_cnn_dataset(manifests["train"], "cnn_train_96", (96, 96), batch_size, shuffle=True)
    val_ds = build_cached_cnn_dataset(manifests["val"], "cnn_val_96", (96, 96), batch_size, shuffle=False)
    test_ds = build_cached_cnn_dataset(manifests["test"], "cnn_test_96", (96, 96), batch_size, shuffle=False)
    print(f"[custom_cnn] Disk cache ready in {time.perf_counter() - t_prep:.1f}s", flush=True)

    inputs = tf.keras.Input(shape=(96, 96, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomZoom(0.1)(x)

    # First standard conv + 3 separable conv blocks for fast CPU training
    x = tf.keras.layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    for filters in (64, 128, 192):
        x = tf.keras.layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="custom_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        ),
    ]

    print("[custom_cnn] Training 4-block CNN from scratch (96x96)...", flush=True)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )

    hist_df = pd.DataFrame(history.history)
    hist_df.insert(0, "epoch", range(1, len(hist_df) + 1))
    hist_df.to_csv(RESULTS_DIR / "custom_cnn_history.csv", index=False)

    model.save(MODELS_DIR / "custom_cnn.keras")
    val_probs = model.predict(val_ds, verbose=0)

    t0 = time.perf_counter()
    test_probs = model.predict(test_ds, verbose=0)
    ms_per_img = ((time.perf_counter() - t0) * 1000.0) / len(manifests["test"])
    params = model.count_params()

    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return params, hist_df, val_probs, test_probs, ms_per_img


def measure_transfer_inference_ms(
    backbone_fn,
    preprocess_fn,
    head_path: Path,
    test_df: pd.DataFrame,
    sample_n: int = 128,
) -> float:
    """Measure real backbone + head inference latency in ms/image."""
    backbone = backbone_fn(
        include_top=False, weights="imagenet", input_shape=(224, 224, 3), pooling="avg"
    )
    head_model = tf.keras.models.load_model(head_path)
    sub_ds = build_path_dataset(test_df.head(sample_n), (224, 224), 32, preprocess_fn)
    for imgs, _ in sub_ds.take(1):
        _ = head_model(backbone(imgs, training=False), training=False)
    t0 = time.perf_counter()
    for imgs, _ in sub_ds:
        _ = head_model(backbone(imgs, training=False), training=False)
    ms = ((time.perf_counter() - t0) * 1000.0) / min(sample_n, len(test_df))
    del backbone, head_model
    tf.keras.backend.clear_session()
    gc.collect()
    return ms


def evaluate_model_predictions(
    model_key: str,
    display_name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    params_count: int,
    ms_per_img: float,
) -> dict:
    """Compute metrics, classification report, confusion matrix, and plot."""
    y_pred = np.argmax(probs, axis=1)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    report_dict = classification_report(
        y_true, y_pred, target_names=classes, output_dict=True, zero_division=0
    )
    pd.DataFrame(report_dict).T.to_csv(RESULTS_DIR / f"{model_key}_classification_report.csv")

    cm = confusion_matrix(y_true, y_pred)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        RESULTS_DIR / f"{model_key}_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=25, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix - {display_name}")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / f"{model_key}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    return {
        "model_key": model_key,
        "model_name": display_name,
        "test_accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1), 4),
        "total_params": int(params_count),
        "inference_ms_per_image": round(float(ms_per_img), 2),
    }


def plot_training_curves(histories: dict[str, pd.DataFrame]) -> None:
    """Save accuracy & loss curves for all trained models."""
    for key, df in histories.items():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(df["epoch"], df["accuracy"], marker="o", label="Train")
        axes[0].plot(df["epoch"], df["val_accuracy"], marker="s", label="Val")
        axes[0].set_title(f"{key} - Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(df["epoch"], df["loss"], marker="o", label="Train")
        axes[1].plot(df["epoch"], df["val_loss"], marker="s", label="Val")
        axes[1].set_title(f"{key} - Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(CHARTS_DIR / f"{key}_history.png", dpi=150)
        plt.close(fig)


def plot_comparison_chart(comp_df: pd.DataFrame) -> None:
    """Save model comparison bar chart."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(comp_df))
    w = 0.35
    ax.bar(x - w / 2, comp_df["test_accuracy"] * 100, width=w, label="Accuracy (%)", color="#1f77b4")
    ax.bar(x + w / 2, comp_df["f1_macro"] * 100, width=w, label="F1-Score Macro (%)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["model_name"], rotation=15, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Skor (%)")
    ax.set_title("Perbandingan Kinerja Model pada Test Set (3.413 Gambar)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (acc, f1) in enumerate(zip(comp_df["test_accuracy"], comp_df["f1_macro"])):
        ax.text(i - w / 2, acc * 100 + 1.2, f"{acc*100:.2f}%", ha="center", fontsize=8)
        ax.text(i + w / 2, f1 * 100 + 1.2, f"{f1*100:.2f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


def optimize_ensemble_weights(
    y_val: np.ndarray,
    val_probs_list: list[np.ndarray],
) -> tuple[list[float], float]:
    """Grid-search soft-voting weights on validation set to maximize accuracy."""
    best_acc = -1.0
    best_weights = [0.0, 0.5, 0.5]
    steps = np.linspace(0.0, 1.0, 21)
    p_cnn, p_mob, p_res = val_probs_list

    for w_cnn in (0.0, 0.05, 0.1, 0.15, 0.2):
        for w_mob in steps:
            w_res = round(1.0 - w_cnn - w_mob, 4)
            if w_res < -1e-6:
                continue
            w_res = max(0.0, w_res)
            blend = w_cnn * p_cnn + w_mob * p_mob + w_res * p_res
            acc = accuracy_score(y_val, np.argmax(blend, axis=1))
            if acc > best_acc:
                best_acc = acc
                best_weights = [float(w_cnn), float(w_mob), float(w_res)]

    return best_weights, float(best_acc)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    label_map = get_label_map()
    classes = label_map["classes"]
    num_classes = len(classes)

    manifests = {s: load_manifest(s) for s in ("train", "val", "test")}
    y_val = manifests["val"]["class_id"].to_numpy(dtype="int32")
    y_test = manifests["test"]["class_id"].to_numpy(dtype="int32")

    # 1. MobileNetV2 Transfer Learning
    mob_feats = extract_or_load_features(
        "mobilenetv2",
        tf.keras.applications.MobileNetV2,
        tf.keras.applications.mobilenet_v2.preprocess_input,
        manifests,
    )
    mob_head_params, mob_hist, mob_val_probs, mob_test_probs = train_transfer_head(
        "mobilenetv2",
        mob_feats,
        num_classes=num_classes,
        hidden_units=256,
        dropout_rate=0.35,
        l2_reg=1e-4,
        learning_rate=8e-4,
    )
    del mob_feats
    gc.collect()

    # 2. ResNet50 Transfer Learning
    res_feats = extract_or_load_features(
        "resnet50",
        tf.keras.applications.ResNet50,
        tf.keras.applications.resnet50.preprocess_input,
        manifests,
    )
    res_head_params, res_hist, res_val_probs, res_test_probs = train_transfer_head(
        "resnet50",
        res_feats,
        num_classes=num_classes,
        hidden_units=384,
        dropout_rate=0.40,
        l2_reg=1e-4,
        learning_rate=6e-4,
    )
    del res_feats
    gc.collect()

    # 3. Custom CNN (Baseline from scratch, disk-cached 96x96)
    cnn_params, cnn_hist, cnn_val_probs, cnn_test_probs, cnn_ms = train_custom_cnn(
        manifests, num_classes=num_classes, epochs=5, batch_size=128
    )

    # 4. Weighted Soft-Voting Ensemble (accuracy improvement)
    weights, val_ens_acc = optimize_ensemble_weights(
        y_val, [cnn_val_probs, mob_val_probs, res_val_probs]
    )
    w_cnn, w_mob, w_res = weights
    ens_test_probs = w_cnn * cnn_test_probs + w_mob * mob_test_probs + w_res * res_test_probs
    print(f"[ensemble] Tuned weights (CNN, MobileNetV2, ResNet50) = {weights}, val_acc = {val_ens_acc:.4f}", flush=True)

    # Measure real inference latency on test sample
    mob_ms = measure_transfer_inference_ms(
        tf.keras.applications.MobileNetV2,
        tf.keras.applications.mobilenet_v2.preprocess_input,
        MODELS_DIR / "mobilenetv2_head.keras",
        manifests["test"],
    )
    res_ms = measure_transfer_inference_ms(
        tf.keras.applications.ResNet50,
        tf.keras.applications.resnet50.preprocess_input,
        MODELS_DIR / "resnet50_head.keras",
        manifests["test"],
    )
    ens_ms = cnn_ms + mob_ms + res_ms

    mob_total_params = 2_257_984 + mob_head_params
    res_total_params = 23_587_712 + res_head_params

    metrics = [
        evaluate_model_predictions(
            "custom_cnn", "Custom CNN (From Scratch)", y_test, cnn_test_probs, classes, cnn_params, cnn_ms
        ),
        evaluate_model_predictions(
            "mobilenetv2", "MobileNetV2 (Transfer Learning)", y_test, mob_test_probs, classes, mob_total_params, mob_ms
        ),
        evaluate_model_predictions(
            "resnet50", "ResNet50 (Transfer Learning)", y_test, res_test_probs, classes, res_total_params, res_ms
        ),
        evaluate_model_predictions(
            "ensemble", "Weighted Ensemble (Soft Voting)", y_test, ens_test_probs, classes, cnn_params + mob_total_params + res_total_params, ens_ms
        ),
    ]

    comp_df = pd.DataFrame(metrics)
    comp_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    plot_training_curves({"custom_cnn": cnn_hist, "mobilenetv2": mob_hist, "resnet50": res_hist})
    plot_comparison_chart(comp_df)

    ensemble_cfg = {
        "weights": {"custom_cnn": w_cnn, "mobilenetv2": w_mob, "resnet50": w_res},
        "val_accuracy": round(val_ens_acc, 4),
        "classes": classes,
        "head_configs": {
            "mobilenetv2": {"input_size": [224, 224], "head_path": "models/mobilenetv2_head.keras"},
            "resnet50": {"input_size": [224, 224], "head_path": "models/resnet50_head.keras"},
            "custom_cnn": {"input_size": [96, 96], "model_path": "models/custom_cnn.keras"},
        },
    }
    (MODELS_DIR / "ensemble_config.json").write_text(json.dumps(ensemble_cfg, indent=2), encoding="utf-8")

    np.savez_compressed(
        RESULTS_DIR / "test_predictions.npz",
        y_test=y_test,
        custom_cnn=cnn_test_probs.astype("float32"),
        mobilenetv2=mob_test_probs.astype("float32"),
        resnet50=res_test_probs.astype("float32"),
        ensemble=ens_test_probs.astype("float32"),
    )

    print("\n=== FINAL TEST COMPARISON ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
