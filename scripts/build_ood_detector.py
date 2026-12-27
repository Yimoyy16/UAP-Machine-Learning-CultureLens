"""Calibrate and save Out-of-Distribution (OOD) detector statistics from cached training features."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
os.environ.setdefault("KERAS_HOME", str(PROJECT_DIR / ".keras"))

import numpy as np
from sklearn.decomposition import PCA

RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def main() -> None:
    res_npz = np.load(RESULTS_DIR / "cache" / "features_resnet50.npz")
    mob_npz = np.load(RESULTS_DIR / "cache" / "features_mobilenetv2.npz")

    X_tr_r, y_tr = res_npz["X_train"], res_npz["y_train"]
    X_va_r = res_npz["X_val"]
    X_tr_m = mob_npz["X_train"]
    X_va_m = mob_npz["X_val"]

    X_tr_cat = np.hstack([_l2_norm(X_tr_r), _l2_norm(X_tr_m)]).astype("float32")
    X_va_cat = np.hstack([_l2_norm(X_va_r), _l2_norm(X_va_m)]).astype("float32")

    print("Fitting randomized PCA-128 on concatenated features...", flush=True)
    pca = PCA(n_components=128, svd_solver="randomized", random_state=42)
    Z_tr = pca.fit_transform(X_tr_cat).astype("float32")
    Z_va = pca.transform(X_va_cat).astype("float32")

    num_classes = int(y_tr.max()) + 1
    means = np.stack([Z_tr[y_tr == c].mean(axis=0) for c in range(num_classes)]).astype("float32")
    centered = Z_tr - means[y_tr]
    cov = np.cov(centered, rowvar=False) + 1e-3 * np.eye(128, dtype="float32")
    prec = np.linalg.inv(cov).astype("float32")

    # Compute Mahalanobis distance & PCA residual norm on validation set
    recon_va = pca.inverse_transform(Z_va)
    val_res_norm = np.linalg.norm(X_va_cat - recon_va, axis=1)
    dists = [np.sum(((Z_va - means[c]) @ prec) * (Z_va - means[c]), axis=1) for c in range(num_classes)]
    val_maha = np.sqrt(np.min(np.stack(dists, axis=1), axis=1))

    maha_p997 = float(np.percentile(val_maha, 99.7))
    res_p997 = float(np.percentile(val_res_norm, 99.7))

    out_path = MODELS_DIR / "ood_stats.npz"
    np.savez_compressed(
        out_path,
        pca_mean=pca.mean_.astype("float32"),
        pca_components=pca.components_.astype("float32"),
        class_means=means,
        prec_matrix=prec,
        maha_threshold=np.array([maha_p997], dtype="float32"),
        res_threshold=np.array([res_p997], dtype="float32"),
    )
    print(f"Saved OOD stats to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)
    print(f"Calibrated thresholds -> maha_p997={maha_p997:.3f}, res_p997={res_p997:.4f}", flush=True)


if __name__ == "__main__":
    main()
