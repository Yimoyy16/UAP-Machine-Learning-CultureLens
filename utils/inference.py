"""Model loading, OOD detection, and single-image inference utilities for Streamlit."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("KERAS_HOME", str(PROJECT_DIR / ".keras"))

MODELS_DIR = PROJECT_DIR / "models"
MANIFESTS_DIR = PROJECT_DIR / "manifests"

CLASS_DISPLAY = {
    "architecture": "Architecture (Arsitektur)",
    "art_and_culture": "Art & Culture (Seni & Budaya)",
    "food_and_drinks": "Food & Drinks (Makanan & Minuman)",
    "travel_and_adventure": "Travel & Adventure (Wisata & Petualangan)",
}


def load_ensemble_config() -> dict:
    return json.loads((MODELS_DIR / "ensemble_config.json").read_text(encoding="utf-8"))


def load_ood_stats() -> dict | None:
    ood_path = MODELS_DIR / "ood_stats.npz"
    if not ood_path.exists():
        return None
    raw = np.load(ood_path)
    return {k: raw[k] for k in raw.files}


def load_custom_cnn_model():
    import tensorflow as tf

    model = tf.keras.models.load_model(MODELS_DIR / "custom_cnn.keras")
    gc.collect()
    return model


def load_mobilenet_models() -> tuple:
    import tensorflow as tf

    backbone = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(224, 224, 3), pooling="avg"
    )
    head = tf.keras.models.load_model(MODELS_DIR / "mobilenetv2_head.keras")
    gc.collect()
    return backbone, head


def load_resnet_models() -> tuple:
    import tensorflow as tf

    backbone = tf.keras.applications.ResNet50(
        include_top=False, weights="imagenet", input_shape=(224, 224, 3), pooling="avg"
    )
    head = tf.keras.models.load_model(MODELS_DIR / "resnet50_head.keras")
    gc.collect()
    return backbone, head


def load_all_models() -> dict:
    """Load Custom CNN, MobileNetV2, ResNet50 (backbones + heads), and OOD stats."""
    custom_cnn = load_custom_cnn_model()
    mob_backbone, mob_head = load_mobilenet_models()
    res_backbone, res_head = load_resnet_models()
    ood_stats = load_ood_stats()

    gc.collect()
    return {
        "custom_cnn": custom_cnn,
        "mob_backbone": mob_backbone,
        "mob_head": mob_head,
        "res_backbone": res_backbone,
        "res_head": res_head,
        "ood_stats": ood_stats,
    }


def _to_rgb_array(pil_img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    rgb = pil_img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype="float32")


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _compute_ood_metrics(
    res_feat_mean: np.ndarray | None,
    mob_feat_mean: np.ndarray | None,
    ood_stats: dict | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute Mahalanobis distance and PCA residual norm in feature space."""
    if ood_stats is None or res_feat_mean is None or mob_feat_mean is None:
        return None, None, None, None

    x_cat = np.hstack([_l2_norm(res_feat_mean), _l2_norm(mob_feat_mean)]).astype("float32")
    x_centered = x_cat - ood_stats["pca_mean"]
    z = x_centered @ ood_stats["pca_components"].T
    recon = z @ ood_stats["pca_components"] + ood_stats["pca_mean"]
    res_norm = float(np.linalg.norm(x_cat - recon, axis=1)[0])

    means = ood_stats["class_means"]
    prec = ood_stats["prec_matrix"]
    dists = [
        float(np.sum(((z - means[c]) @ prec) * (z - means[c]), axis=1)[0])
        for c in range(means.shape[0])
    ]
    maha_dist = float(np.sqrt(min(dists)))
    maha_thr = float(ood_stats["maha_threshold"][0])
    res_thr = float(ood_stats["res_threshold"][0])
    return maha_dist, res_norm, maha_thr, res_thr


def _forward_with_tta(
    pil_img: Image.Image,
    size: tuple[int, int],
    forward_fn,
    use_tta: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    arr = _to_rgb_array(pil_img, size)
    if not use_tta:
        batch = np.expand_dims(arr, axis=0)
        probs, feats = forward_fn(batch)
        return probs[0], (feats if feats is not None else None)
    flipped = np.fliplr(arr)
    batch = np.stack([arr, flipped], axis=0)
    probs, feats = forward_fn(batch)
    feat_mean = np.mean(feats, axis=0, keepdims=True) if feats is not None else None
    return np.mean(probs, axis=0), feat_mean


def predict_image(
    pil_img: Image.Image,
    models: dict,
    ensemble_cfg: dict,
    selected_model: str = "ensemble",
    use_tta: bool = True,
    conf_threshold: float = 0.80,
    use_ood_guard: bool = True,
) -> dict:
    """Run inference using whichever models are provided in `models`, plus OOD check."""
    import tensorflow as tf

    classes = ensemble_cfg["classes"]
    weights = ensemble_cfg["weights"]
    by_model: dict[str, dict] = {}

    p_cnn = None
    p_mob = None
    f_mob = None
    p_res = None
    f_res = None

    if "custom_cnn" in models and models["custom_cnn"] is not None:
        cnn_size = tuple(int(d) for d in models["custom_cnn"].input_shape[1:3])

        def _run_cnn(batch: np.ndarray) -> tuple[np.ndarray, None]:
            probs = models["custom_cnn"](batch, training=False).numpy()
            return probs, None

        t0 = time.perf_counter()
        p_cnn, _ = _forward_with_tta(pil_img, cnn_size, _run_cnn, use_tta)
        by_model["custom_cnn"] = {"probs": p_cnn, "latency_ms": (time.perf_counter() - t0) * 1000.0}

    if "mob_backbone" in models and models["mob_backbone"] is not None:

        def _run_mob(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            x = tf.keras.applications.mobilenet_v2.preprocess_input(batch.copy())
            feats = models["mob_backbone"](x, training=False).numpy()
            probs = models["mob_head"](feats, training=False).numpy()
            return probs, feats

        t1 = time.perf_counter()
        p_mob, f_mob = _forward_with_tta(pil_img, (224, 224), _run_mob, use_tta)
        by_model["mobilenetv2"] = {"probs": p_mob, "latency_ms": (time.perf_counter() - t1) * 1000.0}

    if "res_backbone" in models and models["res_backbone"] is not None:

        def _run_res(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            x = tf.keras.applications.resnet50.preprocess_input(batch.copy())
            feats = models["res_backbone"](x, training=False).numpy()
            probs = models["res_head"](feats, training=False).numpy()
            return probs, feats

        t2 = time.perf_counter()
        p_res, f_res = _forward_with_tta(pil_img, (224, 224), _run_res, use_tta)
        by_model["resnet50"] = {"probs": p_res, "latency_ms": (time.perf_counter() - t2) * 1000.0}

    if p_mob is not None and p_res is not None:
        w_cnn = weights["custom_cnn"] if p_cnn is not None else 0.0
        p_ens = (
            (w_cnn * p_cnn if p_cnn is not None else 0.0)
            + weights["mobilenetv2"] * p_mob
            + weights["resnet50"] * p_res
        )
        ens_lat = by_model["mobilenetv2"]["latency_ms"] + by_model["resnet50"]["latency_ms"]
        if "custom_cnn" in by_model:
            ens_lat += by_model["custom_cnn"]["latency_ms"]
        by_model["ensemble"] = {"probs": p_ens, "latency_ms": ens_lat}

    if selected_model not in by_model:
        raise ValueError(f"Model '{selected_model}' belum dimuat untuk inferensi.")

    active_probs = by_model[selected_model]["probs"]
    top_idx = int(np.argmax(active_probs))
    confidence = float(active_probs[top_idx])

    maha_dist, res_norm, maha_thr, res_thr = _compute_ood_metrics(
        f_res, f_mob, models.get("ood_stats")
    )

    rejection_reasons: list[str] = []
    if use_ood_guard:
        if confidence < conf_threshold:
            rejection_reasons.append(
                f"Confidence model ({confidence * 100:.1f}%) di bawah ambang batas kelayakan ({conf_threshold * 100:.0f}%)."
            )
        if p_mob is not None and p_res is not None:
            mob_idx = int(np.argmax(p_mob))
            res_idx = int(np.argmax(p_res))
            mob_conf = float(p_mob[mob_idx])
            res_conf = float(p_res[res_idx])
            if mob_idx != res_idx and (confidence < 0.90 or min(mob_conf, res_conf) < 0.65):
                rejection_reasons.append(
                    f"Model utama tidak sepakat (MobileNetV2: {classes[mob_idx]} {mob_conf * 100:.1f}% vs ResNet50: {classes[res_idx]} {res_conf * 100:.1f}%)."
                )
            if min(mob_conf, res_conf) < 0.55 and selected_model in ("ensemble", "mobilenetv2", "resnet50"):
                rejection_reasons.append(
                    f"Keyakinan salah satu backbone terlalu rendah ({min(mob_conf, res_conf) * 100:.1f}%)."
                )
        if maha_dist is not None and maha_thr is not None and maha_dist > maha_thr:
            rejection_reasons.append(
                f"Jarak fitur visual ({maha_dist:.2f}) berada di luar distribusi 4 kelas yang dilatih (batas ≤ {maha_thr:.2f})."
            )
        if res_norm is not None and res_thr is not None and res_norm > res_thr:
            rejection_reasons.append(
                f"Pola visual berada di luar sub-ruang fitur domain budaya (residual {res_norm:.3f} > {res_thr:.3f})."
            )

    is_match = len(rejection_reasons) == 0

    return {
        "classes": classes,
        "predicted_class": classes[top_idx],
        "predicted_display": CLASS_DISPLAY.get(classes[top_idx], classes[top_idx]),
        "confidence": confidence,
        "is_match": is_match,
        "status_label": CLASS_DISPLAY.get(classes[top_idx], classes[top_idx]) if is_match else "Tidak Cocok (Di Luar 4 Kelas Target)",
        "rejection_reasons": rejection_reasons,
        "ood_metrics": {
            "maha_distance": round(maha_dist, 3) if maha_dist is not None else None,
            "maha_threshold": round(maha_thr, 3) if maha_thr is not None else None,
            "residual_norm": round(res_norm, 4) if res_norm is not None else None,
            "residual_threshold": round(res_thr, 4) if res_thr is not None else None,
        },
        "active_probs": active_probs.tolist(),
        "by_model": {
            k: {
                "probs": v["probs"].tolist(),
                "predicted_class": classes[int(np.argmax(v["probs"]))],
                "confidence": float(np.max(v["probs"])),
                "latency_ms": round(v["latency_ms"], 1),
            }
            for k, v in by_model.items()
        },
    }
