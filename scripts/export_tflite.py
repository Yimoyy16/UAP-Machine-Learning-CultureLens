"""Export Custom CNN, MobileNetV2, and ResNet50 to lightweight FP16 TFLite models."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
os.environ.setdefault("KERAS_HOME", str(PROJECT_DIR / ".keras"))

import numpy as np
import tensorflow as tf

MODELS_DIR = PROJECT_DIR / "models"


def _build_clean_custom_cnn_inference(trained_cnn: tf.keras.Model) -> tf.keras.Model:
    """Rebuild Custom CNN without training-only RandomFlip/RandomZoom ops for pure TFLite builtins."""
    inputs = tf.keras.Input(shape=trained_cnn.input_shape[1:], name="image")
    x = inputs
    for layer in trained_cnn.layers[1:]:
        if isinstance(layer, (tf.keras.layers.RandomFlip, tf.keras.layers.RandomZoom)):
            continue
        x = layer(x)
    return tf.keras.Model(inputs, x, name="custom_cnn_infer")


def _build_transfer_multi_output(backbone_fn, preprocess_fn, head_path: Path, name: str) -> tf.keras.Model:
    """Combine preprocess + ImageNet backbone + trained head into one model returning (probs, feats)."""
    backbone = backbone_fn(
        include_top=False, weights="imagenet", input_shape=(224, 224, 3), pooling="avg"
    )
    backbone.trainable = False
    head = tf.keras.models.load_model(head_path)

    inputs = tf.keras.Input(shape=(224, 224, 3), dtype=tf.float32, name="image")
    x = preprocess_fn(inputs)
    feats = backbone(x, training=False)
    probs = head(feats, training=False)
    return tf.keras.Model(inputs=inputs, outputs={"probs": probs, "feats": feats}, name=name)


def _convert_fp16(model: tf.keras.Model, out_path: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()
    out_path.write_bytes(tflite_bytes)
    print(f"Exported {out_path.name}: {len(tflite_bytes) / (1024 * 1024):.2f} MB", flush=True)


def main() -> None:
    cnn_raw = tf.keras.models.load_model(MODELS_DIR / "custom_cnn.keras")
    cnn_infer = _build_clean_custom_cnn_inference(cnn_raw)
    _convert_fp16(cnn_infer, MODELS_DIR / "custom_cnn.tflite")

    mob_infer = _build_transfer_multi_output(
        tf.keras.applications.MobileNetV2,
        tf.keras.applications.mobilenet_v2.preprocess_input,
        MODELS_DIR / "mobilenetv2_head.keras",
        "mobilenetv2_infer",
    )
    _convert_fp16(mob_infer, MODELS_DIR / "mobilenetv2.tflite")

    res_infer = _build_transfer_multi_output(
        tf.keras.applications.ResNet50,
        tf.keras.applications.resnet50.preprocess_input,
        MODELS_DIR / "resnet50_head.keras",
        "resnet50_infer",
    )
    _convert_fp16(res_infer, MODELS_DIR / "resnet50.tflite")

    # Verify parity on a random test input between Keras and TFLite
    sample = np.random.default_rng(42).uniform(0, 255, size=(1, 224, 224, 3)).astype("float32")
    sample_cnn = np.random.default_rng(42).uniform(0, 255, size=(1, 96, 96, 3)).astype("float32")

    for name, keras_m, tflite_path, inp in [
        ("custom_cnn", cnn_infer, MODELS_DIR / "custom_cnn.tflite", sample_cnn),
        ("mobilenetv2", mob_infer, MODELS_DIR / "mobilenetv2.tflite", sample),
        ("resnet50", res_infer, MODELS_DIR / "resnet50.tflite", sample),
    ]:
        interp = tf.lite.Interpreter(model_path=str(tflite_path))
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        interp.set_tensor(in_det["index"], inp)
        interp.invoke()
        out_dets = interp.get_output_details()
        if isinstance(keras_m.output, dict):
            k_out = keras_m(inp, training=False)["probs"].numpy()
            t_outs = {d["name"]: interp.get_tensor(d["index"]) for d in out_dets}
            # Match probs tensor (shape (1, 4))
            p_tensor = [v for v in t_outs.values() if v.shape[-1] == 4][0]
            diff = float(np.max(np.abs(k_out - p_tensor)))
        else:
            k_out = keras_m(inp, training=False).numpy()
            p_tensor = interp.get_tensor(out_dets[0]["index"])
            diff = float(np.max(np.abs(k_out - p_tensor)))
        print(f"[{name}] max abs diff (Keras vs FP16 TFLite) = {diff:.6f} | outputs={[tuple(d['shape']) for d in out_dets]}", flush=True)


if __name__ == "__main__":
    main()
