"""Streamlit Web Application for 4-Class Image Classification (UMM ML Final Project)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="CulturaLens AI — Klasifikasi Gambar Tema Culture",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

from dataset_loader import build_cloud_lookup, load_available_manifest, load_manifest
from utils.inference import (
    CLASS_DISPLAY,
    load_custom_cnn_model,
    load_ensemble_config,
    load_mobilenet_models,
    load_ood_stats,
    load_resnet_models,
    predict_image,
)

RESULTS_DIR = PROJECT_DIR / "results"
REPORTS_DIR = PROJECT_DIR / "reports"
IS_CLOUD_LINUX = sys.platform.startswith("linux")

CUSTOM_CSS = """
<style>
    .hero-banner {
        background: linear-gradient(135deg, #1C1917 0%, #7C2D12 52%, #B45309 100%);
        padding: 1.55rem 2rem;
        border-radius: 14px;
        color: #FEF3C7;
        margin-bottom: 1.25rem;
        border-bottom: 4px solid #F59E0B;
        box-shadow: 0 8px 24px rgba(28, 25, 23, 0.16);
    }
    .hero-banner h1 {
        margin: 0;
        color: #FFFFFF;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.45rem 0 0 0;
        color: #FDE68A;
        font-size: 0.98rem;
    }
    .theme-badge {
        display: inline-block;
        background: rgba(245, 158, 11, 0.22);
        border: 1px solid #F59E0B;
        color: #FEF3C7;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .pred-card {
        background: #FFFFFF;
        border: 1px solid #FDE68A;
        border-left: 6px solid #B45309;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 4px 14px rgba(28, 25, 23, 0.06);
        margin-bottom: 1rem;
    }
    .pred-card-warn {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 6px solid #DC2626;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 4px 14px rgba(185, 28, 28, 0.08);
        margin-bottom: 1rem;
    }
    .pred-label {
        font-size: 1.45rem;
        font-weight: 700;
        color: #1C1917;
        margin: 0.2rem 0;
    }
    .pred-label-warn {
        font-size: 1.35rem;
        font-weight: 700;
        color: #991B1B;
        margin: 0.2rem 0;
    }
    .pred-sub {
        color: #57534E;
        font-size: 0.9rem;
    }
    .metric-pill {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        font-weight: 600;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MODEL_OPTIONS = {
    "Weighted Ensemble (Soft Voting)": "ensemble",
    "ResNet50 (Transfer Learning)": "resnet50",
    "MobileNetV2 (Transfer Learning)": "mobilenetv2",
    "Custom CNN (From Scratch)": "custom_cnn",
}


@st.cache_resource(show_spinner="Memuat model Custom CNN...")
def get_custom_cnn():
    return load_custom_cnn_model()


@st.cache_resource(show_spinner="Memuat model MobileNetV2...")
def get_mobilenet():
    return load_mobilenet_models()


@st.cache_resource(show_spinner="Memuat model ResNet50...")
def get_resnet50():
    return load_resnet_models()


@st.cache_resource
def get_ood_stats():
    return load_ood_stats()


@st.cache_data
def get_cached_ensemble_config() -> dict:
    return load_ensemble_config()


def get_models_for_inference(
    selected_model: str,
    use_ood_guard: bool,
    compare_all: bool,
) -> dict:
    """Lazily load only the models required for the active configuration."""
    models: dict = {}
    need_cnn = compare_all or selected_model == "custom_cnn"
    need_mob = compare_all or selected_model in ("ensemble", "mobilenetv2") or (
        use_ood_guard and selected_model in ("ensemble", "resnet50")
    )
    need_res = compare_all or selected_model in ("ensemble", "resnet50") or (
        use_ood_guard and selected_model == "ensemble"
    )

    if need_cnn:
        models["custom_cnn"] = get_custom_cnn()
    if need_mob:
        mob_b, mob_h = get_mobilenet()
        models["mob_backbone"] = mob_b
        models["mob_head"] = mob_h
    if need_res:
        res_b, res_h = get_resnet50()
        models["res_backbone"] = res_b
        models["res_head"] = res_h
    if use_ood_guard and need_mob and need_res:
        models["ood_stats"] = get_ood_stats()
    return models


@st.cache_data
def get_cached_manifest(split: str) -> pd.DataFrame:
    return load_manifest(split)


@st.cache_data
def get_cached_available_manifest(split: str) -> tuple[pd.DataFrame, bool]:
    return load_available_manifest(split)


@st.cache_data
def get_cached_cloud_lookup() -> dict[str, str]:
    return build_cloud_lookup()


@st.cache_data
def get_reports_and_metrics():
    comp_df = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    audit = json.loads((REPORTS_DIR / "audit_report.json").read_text(encoding="utf-8"))
    summary = json.loads((REPORTS_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    return comp_df, audit, summary


@st.cache_data
def get_error_analysis_samples(inspect_key: str) -> tuple[int, int, list[dict]]:
    """Compute misclassified summary and up to 6 displayable sample paths without holding large NPZ in memory."""
    pred_npz_path = RESULTS_DIR / "test_predictions.npz"
    if not pred_npz_path.is_file():
        return 0, 0, []

    preds_npz = np.load(pred_npz_path)
    probs = preds_npz[inspect_key]
    y_true = preds_npz["y_test"]
    y_pred = np.argmax(probs, axis=1)
    mis_idx = np.where(y_true != y_pred)[0]

    test_df = load_manifest("test")
    cloud_lookup = build_cloud_lookup()
    classes = load_ensemble_config()["classes"]

    samples: list[dict] = []
    for idx_val in mis_idx:
        idx = int(idx_val)
        row = test_df.iloc[idx]
        img_path = row["abs_path"] if Path(row["abs_path"]).is_file() else cloud_lookup.get(row["filepath"], "")
        if img_path and Path(img_path).is_file():
            samples.append(
                {
                    "img_path": img_path,
                    "filepath": row["filepath"],
                    "actual": classes[int(y_true[idx])],
                    "predicted": classes[int(y_pred[idx])],
                    "confidence": float(probs[idx, int(y_pred[idx])]),
                }
            )
        if len(samples) >= 6:
            break

    return int(len(mis_idx)), int(len(y_true)), samples


def render_sidebar(summary: dict, comp_df: pd.DataFrame) -> tuple[str, bool, float, bool, bool]:
    with st.sidebar:
        st.markdown("### ⚙️ Konfigurasi Inferensi")
        default_model_idx = 2 if IS_CLOUD_LINUX else 0
        selected_label = st.selectbox(
            "Pilih Model Prediksi",
            list(MODEL_OPTIONS.keys()),
            index=default_model_idx,
            help="Weighted Ensemble menggabungkan MobileNetV2 & ResNet50. Di Cloud gratis, default memakai MobileNetV2 (97,10% akurasi) agar hemat RAM.",
        )
        use_tta = st.toggle(
            "Test-Time Augmentation (TTA)",
            value=True,
            help="Merata-ratakan prediksi gambar asli dan gambar mirror horizontal untuk meningkatkan stabilitas akurasi.",
        )
        use_ood_guard = st.toggle(
            "Deteksi Gambar Tidak Cocok (OOD)",
            value=True,
            help="Menandai gambar sebagai 'Tidak Cocok' jika tidak sesuai dengan 4 kelas target (architecture, art_and_culture, food_and_drinks, travel_and_adventure).",
        )
        conf_threshold_pct = st.slider(
            "Ambang Batas Confidence (%)",
            min_value=50,
            max_value=95,
            value=80,
            step=1,
            disabled=not use_ood_guard,
            help="Jika keyakinan prediksi di bawah batas ini atau model tidak sepakat, gambar ditandai Tidak Cocok.",
        )
        compare_all = st.toggle(
            "Bandingkan Semua Model saat Prediksi",
            value=not IS_CLOUD_LINUX,
            help="Menjalankan Custom CNN, MobileNetV2, ResNet50, dan Ensemble sekaligus. Matikan di Cloud gratis agar hemat RAM.",
        )

        st.divider()
        st.markdown("### 📌 Ringkasan Dataset")
        st.metric("Total Gambar Bersih", f"{summary['total_unique_labeled']:,}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Train", f"{summary['split_totals']['train']:,}")
        c2.metric("Val", f"{summary['split_totals']['val']:,}")
        c3.metric("Test", f"{summary['split_totals']['test']:,}")

        best_row = comp_df.sort_values("test_accuracy", ascending=False).iloc[0]
        st.success(
            f"**Model Terbaik:** {best_row['model_name']}\n\n"
            f"Akurasi Test: **{best_row['test_accuracy']*100:.2f}%** | "
            f"F1 Macro: **{best_row['f1_macro']*100:.2f}%**"
        )
        st.caption("UMM Laboratorium Informatika • Modul Ujian Akhir v2.0")

    return MODEL_OPTIONS[selected_label], use_tta, conf_threshold_pct / 100.0, use_ood_guard, compare_all


def render_inference_tab(
    ensemble_cfg: dict,
    selected_model: str,
    use_tta: bool,
    conf_threshold: float,
    use_ood_guard: bool,
    compare_all: bool,
) -> None:
    st.subheader("Klasifikasi Gambar Secara Langsung")
    source_mode = st.radio(
        "Pilih Sumber Gambar",
        ["Upload Gambar Sendiri", "Sampel Uji Tanpa Label (10 Gambar)", "Sampel Uji Terlabel (Test Split)"],
        horizontal=True,
    )

    pil_img = None
    ground_truth = None
    caption = ""

    if source_mode == "Upload Gambar Sendiri":
        uploaded = st.file_uploader(
            "Unggah gambar (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            pil_img = Image.open(uploaded)
            caption = uploaded.name
    elif source_mode == "Sampel Uji Tanpa Label (10 Gambar)":
        unlabeled_df = get_cached_manifest("unlabeled_predict")
        chosen = st.selectbox("Pilih file sampel uji", unlabeled_df["filepath"].tolist())
        row = unlabeled_df[unlabeled_df["filepath"] == chosen].iloc[0]
        pil_img = Image.open(row["abs_path"])
        caption = chosen
    else:
        test_df, is_cloud_sample = get_cached_available_manifest("test")
        chosen_cls = st.selectbox("Filter kelas aktual", ensemble_cfg["classes"])
        sub_df = test_df[test_df["class_name"] == chosen_cls].reset_index(drop=True)
        if is_cloud_sample:
            st.caption(f"Menampilkan {len(sub_df)} sampel uji terlabel untuk kelas `{chosen_cls}` (mode cloud).")
        max_idx = max(0, min(49, len(sub_df) - 1))
        idx = st.slider("Pilih indeks sampel", 0, max_idx, 0) if max_idx > 0 else 0
        row = sub_df.iloc[idx]
        if Path(row["abs_path"]).is_file():
            pil_img = Image.open(row["abs_path"])
            ground_truth = row["class_name"]
            shown_name = row["original_filepath"] if is_cloud_sample and "original_filepath" in row else row["filepath"]
            caption = f"{shown_name} (Aktual: {ground_truth})"
        else:
            st.warning("Sampel gambar uji tidak ditemukan.")
            return

    if pil_img is None:
        st.info("Silakan unggah gambar atau pilih salah satu sampel uji untuk melihat hasil prediksi model.")
        return

    col_img, col_res = st.columns([1, 1.35], gap="large")
    with col_img:
        st.image(pil_img, caption=caption, width="stretch")
        st.caption(f"Resolusi asli: {pil_img.size[0]} × {pil_img.size[1]} px | Mode: {pil_img.mode}")

    with col_res:
        models = get_models_for_inference(selected_model, use_ood_guard, compare_all)
        with st.spinner("Menjalankan inferensi model..."):
            res = predict_image(
                pil_img,
                models,
                ensemble_cfg,
                selected_model=selected_model,
                use_tta=use_tta,
                conf_threshold=conf_threshold,
                use_ood_guard=use_ood_guard,
            )

        gt_html = ""
        if ground_truth is not None:
            match_text = "✅ Sesuai Label Aktual" if res["is_match"] and res["predicted_class"] == ground_truth else f"❌ Aktual: {ground_truth}"
            gt_html = f"<span class='metric-pill'>{match_text}</span>"

        if res["is_match"]:
            st.markdown(
                f"""
                <div class="pred-card">
                    <div class="pred-sub">Prediksi Utama ({selected_model.upper()}{' + TTA' if use_tta else ''})</div>
                    <div class="pred-label">{res['predicted_display']}</div>
                    <div class="pred-sub">Confidence: <strong>{res['confidence']*100:.2f}%</strong> &nbsp; {gt_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="pred-card-warn">
                    <div class="pred-sub">Status Klasifikasi ({selected_model.upper()}{' + TTA' if use_tta else ''})</div>
                    <div class="pred-label-warn">⚠️ Tidak Cocok — Gambar Di Luar 4 Kelas Target</div>
                    <div class="pred-sub">
                        Gambar ini terdeteksi tidak termasuk ke dalam kategori <em>architecture</em>, <em>art_and_culture</em>, <em>food_and_drinks</em>, maupun <em>travel_and_adventure</em>.<br/>
                        Kemiripan terdekat: <strong>{res['predicted_display']}</strong> ({res['confidence']*100:.2f}%) &nbsp; {gt_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("Alasan Terdeteksi Tidak Cocok", expanded=True):
                for reason in res["rejection_reasons"]:
                    st.write(f"- {reason}")

        prob_df = pd.DataFrame(
            {
                "Kelas": [CLASS_DISPLAY.get(c, c) for c in res["classes"]],
                "Probabilitas (%)": [round(p * 100, 2) for p in res["active_probs"]],
            }
        ).sort_values("Probabilitas (%)", ascending=True)

        fig = px.bar(
            prob_df,
            x="Probabilitas (%)",
            y="Kelas",
            orientation="h",
            text="Probabilitas (%)",
            color="Probabilitas (%)",
            color_continuous_scale="YlOrBr",
            range_x=[0, 105],
            height=260,
        )
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        st.plotly_chart(fig, width="stretch")

        st.markdown("#### Perbandingan Prediksi Model Aktif")
        comp_rows = []
        for k, label in [
            ("custom_cnn", "Custom CNN"),
            ("mobilenetv2", "MobileNetV2"),
            ("resnet50", "ResNet50"),
            ("ensemble", "Weighted Ensemble"),
        ]:
            if k not in res["by_model"]:
                continue
            info = res["by_model"][k]
            comp_rows.append(
                {
                    "Model": label,
                    "Prediksi": info["predicted_class"],
                    "Confidence": f"{info['confidence']*100:.2f}%",
                    "Latensi (ms)": info["latency_ms"],
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")


def render_comparison_tab(comp_df: pd.DataFrame, ensemble_cfg: dict) -> None:
    st.subheader("Perbandingan Kinerja Model Deep Learning (Test Set = 3.413 Gambar)")

    display_df = comp_df.copy()
    for col in ("test_accuracy", "precision_macro", "recall_macro", "f1_macro"):
        display_df[col] = (display_df[col] * 100).round(2)
    display_df = display_df.rename(
        columns={
            "model_name": "Model",
            "test_accuracy": "Accuracy (%)",
            "precision_macro": "Precision Macro (%)",
            "recall_macro": "Recall Macro (%)",
            "f1_macro": "F1-Score Macro (%)",
            "total_params": "Total Parameter",
            "inference_ms_per_image": "Latensi (ms/gambar)",
        }
    )
    st.dataframe(
        display_df[["Model", "Accuracy (%)", "Precision Macro (%)", "Recall Macro (%)", "F1-Score Macro (%)", "Total Parameter", "Latensi (ms/gambar)"]],
        hide_index=True,
        width="stretch",
    )

    melted = display_df.melt(
        id_vars=["Model"],
        value_vars=["Accuracy (%)", "Precision Macro (%)", "Recall Macro (%)", "F1-Score Macro (%)"],
        var_name="Metrik",
        value_name="Skor (%)",
    )
    fig_comp = px.bar(
        melted,
        x="Model",
        y="Skor (%)",
        color="Metrik",
        barmode="group",
        text_auto=".2f",
        range_y=[0, 108],
        height=390,
        title="Perbandingan Accuracy, Precision, Recall, dan F1-Score Macro",
    )
    fig_comp.update_layout(margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig_comp, width="stretch")

    w = ensemble_cfg["weights"]
    st.info(
        f"**Teknik Peningkatan Akurasi (Weighted Soft-Voting Ensemble):** "
        f"Bobot optimal hasil tuning pada validation set: "
        f"`Custom CNN = {w['custom_cnn']:.2f}`, `MobileNetV2 = {w['mobilenetv2']:.2f}`, `ResNet50 = {w['resnet50']:.2f}` "
        f"(Val Accuracy = **{ensemble_cfg['val_accuracy']*100:.2f}%**)."
    )

    st.divider()
    st.subheader("Detail Evaluasi per Model")
    inspect_label = st.selectbox("Pilih model untuk inspeksi kurva & confusion matrix", list(MODEL_OPTIONS.keys()))
    inspect_key = MODEL_OPTIONS[inspect_label]

    col_cm, col_rep = st.columns([1, 1.15], gap="large")
    with col_cm:
        cm_df = pd.read_csv(RESULTS_DIR / f"{inspect_key}_confusion_matrix.csv", index_col=0)
        fig_cm = px.imshow(
            cm_df.values,
            x=cm_df.columns.tolist(),
            y=cm_df.index.tolist(),
            text_auto=True,
            color_continuous_scale="YlOrBr",
            aspect="auto",
            title=f"Confusion Matrix — {inspect_label}",
        )
        fig_cm.update_xaxes(title="Prediksi")
        fig_cm.update_yaxes(title="Aktual")
        st.plotly_chart(fig_cm, width="stretch")

    with col_rep:
        rep_df = pd.read_csv(RESULTS_DIR / f"{inspect_key}_classification_report.csv", index_col=0)
        rep_df = rep_df.round(4)
        st.markdown(f"**Classification Report — {inspect_label}**")
        st.dataframe(rep_df, width="stretch")

    if inspect_key != "ensemble":
        hist_df = pd.read_csv(RESULTS_DIR / f"{inspect_key}_history.csv")
        c1, c2 = st.columns(2)
        with c1:
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["accuracy"], mode="lines+markers", name="Train Accuracy"))
            fig_acc.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_accuracy"], mode="lines+markers", name="Val Accuracy"))
            fig_acc.update_layout(title="Kurva Accuracy per Epoch", xaxis_title="Epoch", yaxis_title="Accuracy", height=320)
            st.plotly_chart(fig_acc, width="stretch")
        with c2:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["loss"], mode="lines+markers", name="Train Loss"))
            fig_loss.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines+markers", name="Val Loss"))
            fig_loss.update_layout(title="Kurva Loss per Epoch", xaxis_title="Epoch", yaxis_title="Loss", height=320)
            st.plotly_chart(fig_loss, width="stretch")

    mis_count, total_count, samples = get_error_analysis_samples(inspect_key)
    if total_count > 0:
        st.divider()
        st.subheader("Analisis Kesalahan Prediksi (Error Analysis)")
        st.write(
            f"Jumlah kesalahan prediksi **{inspect_label}** pada test set: **{mis_count}** "
            f"dari {total_count} gambar ({(1 - mis_count / total_count) * 100:.2f}% benar)."
        )
        if samples:
            cols = st.columns(3)
            for i, s in enumerate(samples):
                with cols[i % 3]:
                    st.image(s["img_path"], width="stretch")
                    st.caption(
                        f"Aktual: **{s['actual']}** | "
                        f"Prediksi: **{s['predicted']}** ({s['confidence']*100:.1f}%)"
                    )


def render_dataset_tab(audit: dict, summary: dict) -> None:
    st.subheader("Eksplorasi & Kualitas Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Entri Arsip Mentah", f"{audit['total_entries']:,}")
    c2.metric("Duplikat Dihapus", f"{summary['skipped_exact_duplicates']:,}")
    c3.metric("Dikonversi ke RGB", f"{summary['standardized_to_rgb_count']:,}")
    c4.metric("Dataset Unik Bersih", f"{summary['total_unique_labeled']:,}")

    rows = []
    for split in ("train", "val", "test"):
        for cls, count in summary["splits"][split].items():
            rows.append({"Split": split.upper(), "Kelas": cls, "Jumlah Gambar": count})
    dist_df = pd.DataFrame(rows)

    fig_dist = px.bar(
        dist_df,
        x="Kelas",
        y="Jumlah Gambar",
        color="Split",
        barmode="group",
        text_auto=True,
        title="Distribusi Stratified Split (80% Train / 10% Val / 10% Test)",
        height=380,
    )
    st.plotly_chart(fig_dist, width="stretch")

    st.markdown("### Galeri Sampel Dataset Bersih")
    g_split = st.selectbox("Split", ["train", "val", "test"])
    g_df, is_cloud_gallery = get_cached_available_manifest(g_split)
    g_cls = st.selectbox("Kelas", sorted(g_df["class_name"].unique()))
    sub = g_df[g_df["class_name"] == g_cls].head(6)
    if is_cloud_gallery:
        st.caption(f"Menampilkan sampel terkurasi untuk split `{g_split}` (mode cloud).")
    if not sub.empty and Path(sub.iloc[0]["abs_path"]).is_file():
        cols = st.columns(3)
        for idx, (_, r) in enumerate(sub.iterrows()):
            with cols[idx % 3]:
                st.image(r["abs_path"], width="stretch")
                st.caption(f"{Path(r['filepath']).name} ({r['width']}×{r['height']}, {r['format']})")
    else:
        st.dataframe(sub[["filepath", "width", "height", "format"]], hide_index=True, width="stretch")


def render_docs_tab() -> None:
    st.subheader("Dokumentasi Proyek — Tema Culture (Modul Ujian Akhir Pembelajaran Mesin UMM)")
    st.markdown(
        """
        ### 1. Latar Belakang & Kesesuaian Tema **Culture**
        Proyek ini mengimplementasikan sistem klasifikasi gambar multi-kelas bertema **Culture (Budaya)** sesuai ketentuan **Modul Ujian Akhir Pembelajaran Mesin (Versi 2.0, Laboratorium Informatika UMM)**:
        - **Kategori Tema Pilihan**: **Culture** *(dari pilihan tema UMM: Education, Health, Nature, Culture, Travel, Technology, Agriculture, Farm)*.
        - **Keterkaitan 4 Kelas Target dengan Tema Culture**:
          - **`art_and_culture`** (`8.107` gambar): Ekspresi seni, museum, tradisi, dan warisan budaya.
          - **`architecture`** (`8.579` gambar): Arsitektur bersejarah, bangunan ikonik, dan cagar budaya.
          - **`food_and_drinks`** (`8.614` gambar): Kuliner dan gastronomi sebagai bagian dari identitas budaya.
          - **`travel_and_adventure`** (`8.825` gambar): Destinasi wisata dan eksplorasi lanskap budaya.
        - **Syarat Modul Data Gambar**: Minimal 5.000 data dan 3 kelas target → Terpenuhi dengan **34.125 gambar unik bersih** dan **4 kelas target**.

        ### 2. Arsitektur Model yang Dibandingkan
        1. **Custom CNN (From Scratch)**: Arsitektur 4-blok konvolusi (`32 → 64 → 128 → 192` filter) dengan `BatchNormalization`, `SeparableConv2D`, `GlobalAveragePooling2D`, `Dropout`, serta augmentasi gambar (`RandomFlip`, `RandomZoom`) pada resolusi `96×96`.
        2. **MobileNetV2 (Transfer Learning)**: Backbone ImageNet ringan dengan *inverted residuals & depthwise separable convolutions* pada resolusi `224×224`, dilatih dengan *flip-augmented features*, `AdamW`, *label smoothing* (`0.05`), serta `EarlyStopping` + `ReduceLROnPlateau`.
        3. **ResNet50 (Transfer Learning)**: Backbone *deep residual network* 50-lapisan pada resolusi `224×224` dengan *classification head* terregularisasi (`L2`, `BatchNormalization`, `Dropout`).
        4. **Weighted Soft-Voting Ensemble & Deteksi Gambar Tidak Cocok (OOD)**: Menggabungkan probabilitas prediksi ketiga model (`MobileNetV2 = 0.25`, `ResNet50 = 0.75`), fitur **Test-Time Augmentation (TTA)**, serta detektor *Out-of-Distribution* (*confidence gate*, kesepakatan antar-backbone, *PCA-128 Mahalanobis distance*, dan *subspace residual norm*) untuk menandai gambar di luar 4 kelas target sebagai **Tidak Cocok**.

        ### 3. Deployment Streamlit Community Cloud
        Aplikasi siap di-deploy ke **Streamlit Community Cloud** dengan entrypoint `app.py` dan daftar dependensi `requirements.txt`.
        """
    )


def main() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="theme-badge">Tema Ujian Akhir: Culture • Budaya, Seni, Arsitektur &amp; Kuliner</div>
            <h1>🏛️ CulturaLens AI — Klasifikasi Gambar Budaya &amp; Warisan</h1>
            <p>Perbandingan Model Deep Learning (Custom CNN, MobileNetV2, ResNet50 &amp; Weighted Ensemble) • Lab Informatika UMM</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comp_df, audit, summary = get_reports_and_metrics()
    ensemble_cfg = get_cached_ensemble_config()
    selected_model, use_tta, conf_threshold, use_ood_guard, compare_all = render_sidebar(summary, comp_df)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔍 Klasifikasi Gambar",
            "📊 Perbandingan & Analisis Model",
            "🗂️ Eksplorasi Dataset",
            "📘 Dokumentasi Proyek",
        ]
    )

    with tab1:
        render_inference_tab(ensemble_cfg, selected_model, use_tta, conf_threshold, use_ood_guard, compare_all)
    with tab2:
        render_comparison_tab(comp_df, ensemble_cfg)
    with tab3:
        render_dataset_tab(audit, summary)
    with tab4:
        render_docs_tab()


if __name__ == "__main__":
    main()
