# CulturaLens AI — Klasifikasi Gambar Tema Culture (Deep Learning & Streamlit)

Proyek ini dibuat untuk memenuhi ketentuan **Modul Ujian Akhir Pembelajaran Mesin (Versi 2.0)** Laboratorium Informatika, **Universitas Muhammadiyah Malang (UMM)** pada kategori topik **Data Gambar — Tema: Culture**.

---

## a. Deskripsi Proyek & Sumber Dataset

### Latar Belakang, Tema Pilihan, dan Tujuan
Dari daftar tema lokakarya UMM (*Education, Health, Nature, Culture, Travel, Technology, Agriculture, Farm*), dataset gambar yang digunakan paling sesuai dengan tema **Culture** (dan juga beririsan erat dengan **Travel**), karena keempat kelas target merepresentasikan dimensi budaya visual:
- **`art_and_culture`** (`8.107` gambar): Seni rupa, museum, pertunjukan, tradisi, dan warisan budaya.
- **`architecture`** (`8.579` gambar): Arsitektur bersejarah, bangunan ikonik, dan cagar budaya.
- **`food_and_drinks`** (`8.614` gambar): Kuliner dan gastronomi sebagai bagian dari identitas budaya.
- **`travel_and_adventure`** (`8.825` gambar): Destinasi wisata serta eksplorasi lanskap budaya.

Proyek ini membangun sistem klasifikasi gambar multi-kelas berbasis *Deep Learning* yang membandingkan arsitektur CNN dari nol (*from scratch*), *Transfer Learning* (`MobileNetV2` dan `ResNet50`), serta teknik peningkatan akurasi melalui *Weighted Soft-Voting Ensemble* dan *Test-Time Augmentation (TTA)* yang di-*deploy* sebagai aplikasi web interaktif bertema **Culture** menggunakan **Streamlit**.

### Sumber dan Pembersihan Dataset
- **Sumber Dataset**: Arsip `archive (1).zip` (dataset 4 kelas gambar dari Kaggle / Flickr Image Classification Dataset).
- **Kesesuaian Syarat Modul**:
  - Syarat Modul (Data Gambar): minimal **5.000 data** dan **3 kelas target**.
  - Realisasi Proyek: **34.125 gambar unik bersih** dalam **4 kelas target** (`architecture`, `art_and_culture`, `food_and_drinks`, `travel_and_adventure`).
- **Tahap Prapemrosesan & Pembersihan**:
  1. Audit seluruh 35.217 entri berlabel (`images/` + `validation/`) dan 10 gambar uji tanpa label (`test/test/classify/`).
  2. Menghapus **1.092 duplikat identik** berdasarkan hash SHA-256 (0 kebocoran lintas kelas, 0 file rusak).
  3. Menstandarisasi **380 gambar** berformat/mode non-standar (GIF, MPO, CMYK, RGBA, Palette `P`, grayscale `L`, dan file tanpa ekstensi) ke format **RGB** JPEG/PNG.
  4. Pembagian *Stratified Split* **80% / 10% / 10%** (`random_state=42`):
     - `train`: **27.300** gambar
     - `val`: **3.412** gambar
     - `test`: **3.413** gambar
     - *Hash overlap* antar-split (`train`/`val`/`test`): **0**.

---

## b. Langkah-langkah Instalasi dan Menjalankan Aplikasi

1. **Clone repositori** dan masuk ke direktori proyek:
   ```bash
   git clone https://github.com/Yimoyy16/UAP-Machine-Learning-CultureLens.git
   cd UAP-Machine-Learning-CultureLens
   ```
2. **Buat dan aktifkan virtual environment** (Python >= 3.10):
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```
3. **Instal dependensi**:
   ```bash
   # Untuk menjalankan aplikasi web (ringan dengan FP16 TFLite / LiteRT):
   pip install -r requirements.txt

   # Tambahan jika ingin melatih ulang model dari awal:
   pip install -r requirements-train.txt
   ```
4. **Siapkan dataset, latih ulang, & ekspor TFLite** (opsional jika model di `models/` dan hasil di `results/` sudah tersedia):
   ```bash
   python scripts/build_dataset.py
   python scripts/verify_dataset.py
   python scripts/train_models.py
   python scripts/export_tflite.py
   ```
5. **Jalankan aplikasi web Streamlit** (atau deploy 24 jam via **Streamlit Community Cloud** / **Render Free Tier** menggunakan `Dockerfile` & `render.yaml`):
   ```bash
   python -m streamlit run app.py
   ```
   *(Atau di Windows/VS Code Terminal cukup jalankan `.\run_app.ps1` / `run_app.bat` untuk akses lokal, dan `.\share_public.ps1` / `share_public.bat` untuk membagikan link publik via **Cloudflare Tunnel**.)*

---

## c. Deskripsi Model

Tiga model *Deep Learning* berbeda dan satu model *Ensemble* dibangun serta dibandingkan:

1. **Custom CNN (From Scratch)**:
   - Arsitektur 4-blok konvolusi (`Conv2D(32)` + 3× `SeparableConv2D(64, 128, 192)`), `BatchNormalization`, `MaxPooling2D`, `GlobalAveragePooling2D`, `Dropout`, serta augmentasi internal (`RandomFlip`, `RandomZoom`) pada resolusi `96×96`.
   - Total parameter: **64.580** (sangat ringan, cocok untuk latensi rendah).
2. **MobileNetV2 (Transfer Learning)**:
   - Backbone *ImageNet* dengan *inverted residuals* & *depthwise separable convolutions* pada resolusi `224×224`, dipadukan dengan *classification head* (`BatchNormalization → Dropout(0.35) → Dense(256, ReLU, L2) → Dropout → Dense(4, Softmax)`).
   - Dilatih menggunakan fitur teraugmentasi flip horizontal (`54.600` sampel), *AdamW*, *label smoothing* `0.05`, `EarlyStopping`, dan `ReduceLROnPlateau`.
   - Total parameter: **2.593.092**.
3. **ResNet50 (Transfer Learning)**:
   - Backbone *deep residual network* 50-lapisan pada resolusi `224×224` dengan *classification head* (`Dense(384, ReLU, L2)` + `Dropout(0.40)` + `BatchNormalization`), *AdamW*, dan *label smoothing* `0.05`.
   - Total parameter: **24.385.796**.
4. **Weighted Soft-Voting Ensemble & Deteksi Gambar Tidak Cocok (OOD)**:
   - Menggabungkan distribusi probabilitas ketiga model dengan bobot hasil pencarian grid (*grid search*) pada *validation set*: `Custom CNN = 0.00`, `MobileNetV2 = 0.25`, `ResNet50 = 0.75` (`val_accuracy = 98,01%`), ditambah opsi **Test-Time Augmentation (TTA)** pada antarmuka web.
   - Dilengkapi detektor **Out-of-Distribution (`scripts/build_ood_detector.py` → `models/ood_stats.npz`)** yang memeriksa 4 sinyal: ambang batas *confidence* (`≥ 80%`), kesepakatan prediksi antar-backbone (`MobileNetV2` vs `ResNet50`), jarak *PCA-128 Mahalanobis*, dan *subspace residual norm* sehingga gambar di luar 4 kelas target ditandai sebagai **Tidak Cocok**.

---

## d. Hasil dan Analisis

### Perbandingan Kinerja pada Test Set (`3.413` Gambar)

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Total Parameter | Latensi (ms/gambar) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Custom CNN (From Scratch)** | 78,03% | 78,93% | 77,97% | 77,55% | 64.580 | 0,88 ms |
| **MobileNetV2 (Transfer Learning)** | 97,10% | 97,11% | 97,05% | 97,07% | 2.593.092 | 16,95 ms |
| **ResNet50 (Transfer Learning)** | 97,45% | 97,44% | 97,43% | 97,44% | 24.385.796 | 48,96 ms |
| **Weighted Ensemble (Soft Voting)** | **97,63%** | **97,62%** | **97,61%** | **97,61%** | 27.043.468 | 66,78 ms |

### Laporan Per-Kelas — Weighted Ensemble

| Kelas | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `architecture` | 0,9977 | 1,0000 | 0,9988 | 858 |
| `art_and_culture` | 0,9687 | 0,9556 | 0,9621 | 810 |
| `food_and_drinks` | 0,9725 | 0,9838 | 0,9781 | 862 |
| `travel_and_adventure` | 0,9660 | 0,9649 | 0,9654 | 883 |

### Analisis Kinerja
- *Transfer Learning* memberikan lompatan akurasi sebesar **+19,07 poin persentase** (`MobileNetV2`) hingga **+19,42 poin persentase** (`ResNet50`) dibandingkan `Custom CNN` yang dilatih dari nol, karena representasi fitur *ImageNet* sudah mengenali tekstur, objek, dan struktur visual kompleks.
- `MobileNetV2` menawarkan rasio efisiensi terbaik (**97,10%** akurasi dengan latensi hanya **16,95 ms/gambar**, hampir 3× lebih cepat dari `ResNet50`).
- `Weighted Ensemble` menghasilkan skor tertinggi (**97,63%** akurasi, **97,61%** F1-Macro) dengan memadukan prediksi `MobileNetV2` (0,25) dan `ResNet50` (0,75), mereduksi kesalahan pada kelas yang secara visual mirip seperti `art_and_culture` vs `travel_and_adventure`.

### Grafik Evaluasi
![Perbandingan Kinerja Model](results/charts/model_comparison.png)

- Perbandingan Model: `results/charts/model_comparison.png`
- Kurva Training: `results/charts/custom_cnn_history.png`, `results/charts/mobilenetv2_history.png`, `results/charts/resnet50_history.png`
- Confusion Matrix: `results/charts/custom_cnn_confusion_matrix.png`, `results/charts/mobilenetv2_confusion_matrix.png`, `results/charts/resnet50_confusion_matrix.png`, `results/charts/ensemble_confusion_matrix.png`
- Notebook Evaluasi: `notebooks/model_training_and_evaluation.ipynb`

---

## e. Tautan Demo Langsung

- **Demo Publik (Cloudflare Tunnel)**: https://tomato-geographic-accordance-outside.trycloudflare.com *(aktif selama `share_public.bat` / server lokal berjalan)*
- **Streamlit Community Cloud**: https://uap-machine-learning-culturelens-mjkd3u37kehtobjgzm6hid.streamlit.app/
- **Repositori GitHub**: https://github.com/Yimoyy16/UAP-Machine-Learning-CultureLens
- **Demo Lokal**: `http://localhost:8501` (setelah menjalankan `python -m streamlit run app.py` atau `.\run_app.bat`)
