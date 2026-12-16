# Laporan Progres Minggu 2 — MultiFusion-IDS (Pipeline Modular Kaggle)

**Final Project Data Mining — Kelompok 8**  
Deteksi Intrusi Jaringan IoT Berbasis Ensemble Learning Multimodal pada Dataset ACI-IoT-2023

- **Branch:** `dev-modular` (`notebooks/modular/S1.ipynb`–`S6.ipynb` beserta `*-with output.ipynb`)
- **Input Dasar (`02_preprocessing`):** [`farelhasudungan/02-preprocessing/output`](https://www.kaggle.com/code/farelhasudungan/02-preprocessing/output) (`822.606` train / `176.273` val / `176.274` test flow)
- **Alur Kerja:** `02_preprocessing` → **S1** & **S2** → **S3** → **S4** → **S5** → **S6**

| Nama | NRP | Skenario | Kaggle Output |
|---|---|---|---|
| Farrel Hasudungan Immanuel Limbong | `5025241016` | S1 — Representasi payload | [`veryardiansyah/s1-test/output`](https://www.kaggle.com/code/veryardiansyah/s1-test/output) |
| Very Ardiansyah | `5025241026` | S2 — Preprocessing & imbalance flow | [`veryardiansyah/s2-test/output`](https://www.kaggle.com/code/veryardiansyah/s2-test/output) |
| Agil Lukman Hakim Muchdi | `5025241037` | S3 — Benchmark model tunggal | [`veryardiansyah/s3-test/output`](https://www.kaggle.com/code/veryardiansyah/s3-test/output) |
| Afsal Murtaza | `5025241190` | S4 — Ensemble multi-base-model | [`veryardiansyah/s4-test/output`](https://www.kaggle.com/code/veryardiansyah/s4-test/output) |
| Davin Adiputra Suryolaksana | `5025241220` | S5 — Fusi multimodal & fallback | [`veryardiansyah/s5-test/output`](https://www.kaggle.com/code/veryardiansyah/s5-test/output) |
| Semua (Kolaboratif) | Kelompok 8 | S6 — Evaluasi final Test Set & XAI | [`veryardiansyah/s6-test/output`](https://www.kaggle.com/code/veryardiansyah/s6-test/output) |

---

## 1. Ringkasan Status & Hasil Utama (S1–S6)

| Tahap | Lingkungan Run | Pemenang Utama | Hasil Kunci (`Macro-F1 Robust`) | Dokumentasi Rinci |
|---|---|---|---|---|
| **S1** — Payload | Kaggle GPU (`cuda`) | `S1-C2` (`Payload2DCNN 28×28`) | Val `0,6573` (FPR `0,24%`, AUC `0,9771`) | [S1.md](S1.md) |
| **S2** — Flow Preproc | Kaggle GPU (`cuda`) | `F0_AllClean + I2` (Safe SMOTE) | Val **`0,9911`** (FPR **`0,53%`**) | [S2.md](S2.md) |
| **S3** — Single Models | Kaggle GPU (`21,7 mnt`) | Flow `XGBoost` · Payload `RF` | Flow **`0,9908`** · Payload **`0,7212`** | [S3.md](S3.md) |
| **S4** — Ensemble | Kaggle GPU (`48,9 mnt`) | Flow `S4-F4_Stacking_LogReg` · Payload `RF` | Flow **`0,9932`** (FPR `0,48%`) · Payload `0,7212` | [S4.md](S4.md) |
| **S5** — Multimodal | Kaggle GPU (`12,4 mnt`) | Track A `S5-E1_RF` · Track B `S5-H1` | Track A **`0,9886`** (`0,00%` FPR) · Track B **`0,9932`** | [S5.md](S5.md) |
| **S6** — Final Test | Kaggle GPU + CPU (`8,5 mnt`) | Track B `S5-E2` / `S5-H1` · Flow `LightGBM` | Test Track A **`0,9942`** (`S5-H1`) · Track B **`0,9913`** (`S5-E2`) | [S6.md](S6.md) |

---

## 2. Sorotan Hasil per Tahap

### S1 & S2 — Fondasi Representasi & Fitur Bersih

- **S1:** Penyeragaman determinisme + `AdamW` + `CosineAnnealingLR` meningkatkan seluruh model 2D-CNN; `S1-C2` meraih `0,6573` dan `S1-E1` mencapai ROC-AUC tertinggi `0,9946`.
- **S2:** Memakai **`Macro_F1_Robust`** (support ≥ 10) mencegah 1 sampel `ARP Spoofing` mendistorsi pilihan, sehingga `F0_AllClean + I2` (93 fitur + Safe SMOTE `30.000`) terpilih bersih di atas `I3` (`0,9911` vs `0,9872`).

![Heatmap 5x4 Hasil Faktorial S2](images/s2/s2_heatmaps_5x4.png)

### S3 & S4 — Model Tunggal & Ensemble Bebas Leakage

- **S3:** `XGBoost` (`0,9908`), `LightGBM` (`0,9905`), dan `RandomForest` (`0,9895`) mendominasi cabang Flow; di cabang Payload, `RandomForest` (`0,7212`) tetap mengungguli `S1-C2` (`0,6573`).
- **S4:** 5-Fold OOF stacking tanpa kebocoran membawa `S4-F4_Stacking_LogReg` (Set A: `XGBoost + KNN + DecisionTree`) mencapai **Macro-F1 Robust `0,9932`** (`Benign FPR 0,48%`), sementara kalibrasi `T = 0,6683` menurunkan ECE Random Forest Payload dari `0,01126` ke `0,00134`.

![Keragaman Prediksi Model Tunggal Flow S3](images/s3/s3_flow_diversity.png)

### S5 — Fusi Multimodal & Perbaikan Early Fusion LightGBM

- **Perbaikan bug `class_weight="balanced"`:** Memakai `I2 + reg_lambda=1.0` pada `S5-E1_LGBM` dan `S5-E2_LGBM` mengembalikan skor Track A menjadi `0,9735` / `0,9852` (FPR hanya `0,03%`–`0,05%`).
- **Sinergi Track A (`5.632` flow tertaut):** `S5-E1_Early_Raw32B_RF` mencapai **`0,9886`** dengan **`0,000%` Benign FPR**, melampaui `S5-0A_Unimodal_Flow` (`0,9855`).
- **Stabilitas Track B (`176.273` flow):** Routing hibrida **`S5-H1_Route_E2_LGBM`** menjadi peringkat #1 Track B (`0,9932`, FPR `0,4746%`).

### S6 — Evaluasi Final Test Set (`176.274` Flow), Granularitas, & XAI

| Sistem pada Test Set | Track A (5.506) | Track B (176.274) | Benign FPR (B) | Latensi CPU (1 Flow p50) |
|---|---:|---:|---:|---:|
| `LightGBM` (tunggal S3) | — | `0,9909` | `0,52%` | **`1,13 ms`** |
| `h_flow` (`S4-F4_Stacking_LogReg`) | `0,9969` (`S5-0A`) | `0,9902` | **`0,46%`** | `20,89 ms` |
| `S5-E2` (Early Fusion CNN+Flow) | `0,9942` | **`0,9913`** | `0,50%` | — |
| **`S5-H1` (Sistem Utama)** | `0,9942` | `0,9902` | `0,47%` | `27,16 ms` |

![Confusion Matrix S5-H1 di Test Set dan TreeSHAP Global Flow](images/s6/s6_confusion_H1.png)

![TreeSHAP Global dan Per Kelas Cabang Flow S6](images/s6/s6b_shap_flow.png)

- **Temuan Akhir Test Set:** Model `S5-H1` mencapai `0,9942` di Track A (`ROC-AUC 0,999998`) dan `0,9902` di Track B (`0,9981` pada 5 kategori). Untuk kebutuhan real-time ringan di Streamlit, `LightGBM` tunggal menjadi opsi paling efisien (`1,13 ms/flow`, `25.060 flow/detik`), sementara `S5-H1` & visualisasi TreeSHAP + Payload Saliency ideal untuk mode inspeksi forensik multimodal.
