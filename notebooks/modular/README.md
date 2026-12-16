# Panduan Menjalankan Pipeline Modular (S1–S6) di Kaggle

Urutan pipeline modular mengikuti alur resmi repositori:

```text
02-preprocessing (farelhasudungan)
   ├──► S1 (Payload Representation) ──┐
   └──► S2 (Flow Preproc & Imbalance) ┴──► S3 (Single Models) ──► S4 (Ensemble & Calibration) ──► S5 (Multimodal Fusion)
                                                                                                       │
   02-preprocessing + S1 + S2 + S3 + S4 + S5 ─────────────────────────────────────────────────────────► S6 (Final Test Evaluation)
```

---

## Pra-Syarat Umum di Setiap Notebook Kaggle

1. **Import notebook** `S1.ipynb` s.d. `S6.ipynb` ke Kaggle Notebooks (atau unggah masing-masing file `.ipynb`).
2. **Internet:** set **ON** agar notebook dapat meng-clone `src/` (`branch dev`) ke `/tmp/FP-Data-Mining` tanpa mengotori `/kaggle/working`. *(Jika ingin `Internet: OFF`, unggah folder `src/` terbaru dari `dev` yang sudah memuat `pipeline_common.py` & `s3_selection.py` sebagai Kaggle Dataset lalu tambahkan lewat **Add Input**.)*
3. **Accelerator:** gunakan **GPU T4** untuk `S1`, `S3`, `S4`, `S5`, dan `S6`. Untuk `S2`, GPU T4 juga membantu melatih evaluator PyTorch MLP lebih cepat.
4. **Cara menjalankan agar output bisa dipakai notebook berikutnya:** selalu jalankan dengan **Save Version → Save & Run All (Commit)** supaya folder `/kaggle/working/s*_outputs/` tersimpan di tab **Output** notebook dan muncul di menu **Add Input → Notebook Output** pada skenario selanjutnya.
5. **Aturan anti-duplikat:** pada **Add Input**, pasang **hanya satu** versi output per skenario (jangan menumpuk dua dataset/output `S2` atau `S3` lama dan baru sekaligus) karena seluruh notebook memakai `Path("/kaggle/input").rglob(...)`.

---

## Langkah Demi Langkah Menjalankan di Kaggle

### Tahap 1 — Jalankan `S1.ipynb` dan `S2.ipynb` (Bisa Paralel)

#### 1A. `S1.ipynb` (Cabang Payload)
* **Add Input:**
  1. Output notebook **02-preprocessing**: `https://www.kaggle.com/code/farelhasudungan/02-preprocessing/output` (di Kaggle search `farelhasudungan/02-preprocessing` pada tab *Notebook Output* / *Your Work / Shared With You*).
* **Setting:** Internet **ON**, Accelerator **GPU T4**.
* **Aksi:** klik **Save Version → Save & Run All**.
* **Output (`/kaggle/working/s1_outputs/`):**
  * **Link Kaggle Output:** `https://www.kaggle.com/code/veryardiansyah/s1-test/output`
  * **Berkas:** `s1_best_config.json`, `s1_winner_payload.pt`, `s1_header_scaler.joblib` *(jika pemenang memakai fitur header)*, `s1_leaderboard.csv`, `s1_full_metrics.json`.

#### 1B. `S2.ipynb` (Cabang Flow)
* **Add Input:**
  1. Output notebook **02-preprocessing**: `https://www.kaggle.com/code/farelhasudungan/02-preprocessing/output`.
* **Setting:** Internet **ON** *(atau OFF jika sudah tidak butuh download)*, Accelerator **GPU T4** *(atau CPU)*.
* **Aksi:** klik **Save Version → Save & Run All**.
* **Output (`/kaggle/working/s2_outputs/`):**
  * **Link Kaggle Output:** `https://www.kaggle.com/code/veryardiansyah/s2-test/output`
  * **Berkas:** `s2_best_config.json`, `s2_feature_rankings.csv`, `flow_preprocessor_best.joblib`, `s2_factorial_results.csv`, `s2_per_class_metrics.csv`, `s2_ablation_results.csv`, dan grafik `.png`.
* **Catatan:** pemenang S2 dipilih berdasarkan `Macro_F1_Robust` (kelas dengan support Validation `>= 10`), diikuti `Macro_F1` dan `Benign_FPR` terendah.

---

### Tahap 2 — Jalankan `S3.ipynb` (Setelah S1 & S2 Selesai)

* **Add Input:**
  1. Output notebook `farelhasudungan/02-preprocessing` (`https://www.kaggle.com/code/farelhasudungan/02-preprocessing/output`)
  2. Output notebook **S1** hasil run Anda (yang berisi folder `s1_outputs/`)
  3. Output notebook **S2** hasil run Anda (yang berisi folder `s2_outputs/`)
* **Setting:** Internet **ON**, Accelerator **GPU T4** (`SMOKE = False`, `STANDALONE = False`).
* **Aksi:** klik **Save Version → Save & Run All**.
* **Output (`/kaggle/working/s3_outputs/`):**
  * **Link Kaggle Output:** `https://www.kaggle.com/code/veryardiansyah/s3-test/output`
  * **Berkas:** `s3_flow_leaderboard.csv`, `s3_payload_leaderboard.csv`, `s3_flow_base_models.joblib`, `s3_flow_mlp.pt`, `s3_flow_feature_meta.json`, `s3_s4_base_models.json`, `s3_payload_rf.joblib`, `s3_payload_dnn3.pt`, `s3_payload_cnn_lstm.pt`, `val_probs/*.npy`, `s3_summary.json`, `s3_full_metrics.json`.

---

### Tahap 3 — Jalankan `S4.ipynb` (Setelah S3 Selesai)

* **Add Input:**
  1. Output notebook `farelhasudungan/02-preprocessing` (`https://www.kaggle.com/code/farelhasudungan/02-preprocessing/output`)
  2. Output notebook **S3** hasil run Anda (yang berisi folder `s3_outputs/`)
* **Setting:** Internet **ON**, Accelerator **GPU T4** (`SMOKE = False`).
* **Aksi:** klik **Save Version → Save & Run All**.
* **Output (`/kaggle/working/s4_outputs/`):**
  * **Link Kaggle Output:** `https://www.kaggle.com/code/veryardiansyah/s4-test/output`
  * **Berkas:** `val_probs/best_flow_calibrated.npy`, `val_probs/best_payload_calibrated.npy`, `models/s4_payload_bytestackid.pt`, `models/flow_feature_engineer.joblib`, `models/s4_flow_meta.joblib`, `models/s4_temperatures.json`, `oof_probs/`, `s4_flow_leaderboard.csv`, `s4_payload_leaderboard.csv`, `s4_flow_mcnemar.csv`, `s4_calibration.csv`, `s4_summary.json`.

---

### Tahap 4 — Jalankan `S5.ipynb` (Setelah S4 Selesai)

* **Add Input:**
  1. Output notebook `farelhasudungan/02-preprocessing` (`https://www.kaggle.com/code/farelhasudungan/02-preprocessing/output`)
  2. Output notebook **S4** hasil run Anda (yang berisi folder `s4_outputs/`)
* **Setting:** Internet **ON**, Accelerator **GPU T4**.
* **Aksi:** klik **Save Version → Save & Run All**.
* **Output (`/kaggle/working/s5_outputs/`):**
  * **Link Kaggle Output:** `https://www.kaggle.com/code/veryardiansyah/s5-test/output`
  * **Berkas:** `s5_leaderboard.csv`, `s5_summary.json`, `s5_best_probs.npy`, `s5_e2_lgbm.joblib`, `s5_flow_fe.joblib`, `s5_intermediate_gated_nn.pt`, `s5_pooling_sensitivity.csv`, `s5_per_class_f1_delta.csv`, `s5_confusion_matrices.json`.

---

### Tahap 5 — Jalankan `S6.ipynb` (Setelah S1–S5 Selesai)

* **Add Input (6 input wajib):**
  1. Output notebook `farelhasudungan/02-preprocessing` (`https://www.kaggle.com/code/farelhasudungan/02-preprocessing/output`)
  2. Output notebook **S1** hasil run Anda (`s1_outputs/`)
  3. Output notebook **S2** hasil run Anda (`s2_outputs/`)
  4. Output notebook **S3** hasil run Anda (`s3_outputs/`)
  5. Output notebook **S4** hasil run Anda (`s4_outputs/`)
  6. Output notebook **S5** hasil run Anda (`s5_outputs/`)
* **Setting:** Internet **ON**, Accelerator **GPU T4** (benchmark latensi S6-C otomatis dieksekusi di CPU).
* **Pilihan Split pada Sel 1:**
  * `SPLIT = "val"` — uji alur & cek reproduksi terhadap hasil `S4`/`S5` tanpa membuka test set (tersimpan ke `/kaggle/working/s6_valcheck/`).
  * `SPLIT = "test"` — evaluasi final resmi sekali buka pada test set (tersimpan ke `/kaggle/working/s6_outputs/`).
* **Output (`/kaggle/working/s6_outputs/`):**
  * **Link Kaggle Output:** `https://www.kaggle.com/code/veryardiansyah/s6-test/output`
  * **Berkas:** `s6_preregistration.json`, `s6_final_results.csv`, `s6_significance.csv`, `s6_per_class_f1.csv`, `s6_confusion_H1.png`, `s6a_granularity_5class.csv`, `s6a_error_breakdown.csv`, `s6b_*` (TreeSHAP, Input×Gradient, transparansi fusi), `s6c_efficiency.csv`, `s6_summary.json`, dan `s6_full_metrics.json`.

---

## Ringkasan Matriks Input & Link Output Resmi Kaggle

| Notebook | Versi Berisi Output | Input Wajib di Kaggle (`Add Input`) | Link Output Resmi Kaggle |
| :--- | :--- | :--- | :--- |
| `S1.ipynb` | `S1-with output.ipynb` | [`farelhasudungan/02-preprocessing`](https://www.kaggle.com/code/farelhasudungan/02-preprocessing/output) | [`veryardiansyah/s1-test/output`](https://www.kaggle.com/code/veryardiansyah/s1-test/output) |
| `S2.ipynb` | `S2-with output.ipynb` | [`farelhasudungan/02-preprocessing`](https://www.kaggle.com/code/farelhasudungan/02-preprocessing/output) | [`veryardiansyah/s2-test/output`](https://www.kaggle.com/code/veryardiansyah/s2-test/output) |
| `S3.ipynb` | `S3-with output.ipynb` | `02-preprocessing`, `s1-test`, `s2-test` | [`veryardiansyah/s3-test/output`](https://www.kaggle.com/code/veryardiansyah/s3-test/output) |
| `S4.ipynb` | `S4-with output.ipynb` | `02-preprocessing`, `s3-test` | [`veryardiansyah/s4-test/output`](https://www.kaggle.com/code/veryardiansyah/s4-test/output) |
| `S5.ipynb` | `S5-with output.ipynb` | `02-preprocessing`, `s4-test` | [`veryardiansyah/s5-test/output`](https://www.kaggle.com/code/veryardiansyah/s5-test/output) |
| `S6.ipynb` | `S6-with output.ipynb` | `02-preprocessing`, `s1-test` s.d. `s5-test` | [`veryardiansyah/s6-test/output`](https://www.kaggle.com/code/veryardiansyah/s6-test/output) |
