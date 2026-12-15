# Skenario 4 (S4) — Ensemble Learning Multi-Base-Model (Flow & Payload)

- **Notebook:** `notebooks/06_s4_ensemble.ipynb` (sumber: `06_s4_ensemble.py`), output run tersimpan di notebook.
- **PIC:** Afsal Murtaza (`5025241190`). Draf ini disiapkan Agil dan dijalankan lokal sebagai titik awal; silakan dilanjutkan/diubah.
- **Alur (README):** `02_preprocessing` → S1 & S2 → S3 → **S4** → S5.
- **Kode bersama:** `src/pipeline_common.py` (feature engineering S2, Safe SMOTE, pelatihan PyTorch, Macro-F1 robust) — dipakai S4 dan S5.
- **Lama run:** 37 menit (CPU laptop, data penuh). Test set **tidak dibuka**.

## 1. Masukan

| Dari | Isi yang dipakai |
|---|---|
| S2 | `F0_AllClean` (93 fitur) + `I2` Safe SMOTE; ranking MI untuk KNN |
| S3 | Rekomendasi base model set A (`s3_s4_base_models.json`) dan hyperparameter tiap model (iterasi terbaik, k, kedalaman, epoch) |
| S1 | Bobot CNN S1-E1 + scaler header |
| 02 | `oof_fold` (5 fold OOF di train) dan `bytestack_subsplit` (D1/D2 untuk ByteStack-ID) |

Hyperparameter **dibekukan** dari S3 dan base model dilatih tanpa early stopping di validation, sehingga OOF maupun model akhir tidak "mengintip" validation.
**Cek reproduksi:** base model yang dilatih ulang di S4 menghasilkan prediksi validation yang **100% sama** dengan S3 (MLP 99,4%).

## 2. Protokol anti-kebocoran

- **Stacking (F4/F5):** meta-learner dilatih pada probabilitas **OOF 5-fold** di train (fold resmi `oof_fold`); SMOTE dijalankan **di dalam** data latih tiap fold.
- **Weighted soft voting flow (F3):** bobot dituning di OOF train (grid simplex langkah 0,1), bukan di validation.
- **Weighted soft voting payload (P1):** bobot dituning dengan **cross-fitting 2 bagian** di validation (dikelompokkan per `flow_uid`): bobot dari bagian 1 menilai bagian 2 dan sebaliknya.
- **ByteStack-ID (P2):** base one-vs-all dilatih di **D1**, meta-learner di **D2** (15% D2 untuk early stopping).

## 3. Hasil cabang Flow (validation, 176.273 flow)

| Metode | Set | Macro-F1 robust | Macro-F1 12 kelas | Benign FPR | Log-loss |
|---|---|---:|---:|---:|---:|
| **F4 stacking LR** | **B** | **0,9938** | **0,9943** | 0,53% | 0,0054 |
| F3 weighted soft (LGBM 0,8 + DT 0,2) | A | 0,9926 | 0,9098 | 0,52% | 0,0060 |
| F1 hard voting | A | 0,9924 | 0,9097 | 0,56% | 0,0185 |
| F2 soft voting | A | 0,9924 | 0,9097 | 0,54% | 0,0096 |
| F4 stacking LR | A | 0,9923 | 0,9096 | 0,55% | 0,0057 |
| LightGBM (tunggal terbaik S3) | — | 0,9922 | 0,9095 | 0,54% | 0,0059 |
| XGBoost (tunggal) / F3 set B | — / B | 0,9918 | 0,9925 | 0,57% | 0,0057 |
| F5 stacking LightGBM | B | 0,9915 | 0,9088 | 0,56% | 0,0055 |
| F2 / F1 voting | B | 0,9913 | 0,9920 | 0,58% | 0,024 |
| F5 stacking LightGBM | A | 0,9898 | 0,9073 | 0,55% | 0,0059 |

Set A = LightGBM + KNN + Decision Tree (rekomendasi S3); set B = LightGBM + XGBoost + Random Forest + MLP (hipotesis README).

**Ensemble terbaik vs LightGBM tunggal:**

- Selisih Macro-F1 robust **+0,0015**; bootstrap 200× CI 95% **[+0,0001; +0,0033]**.
- McNemar: ensemble benar/tunggal salah 41 kasus vs sebaliknya 29 → **p = 0,19** (belum signifikan pada α = 0,05).
- Kenaikan per kelas terbesar: **UDP Flood +0,016** (0,943 → 0,959), SYN Flood +0,0007. ARP Spoofing (1 sampel) kini terdeteksi, sehingga Macro-F1 12 kelas naik ke 0,994.
- Kalibrasi: temperature terbaik di OOF = 1,0 (stacking LR sudah terkalibrasi; log-loss 0,0054, Brier 0,0028).

**Temuan:**

1. Hipotesis README sebagian terbukti: stacking LR pada set heterogen **B** adalah yang terbaik, tetapi kenaikannya kecil karena model tunggal sudah ~0,992.
2. Weighted soft voting set B memberi seluruh bobot ke XGBoost (bobot lain 0), jadi setara model tunggal.
3. Set A (paling beragam) tidak unggul: KNN mendapat bobot 0. Keragaman tanpa akurasi yang cukup tidak membantu.
4. Stacking meta LightGBM wajib diregularisasi (`reg_lambda=1`); tanpa itu boosting divergen karena probabilitas OOF hampir 0/1 (uji smoke: Macro-F1 meta di train 0,21).

## 4. Hasil cabang Payload (validation, 131.995 paket)

| Metode | Macro-F1 | Benign FPR | Catatan |
|---|---:|---:|---|
| **P1 weighted soft (cross-fit)** | **0,7305** | 0,10% | bobot RF 0,9 + CNN S1-E1 0,1 + DNN 0 (kedua bagian sama) |
| Random Forest (tunggal) | 0,7300 | 0,09% | terbaik S3 |
| P1 soft seragam | 0,7189 | 0,21% | |
| CNN S1-E1 | 0,6480 | 0,50% | bobot S1 |
| DNN3 | 0,6184 | 2,66% | |
| P2 ByteStack-ID Integrated Stacking | 0,5833 | 1,94% | 9 base OvA × 3 epoch, meta 20 epoch |

**Temuan:** hipotesis ByteStack-ID (+2–4% [3]) **tidak terbukti** pada konfigurasi ini; P2 di bawah CNN tunggal S1. Kemungkinan penyebab: base OvA hanya 3 epoch dan kelas positif sangat kecil (OS Scan 51, UDP Flood 40 paket di D1). **Saran untuk Afsal:** naikkan epoch OvA (mis. 8–10), coba focal loss untuk OvA kelas langka, lalu jalankan ulang bagian 10 saja.

## 5. Keluaran untuk S5 (`results/s4/`, tidak di-commit)

| File | Isi |
|---|---|
| `s4_best_config.json` | $h_{flow}$ = `setB_F4_stack_lr` (T = 1,0), $h_{payload}$ = `P1_wsoft_crossfit` + bobot deployment |
| `s4_h_flow_val_probs.npy` | probabilitas $h_{flow}$, urutan = `flows_val.parquet` |
| `s4_h_flow_oof_probs.npy` | OOF $h_{flow}$ di train (urutan `flows_train.parquet`) |
| `s4_h_payload_val_probs.npy` | probabilitas $h_{payload}$ per paket, urutan = `payload_meta_val.parquet` |
| `models/` | base model flow (joblib), meta-learner, feature engineer, RF/DNN payload, ByteStack — untuk S6 |
| `oof/` | cache OOF per base model (run ulang melewati model yang sudah ada) |

## 6. Cara menjalankan

```powershell
.venv\Scripts\python.exe tools\run_notebook.py notebooks\06_s4_ensemble.ipynb
```

`S4_SMOKE=1` untuk uji cepat (subsampel, output `results/s4_smoke`). Notebook disunting di `06_s4_ensemble.py` lalu dikonversi: `.venv\Scripts\python.exe tools\py2nb.py notebooks\06_s4_ensemble.py`.
