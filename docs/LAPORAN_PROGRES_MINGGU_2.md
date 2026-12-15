# Laporan Progres Minggu 2 — MultiFusion-IDS

**Final Project Data Mining — Kelompok 8**
Deteksi Intrusi Jaringan IoT Berbasis Ensemble Learning Multimodal pada Dataset ACI-IoT-2023

- **Periode:** 11–15 Desember 2026
- **Branch:** `dev`
- **Alur kerja:** `02_preprocessing` → S1 & S2 → S3 → **S4** → **S5** → **S6**
- **Catatan:** notebook S4 dan S5 adalah **draf awal** yang disiapkan Agil dari output S1–S3 dan dijalankan lokal penuh; PIC (Afsal, Davin) juga mem-push versi Kaggle masing-masing pada 14-12 (`notebooks/06_s1-s4_ensemble_models.ipynb`, `notebooks/07_s5_multimodal_fusion.ipynb`, `docs/S4.md`, `docs/S5.md`); draf lokal Agil kini bernama `docs/S4_draf_agil.md` dan `docs/S5_draf_agil.md`. **S6 memakai pipeline lokal** dan test set **dibuka sekali** pada 15-12 (dengan pra-registrasi).

| Nama | NRP | Skenario |
|---|---|---|
| Farrel Hasudungan Immanuel Limbong | 5025241016 | S1 — Representasi payload |
| Very Ardiansyah | 5025241026 | S2 — Preprocessing flow & imbalance |
| Agil Lukman Hakim Muchdi | 5025241037 | S3 — Benchmark model tunggal |
| Afsal Murtaza | 5025241190 | S4 — Ensemble |
| Davin Adiputra Suryolaksana | 5025241220 | S5 — Fusi multimodal |
| Semua | — | S6 — Evaluasi akhir (test set) & Streamlit |

---

## 1. Ringkasan status

| Tahap | PIC | Status | Hasil utama (validation, Macro-F1 robust) |
|---|---|---|---|
| `02_preprocessing`, S1, S2, S3 | Farrel, Very, Agil | Selesai (minggu 1) | Flow LightGBM 0,9922; payload RF 0,730 |
| S4 — ensemble | Afsal | Draf selesai & dijalankan (37 menit) | Flow stacking LR **0,9938**; payload soft voting **0,7305** |
| S5 — fusi multimodal | Davin | Draf selesai & dijalankan (6 menit) | Routing fusi H1: Track A **0,9889**, Track B **0,9938** |
| S6 — evaluasi final di test | Tim (draf Agil) | Selesai (3 menit) | **Test:** sistem utama S5-H1 **0,9909**; LightGBM tunggal 0,9912; fusi tidak lebih baik |
| Laporan akhir, Streamlit | Tim | Belum mulai | — |

Kode bersama baru: `src/pipeline_common.py` (feature engineering S2, Safe SMOTE, pelatihan PyTorch, Macro-F1 robust) dipakai S4 & S5 agar transformasinya identik dengan S2/S3.

---

## 2. S4 — Ensemble multi-base-model

**Protokol anti-kebocoran:** meta-learner stacking dilatih pada probabilitas **OOF 5-fold** di train (fold resmi `oof_fold` dari 02, SMOTE di dalam fold); bobot weighted voting flow dituning di OOF; bobot payload dituning dengan cross-fitting 2 bagian di validation; ByteStack-ID memakai D1 (base) / D2 (meta). Base model yang dilatih ulang memberi prediksi validation **100% sama** dengan S3.

### 2.1 Cabang flow (176.273 flow validation)

| Metode | Base model | Macro-F1 robust | Macro-F1 12 kelas |
|---|---|---:|---:|
| **Stacking LR (F4)** | LightGBM + XGBoost + RF + MLP | **0,9938** | **0,9943** |
| Weighted soft voting (F3) | LightGBM 0,8 + DT 0,2 (KNN 0) | 0,9926 | 0,9098 |
| Hard / soft voting | LightGBM + KNN + DT | 0,9924 | 0,9097 |
| LightGBM tunggal (S3) | — | 0,9922 | 0,9095 |

- Selisih vs LightGBM tunggal **+0,0015**, bootstrap CI 95% [+0,0001; +0,0033]; McNemar p = 0,19 (belum signifikan).
- Kenaikan per kelas terbesar: UDP Flood +0,016. Set paling beragam (dengan KNN) tidak unggul: KNN mendapat bobot 0.
- Stacking meta LightGBM wajib `reg_lambda` (tanpa itu boosting divergen karena probabilitas OOF hampir 0/1).

### 2.2 Cabang payload (131.995 paket validation)

| Metode | Macro-F1 |
|---|---:|
| **Weighted soft voting (RF 0,9 + CNN S1-E1 0,1)** | **0,7305** |
| Random Forest tunggal (S3) | 0,7300 |
| CNN S1-E1 | 0,6480 |
| ByteStack-ID Integrated Stacking | 0,5833 |

Hipotesis ByteStack-ID (+2–4%) **tidak terbukti** pada konfigurasi ini (base one-vs-all baru 3 epoch).

---

## 3. S5 — Fusi multimodal

- **Track A** = 5.632 flow validation yang punya payload; **Track B** = seluruh 176.273 flow dengan fallback ke $h_{flow}$ bila tanpa payload.
- Payload per flow: mean ≤ 5 paket pertama. Parameter fusi yang dituning di validation selalu **cross-fitted**.

| Pendekatan | Track A | Track B |
|---|---:|---:|
| **H1 — routing: early fusion E2 bila ada payload, $h_{flow}$ bila tidak** | **0,9889** | **0,9938** |
| E2 — early fusion: fitur flow + embedding CNN → LightGBM | 0,9889 | 0,9915 |
| E1 — early fusion: fitur flow + 32 byte pertama → LightGBM | 0,9855 | 0,9915 |
| L1 — late fusion soft voting α = 0,5 | 0,9800 | 0,9926 |
| **Flow-only ($h_{flow}$ S4)** | 0,9771 | 0,9938 |
| L2 — late fusion weighted (α cross-fit) | 0,9771 | 0,9934 |
| L3 — stacking multimodal LR | 0,9572 | 0,9937 |
| Payload-only | 0,9522 | — |
| I1 — intermediate (dual-branch gated) | 0,9407 | 0,8890 |

- Early fusion unggul atas late fusion; hipotesis README (late fusion terbaik) **tidak terbukti** karena cabang flow sudah sangat kuat dan payload lebih lemah.
- Tanpa routing, model early fusion **turun** di Track B (0,9915) karena satu LightGBM lebih lemah daripada stacking 4 model untuk 97% flow tanpa payload.

### 3.1 Apakah setelah fusi benar-benar lebih baik?

Diuji langsung terhadap flow-only pada sampel validation yang sama (`tools/check_fusion_gain.py`, hasil di `results/s5/s5_fusion_gain_check.json`):

| Track | Flow-only | Fusi H1 | Δ Macro-F1 | CI 95% bootstrap (1000×) | Diperbaiki / dirusak | McNemar exact |
|---|---:|---:|---:|---|---:|---:|
| A (5.632 flow) | 0,9771 | 0,9889 | +0,0118 | [0,0000; +0,0303] | **3 / 0** | p = 0,25 |
| B (176.273 flow) | 0,9938 | 0,9938 | +0,00002 | [0; 0] | 3 / 0 | p = 0,25 |

| Sampel yang berubah (Track A) | Prediksi flow | Prediksi fusi |
|---|---|---|
| Vulnerability Scan | Benign ✗ | Vulnerability Scan ✓ |
| DNS Flood | Benign ✗ | DNS Flood ✓ |
| Benign | Port Scan ✗ | Benign ✓ |

**Jawaban: ya, tetapi kecil dan belum terbukti signifikan.**

1. Fusi memperbaiki **3 flow** dan **tidak merusak satu pun**; dua di antaranya serangan yang tadinya lolos sebagai Benign (false negative kritis 58 → 56).
2. Flow-only sudah benar pada **99,88%** flow Track A (hanya 7 salah), jadi ruang perbaikan memang sangat sempit.
3. Kenaikan +0,012 di Track A berasal dari 3 sampel itu pada kelas sangat kecil (Vuln Scan 10 flow, Port Scan 20 flow) — satu sampel menggeser F1 kelas kecil 0,02–0,06.
4. Secara statistik **belum signifikan** (McNemar p = 0,25; CI bootstrap menyentuh 0). Model fusi juga dipilih di validation yang sama, sehingga perlu **konfirmasi di test set (S6)** dengan uji yang sama.

---

## 4. S6 — Evaluasi final di test set

**Protokol:** daftar sistem, sistem utama (**S5-H1**), metrik, dan uji ditulis ke `s6_preregistration.json` sebelum label test dipakai; kode diuji dulu di validation (mereproduksi probabilitas S4/S5 persis). Rincian: `docs/S6.md`.

### 4.1 Hasil test (Macro-F1 robust)

| Sistem | Track A (5.506 flow ber-payload) | Track B (176.274 flow) | Serangan → Benign (B) |
|---|---:|---:|---:|
| LightGBM tunggal (S3) | — | **0,9912** | 86 |
| $h_{flow}$ stacking LR (S4) | 0,9941 | 0,9909 | **70** |
| **S5-H1 (sistem utama)** | 0,9939 | 0,9909 | 71 |
| S5-L2 late fusion α = 0,59 | **0,9968** | 0,9909 | 70 |
| Payload-only | 0,9386 | — | — |

| Uji (pra-registrasi) | Δ Macro-F1 robust | Diperbaiki / dirusak | McNemar |
|---|---:|---:|---:|
| H1 vs flow-only (Track A) | −0,0002 | 1 / 1 | p = 1,00 |
| H1 vs flow-only (Track B) | 0,0000 | 1 / 1 | p = 1,00 |
| $h_{flow}$ vs LightGBM (Track B) | −0,0003 | 52 / 31 | p = 0,028 |

**Jawaban akhir "apakah fusi lebih baik?": tidak di test.** Kenaikan kecil di validation (3 flow) tidak berulang — di test fusi memperbaiki 1 dan merusak 1 flow. Ensemble flow memang lebih banyak benar per sampel (52 vs 31, signifikan) dan mengurangi serangan yang lolos (86 → 70), tetapi Macro-F1 robust turun tipis karena F1 UDP Flood (118 flow) turun 0,930 → 0,925.

### 4.2 S6-A, S6-B, S6-C (ringkas)

- **12 vs 5 kelas:** kesalahan intra-kategori = 0 — semua kesalahan adalah Benign ↔ serangan. Model 5 kategori langsung setara (Macro-F1 5 kategori robust 0,9984 vs 0,9983 post-hoc).
- **SHAP flow:** SYN Flood ← `SYN Flag Count`; Slowloris ← port 80; DNS Flood ← port 53; Dictionary Attack ← port 22 (SSH); Port Scan ← `RST Flag Count`; fitur global terkuat `Idle Max`.
- **Atribusi payload:** Slowloris ← teks header HTTP (`T`, `e`, spasi), Dictionary ← `s`, `u`, `-`, `h` (pola SSH), SYN Flood ← `X`, `0xFF`.
- **Transparansi fusi:** early fusion E2 mengambil 95% keputusan dari fitur flow dan hanya 4,7% dari payload; late fusion L2 memberi porsi eksplisit 59/41.
- **Efisiensi CPU:** LightGBM 0,95 ms/flow & 4,8 MB; S5-H1 38,7 ms/flow & 45,9 MB (~40× lebih lambat untuk kualitas setara).

### 4.3 Cek ulang versi Kaggle tim

- Test set aman di kedua notebook tim.
- S4 Afsal: pemenang S2 berganti ke `I3` (S2.md `I2`) — perlu kesepakatan.
- S5 Davin: notebook di-push tanpa output; Track B memakai Macro-F1 12 kelas (bukan robust); E1/E2 LightGBM gagal karena `class_weight='balanced'` (bug, perbaiki dengan SMOTE I2/I3 atau `reg_lambda`); belum ada uji signifikansi.

---

## 5. Kendala & catatan

| Kendala | Dampak | Tindak lanjut |
|---|---|---|
| Model flow sudah ~0,99 | Ensemble & fusi hanya menambah sangat sedikit | Laporkan uji signifikansi, bukan hanya selisih angka |
| Hanya 3,2% flow punya payload | Fusi hampir tidak menggeser hasil keseluruhan | Laporkan Track A dan Track B terpisah |
| ByteStack-ID (S4-P2) di bawah CNN tunggal | Hipotesis [3] tidak terbukti | Afsal: tambah epoch base OvA, coba focal loss |
| Intermediate fusion (S5-I1) tidak stabil | Track B 0,889 | Davin: learning rate lebih kecil + scheduler, input $h_{flow}$ |
| Hasil `results/` tidak ikut git | Teman harus menjalankan ulang notebook | Bagikan `results/s4`, `results/s5` atau jalankan ulang (37 + 6 menit) |

## 6. Rencana minggu 3 (usulan, perlu disepakati tim)

| Pekerjaan | PIC |
|---|---|
| Review & sempurnakan S4 (ByteStack-ID, analisis tambahan) | Afsal |
| Review & sempurnakan S5 (I1, L3), finalisasi model fusi | Davin |
| Sepakati versi final S4/S5 (lokal vs Kaggle) dan konfigurasi S2 (`I2`/`I3`); test **tidak dibuka lagi** untuk memilih model | Tim |
| Aplikasi Streamlit: LightGBM (cepat) + demo multimodal S5-H1 (citra payload, probabilitas flow vs payload, SHAP) | Agil |
| Laporan akhir | Tim |

## Lampiran: lokasi berkas

| Berkas | Isi |
|---|---|
| `notebooks/06_s4_ensemble.ipynb`, `docs/S4_draf_agil.md` | S4 (draf lokal, dipakai S6) |
| `notebooks/07_s5_fusion.ipynb`, `docs/S5_draf_agil.md` | S5 (draf lokal, dipakai S6) |
| `notebooks/06_s1-s4_ensemble_models.ipynb`, `docs/S4.md` | S4 versi Kaggle Afsal |
| `notebooks/07_s5_multimodal_fusion.ipynb`, `docs/S5.md` | S5 versi Kaggle Davin |
| `notebooks/08_s6_final_evaluation.ipynb`, `docs/S6.md` | S6 |
| `src/pipeline_common.py` | kode bersama S3–S5 |
| `results/s4/`, `results/s5/`, `results/s6/` (lokal, tidak di-commit) | leaderboard, model tersimpan, probabilitas, uji fusi, hasil test |
