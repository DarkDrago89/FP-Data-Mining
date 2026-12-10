# Laporan Progres Minggu 1 — MultiFusion-IDS

**Final Project Data Mining — Kelompok 8**
Deteksi Intrusi Jaringan IoT Berbasis Ensemble Learning Multimodal pada Dataset ACI-IoT-2023

- **Periode:** 2–10 Desember 2026 (penugasan pertama → hasil S1, S2, S3)
- **Branch:** `dev`
- **Alur kerja:** `01_eda_audit` → `02_preprocessing` → **S1** & **S2** → **S3** → S4 → S5 → S6

| Nama | NRP | Skenario |
|---|---|---|
| Farrel Hasudungan Immanuel Limbong | 5025241016 | S1 — Representasi payload |
| Very Ardiansyah | 5025241026 | S2 — Preprocessing flow & imbalance |
| Agil Lukman Hakim Muchdi | 5025241037 | S3 — Benchmark model tunggal (flow & payload) |
| Afsal Murtaza | 5025241190 | S4 — Ensemble |
| Davin Adiputra Suryolaksana | 5025241220 | S5 — Fusi multimodal |
| Semua | — | S6 — Evaluasi akhir (test set) & Streamlit |

---

## 1. Ringkasan status

| Tahap | PIC | Status | Hasil utama (validation) |
|---|---|---|---|
| Judul, deskripsi, referensi | Tim | Selesai | Judul & 12 referensi IEEE/ScienceDirect di Claude Doc |
| README, rancangan skenario | Agil, Farrel | Selesai | `README.md`, `docs/PREPROCESSING.md`, `docs/CODE_GUIDE.md` |
| `01_eda_audit` | Farrel | Selesai | EDA & audit awal data mentah |
| `02_preprocessing` (P0–P6) | Farrel | Selesai | 1,175 juta flow & 627 ribu paket bersih, 99,3% paket tertaut ke flow |
| S1 — representasi payload | Farrel | Selesai | `S1-E1` Macro-F1 **0,6495** |
| S2 — preprocessing flow | Very | Selesai | `F0_AllClean` + `I2` (Safe SMOTE) LightGBM Macro-F1 **0,9931** |
| S3 — benchmark model tunggal | Agil | Selesai | Flow: LightGBM **0,9922** (robust); Payload: Random Forest **0,730** |
| S4 — ensemble | Afsal | Belum mulai | Input dari S3 sudah tersedia |
| S5 — fusi multimodal | Davin | Belum mulai | Input dari S1–S3 sudah tersedia |
| S6, laporan akhir, Streamlit | Tim | Belum mulai | — |

---

## 2. Dataset & preprocessing (`02_preprocessing`)

Dua modalitas ACI-IoT-2023 dipakai: **flow** (CSV CICFlowMeter, tabular) dan **payload paket** (byte mentah, tidak terstruktur).

| Langkah | Hasil |
|---|---|
| P1 pembersihan flow | 1.231.411 → **1.175.153** flow. 56.258 duplikat persis dibuang (35.964 di antaranya Ping Sweep yang tercatat ganda). 2.839 nilai ±Inf → NaN, 6 kolom konstan dibuang, 70 fitur statistik aktif, 0 konflik label. |
| P1' pembersihan payload | 631.486 → **627.244** paket (4.242 duplikat). 0 hex rusak. |
| P2 label | 12 kelas halus → 5 kategori (Benign, Recon, DoS, Brute Force, Spoofing). |
| P3 penautan flow ↔ paket | Kunci 5-tuple kanonik + jendela waktu ±1 detik. **99,3%** paket tertaut, kesepakatan label paket–flow **100%**. Hanya 3,2% flow yang punya paket payload. |
| P4 split | Sekali di level flow, 70/15/15 bertingkat per kelas. Paket mewarisi split flow-nya. Flow: 822.606 / 176.273 / 176.274. Paket: 439.973 / 131.995 / 55.211. |
| P5 representasi | Flow: 93 fitur (70 numerik + encoding protokol & port). Payload: 1.024 byte mentah + histogram frekuensi 256 byte. |
| P6 anti-kebocoran | Semua pemeriksaan lolos. Transformasi & resampling hanya di-fit pada train; **test dikunci sampai S6**. |

Masalah yang ditemukan dan diperbaiki: timestamp flow CSV memakai tiga format campuran, termasuk `yyyy-dd-mm` untuk 1–2 November. Tanpa perbaikan, 392.066 timestamp gagal dibaca dan penautan payload gagal.

---

## 3. S1 — Representasi payload (Farrel)

Membandingkan cara mengubah byte payload menjadi input model:

| ID | Representasi | Model | Macro-F1 |
|---|---|---|---:|
| **S1-E1** | Citra frekuensi byte 16×16 + 3 fitur header (`sttl`, `total_len`, `protocol`) | ByteStackConcatCNN | **0,6495** |
| S1-C1 | Citra grayscale 16×16 (256 byte) | 2D-CNN | 0,646 |
| S1-A2-RF | Prefix 64 byte | Random Forest | 0,640 |
| S1-C2 | Citra grayscale 28×28 (784 byte) | 2D-CNN | 0,638 |
| S1-D1 | Citra frekuensi byte 16×16 (ByteStack-ID) | ByteStackConcatCNN | 0,628 |
| S1-B1..B3 | Sekuens byte 1D (256/784/1.024) | 1D-CNN | 0,466–0,551 |

Temuan: representasi 2D (citra) lebih baik daripada sekuens 1D, dan menambahkan fitur header memberi kenaikan kecil. Hasil berhasil direproduksi ulang di laptop (0,648).

---

## 4. S2 — Preprocessing flow & imbalance (Very)

Desain faktorial: 5 level fitur (F0 semua fitur, F1 IPFIX 6 fitur, F2 Mutual Information Top-20, F3 Tree Gain Top-20, F4 PCA 95% = 28 dimensi) × 4 strategi imbalance (I0 tanpa, I1 class weight, I2 Safe SMOTE cap 30.000, I3 hybrid RUS 45.000 + SMOTE 15.000) × 2 evaluator (LightGBM, MLP).

| Konfigurasi | LightGBM Macro-F1 |
|---|---:|
| **F0 + I2 (pemenang)** | **0,9931** (reproduksi lokal: 0,9928) |
| F0 + I3 | 0,987 |
| F0 + I1 | 0,907 |
| F2 (MI Top-20) + I2 | 0,989 |
| F1 (IPFIX 6 fitur) + I2 | 0,625 |
| F0 + I0 (tanpa penanganan) | 0,05–0,41 (tidak stabil) |

Temuan: penanganan imbalance wajib (tanpa itu LightGBM gagal total). Seleksi fitur ke 20 fitur hanya menurunkan sedikit, sedangkan 6 fitur IPFIX tidak cukup. Kolom `Connection Type` diaudit sebagai potensi *shortcut* dan tidak dipakai sebagai fitur.

---

## 5. S3 — Benchmark model tunggal (Agil)

**Tujuan:** membandingkan model tunggal lintas paradigma pada tiap modalitas, lalu memilih base model yang beragam untuk ensemble S4.
**Input:** konfigurasi pemenang S2 (`F0` + `I2`, ranking MI) dan model pemenang S1 (`S1-E1`, bobot dimuat langsung).
**Notebook:** `notebooks/05_s3_single_models.ipynb`, output run tersimpan di dalam notebook, total waktu 19,7 menit di CPU.

### 5.1 Metrik utama: Macro-F1 robust

ARP Spoofing hanya punya **1 sampel** di validation, sehingga benar/salah pada satu sampel itu menggeser Macro-F1 12 kelas sekitar ±0,08. Contohnya, XGBoost 0,9925 vs LightGBM 0,9095 hanya karena sampel tersebut. Karena itu peringkat S3 memakai **Macro-F1 robust**: rata-rata F1 dari kelas yang punya ≥ 10 sampel di validation. Macro-F1 12 kelas tetap dilaporkan.

### 5.2 Cabang flow (176.273 flow validation)

| Model | Keluarga | Macro-F1 robust | Macro-F1 12 kelas | Benign FPR | ms / 1.000 flow |
|---|---|---:|---:|---:|---:|
| **LightGBM** | Gradient boosting | **0,9922** | 0,9095 | 0,54% | 8 |
| XGBoost | Gradient boosting | 0,9918 | 0,9925 | 0,57% | 5 |
| Random Forest | Bagging tree | 0,9891 | 0,9067 | 0,55% | 37 |
| Decision Tree | Single tree | 0,9890 | 0,9066 | 0,57% | 0,2 |
| KNN (Top-20 MI) | Instance-based | 0,9365 | 0,8584 | 1,99% | 215 |
| MLP | Neural network | 0,8867 | 0,8174 | 3,64% | 0,5 |
| Logistic Regression | Linear | 0,8142 | 0,7521 | 7,40% | 0,4 |

- Model berbasis pohon unggul jelas. Kelas tersulit adalah **UDP Flood** (F1 0,91–0,94 pada pohon, 0,06–0,48 pada LR/MLP/KNN).
- Keragaman prediksi: keempat model pohon hampir kembar (kappa ≈ 0,999), sedangkan LR/MLP/KNN membuat kesalahan yang berbeda (error overlap 0,03–0,18).

### 5.3 Cabang payload (131.995 paket validation)

| Model | Macro-F1 | Benign FPR |
|---|---:|---:|
| **Random Forest** (representasi S1) | **0,730** | 0,09% |
| S1-E1 (model terbaik S1) | 0,648 | 0,50% |
| DNN 3 layer | 0,613 | 1,08% |
| 1D-CNN + LSTM | 0,572 | 0,32% |
| Logistic Regression | 0,492 | 12,2% |

Hipotesis awal di README (CNN mengungguli model klasik pada payload) **tidak terbukti**: Random Forest lebih baik 0,08. UDP Flood dan OS Scan hampir tidak dikenali dari payload.

### 5.4 Uji pembanding

S3 juga dijalankan dalam mode *standalone* (konfigurasi dari dokumen tim, model S1 dilatih ulang). Hasil flow identik, kecuali KNN (selisih 0,0019). Model S1 yang dilatih ulang mendapat 0,663 vs 0,648 saat dimuat, selisih yang wajar karena pelatihan ulang CNN memberi variasi.

### 5.5 Keluaran untuk S4

Rekomendasi base model flow: **LightGBM + KNN + Decision Tree** (`results/s3/s3_s4_base_models.json`). Dipilih otomatis oleh `src/s3_selection.py` dengan aturan:

1. Performa layak: selisih ≤ 0,06 dari model terbaik dan Benign FPR ≤ max(2%, 2× terbaik).
2. Minimal 3 base model, sesuai ketentuan FP bahwa ensemble harus terdiri dari beberapa base model.
3. Greedy keragaman: pilih model yang paling tidak sepakat (kappa terkecil) dengan model terpilih, utamakan keluarga algoritma baru.
4. Maksimal 2 model berbasis pohon.

Model payload tunggal terbaik: **Random Forest**. Probabilitas validation tiap model disimpan di `results/s3/val_probs/`.

---

## 6. Kendala & catatan untuk tim

| Kendala | Dampak | Tindak lanjut |
|---|---|---|
| ARP Spoofing hanya 5 flow (3/1/1) dan tanpa payload | Macro-F1 12 kelas tidak stabil, pemilihan model bisa salah arah | Laporkan Macro-F1 robust; S4/S5 disarankan memakai metrik yang sama |
| Notebook S1 tidak menyimpan pemenang `S1-E1` | `s1_best_config.json` dan bobot model tidak ada untuk tahap berikutnya | Perbaikan 2 baris sudah ditulis di `docs/S3.md` §9 (Farrel) |
| Kolom `oof_fold` di `flows_*.parquet` ikut terbaca sebagai fitur | Kebocoran informasi fold ke model | Buang sebelum fit (sudah dilakukan di S3) |
| S2 memakai split sendiri, bukan `splits.parquet` | Hasil S2 tidak langsung sebanding dengan skenario lain | Diskusikan dengan Very; saat dipakai S3 pada split resmi, konfigurasi pemenang S2 tetap memberi Macro-F1 robust 0,99 |
| Hanya 3,2% flow yang punya payload; ICMP Flood tanpa paket di test | Fusi S5 sebagian besar akan kembali ke model flow | Rancang fallback ke model flow di S5 |
| KNN lambat saat inferensi (±215 ms / 1.000 flow) | Perlu diperhitungkan untuk Streamlit | Pertimbangkan di S4/S6 |

---

## 7. Rencana minggu 2 (usulan, perlu disepakati tim)

| Pekerjaan | PIC |
|---|---|
| Perbaiki penyimpanan `S1-E1` di notebook S1, siapkan ekstraktor embedding untuk S5 | Farrel |
| Rapikan S2 agar memakai `splits.parquet` resmi | Very |
| S4: ensemble flow (hard/soft/weighted voting, OOF stacking) dari base model S3; ByteStack-ID stacking untuk payload | Afsal |
| S5: early fusion (embedding CNN + fitur flow) dan late fusion (soft voting/stacking antar modalitas) | Davin |
| Dukungan S4/S5 (format probabilitas, metrik robust); mulai kerangka Streamlit | Agil |
| Mulai menyusun laporan akhir (bab pendahuluan, dataset, metodologi) | Tim |

---

## Lampiran: lokasi berkas

| Berkas | Isi |
|---|---|
| `notebooks/02_preprocessing.ipynb` | Pipeline P0–P6 |
| `notebooks/03_s1_payload_repr.ipynb` | S1 |
| `notebooks/04_s2_flow_preproc.ipynb`, `docs/S2.md` | S2 |
| `notebooks/05_s3_single_models.ipynb`, `docs/S3.md`, `src/s3_selection.py` | S3 |
| `results/s3/` (lokal, tidak di-commit) | Leaderboard, matriks keragaman, confusion matrix, probabilitas validation |
