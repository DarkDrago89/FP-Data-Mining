# Panduan Teknis & Desain Preprocessing MultiFusion-IDS (ACI-IoT-2023)

> **Dokumen Pendamping:** [README Utama Proyek](../README.md)  
> **Dataset Target:** `emilynack/aci-iot-network-traffic-dataset-2023` (Kaggle Versi 7)  
---

## Daftar Isi

1. [Tujuan, Batasan Komputasi, & Kontrak Anti-Leakage](#1-tujuan-batasan-komputasi--kontrak-anti-leakage)
2. [Audit Skema & Anomali Data Mentah](#2-audit-skema--anomali-data-mentah)
3. [Pipeline Preprocessing Terperinci (Tahap P0 – P6)](#3-pipeline-preprocessing-terperinci-tahap-p0--p6)
   - [P0 - Pembuatan Development Sample Lokal](#p0--pembuatan-development-sample-lokal)
   - [P1 - Pembersihan & Normalisasi Cabang Flow](#p1--pembersihan--normalisasi-cabang-flow)
   - [P1' - Streaming Cleaning Cabang Payload](#p1--streaming-cleaning-cabang-payload)
   - [P2 - Penyeragaman Taksonomi Label & Kebijakan Kelas Ekstrem](#p2--penyeragaman-taksonomi-label--kebijakan-kelas-ekstrem)
   - [P3 - Penautan Paket ke Flow (Cross-Modal Alignment)](#p3--penautan-paket-ke-flow-cross-modal-alignment)
   - [P4 - Pembagian Data Terpadu (Unified Flow-Level Split)](#p4--pembagian-data-terpadu-unified-flow-level-split)
   - [P5a - Feature Engineering & Transformasi Cabang Flow](#p5a--feature-engineering--transformasi-cabang-flow)
   - [P5b - Konstruksi 4 Representasi Cabang Payload](#p5b--konstruksi-4-representasi-cabang-payload)
   - [P5c - Agregasi Multi-Paket ke Level Flow & Zero-Payload Handling](#p5c--agregasi-multi-paket-ke-level-flow--zero-payload-handling)
   - [P6 - Spesifikasi Artefak Keluaran & Anggaran Penyimpanan](#p6--spesifikasi-artefak-keluaran--anggaran-penyimpanan)

---

## 1. Tujuan, Batasan Komputasi, & Kontrak Anti-Leakage

### 1.1 Tujuan Pipeline Preprocessing

Pipeline ini dirancang untuk mengubah dua file mentah berukuran besar (`ACI-IoT-2023.csv` sebesar 626 MB dan `ACI-IoT-2023-Payload.csv` sebesar 5,5 GB) menjadi **satu paket dataset multimodal bersih, terverifikasi, dan siap latih** dengan **satu split bersama (`splits.parquet`)** untuk seluruh skenario S1–S6.

- **Goals (Target Utama):**
  1. **Reproducible 100%:** Seed tetap (`RANDOM_STATE = 42`), semua langkah berjalan lewat modul Python deterministik di `src/`, bukan manipulasi manual.
  2. **Adil Lintas Skenario:** S1, S2, S3, S4, S5, dan S6 mengevaluasi performa pada indeks validasi dan indeks test yang persis sama.
  3. **Hemat Memori & Kuota:** Pemrosesan file 5,5 GB tidak pernah melebihi kapasitas RAM Kaggle (±30 GB) dan keluaran olahan cukup ringkas untuk di-mount ulang atau diunduh sebagian.
  4. **Transparan untuk Laporan:** Setiap tahap otomatis mencatat statistik sebelum–sesudah ke `preprocess_report.json` (jumlah baris dibuang, persentase penautan, konflik label, distribusi kelas).
- **Non-Goals (Di Luar Cakupan Dokumen Ini):** Pelatihan akhir model S1–S5, pencarian *hyperparameter* mendalam, dan kode UI Streamlit.
- **Anti-Goals (Hal yang Dilarang Keras):** Mendapatkan skor tinggi secara semu akibat kebocoran data (*data leakage*), mengabaikan flow tanpa payload saat evaluasi akhir, atau mencocokkan flow dan paket secara acak berdasarkan kesamaan label.

### 1.2 Strategi Lingkungan Komputasi

| Strategi | Kelebihan | Kekurangan |
|---|---|---|
| **Kaggle Notebook + Dev Sample Lokal** | 0 GB unduhan data mentah, RAM ±30 GB + GPU T4/P100 gratis, logika `src/` tetap bisa diuji cepat di laptop. | Perlu sinkronisasi skrip `src/` ke Kaggle Dataset/GitHub. |
| Unduh Flow CSV saja ke laptop | Iterasi cabang flow cepat di lokal. | Tetap butuh ratusan MB kuota dan cabang payload tetap harus di Kaggle. |
| Unduh semua data mentah (±6,1 GB) | Tidak tergantung sesi cloud. | Boros kuota internet & melambatkan iterasi tanpa GPU di laptop CPU-only. |

**Alur Eksekusi Tim:**
1. Buat **Development Sample (P0)** di Kaggle (ukuran ±30–60 MB) → unduh sekali ke laptop.
2. Tulis & uji modul `src/` + `pytest tests/test_preprocessing.py` secara lokal hingga semua *assertion* hijau.
3. Jalankan pipeline penuh (`02_preprocessing.ipynb`) di Kaggle → simpan artefak olahan sebagai **Kaggle Dataset Output** tim → seluruh PIC S1–S6 tinggal melakukan *Add Input* ke artefak olahan tersebut.

### 1.3 Enam Aturan Emas Pencegahan Kebocoran Data (*Zero Data Leakage Contract*)

Dalam riset NIDS, kesalahan preprocessing sangat sering menghasilkan F1 semu sebesar 99,9% yang langsung runtuh saat dipakai di jaringan nyata. Tabel berikut merangkum 6 jebakan fatal dan pencegahan wajib di pipeline kita:

| # | Kesalahan Umum (*Leakage Trap*) | Mengapa Berbahaya? | Aturan Wajib di MultiFusion-IDS |
|---|---|---|---|
| **1** | **Random split di level paket** (bukan level flow) | Paket ke-1 dan ke-2 dari koneksi serangan yang sama terpecah ke Train dan Test; CNN tinggal menghafal isi sesi yang sama. | Split dilakukan **sekali di level `flow_uid` (P4)**; seluruh paket tertaut **mewarisi split induk flow-nya**. |
| **2** | **Fit Scaler / Imputer / PCA / SMOTE sebelum split** | Statistik rata-rata, median, varians, atau tetangga sintetis SMOTE menyerap informasi dari data Test/Val. | Imputasi, `signed_log1p`, `StandardScaler`, seleksi fitur, PCA, *Benign capping*, dan SMOTE **HANYA di-fit pada Train Split**. |
| **3** | **Memasukkan IP, Flow ID, Src Port, atau Timestamp sebagai fitur** | Di ACI-IoT-2023 hanya ada 1 laptop penyerang Kali Linux [1]. Model cukup menghafal IP penyerang atau jam serangan, bukan pola serangannya! | `Flow ID`, `Src IP`, `Dst IP`, `Src Port`, `Timestamp` **hanya dipakai di P1–P3**, lalu **wajib dibuang di P5a/P5b** [2, 4]. |
| **4** | **Memasangkan Flow dan Paket berdasarkan kesamaan `Label`** | Menciptakan pasangan multimodal fiktif (*synthetic pairing*) yang tidak pernah terjadi di dunia nyata. | Penautan P3 **murni memakai `canonical 5-tuple` + jendela waktu**; kolom `label` tidak boleh disentuh saat pencocokan. |
| **5** | **Melatih Meta-Learner Stacking pada prediksi *in-sample* Train** | Base model seperti RF/XGBoost hampir 100% akurat di data latihnya sendiri, sehingga meta-learner gagal belajar bobot kalibrasi asli. | Meta-learner S4/S5 **wajib dilatih dari Out-of-Fold (OOF) Stratified 5-Fold CV** atau sub-split terpisah $D_1 / D_2$ di dalam Train [3]. |
| **6** | **Menjadikan `Connection Type` fitur mentah tanpa audit** | Jika hampir semua serangan berasal dari jalur *wired* sementara banyak perangkat IoT normal lewat *wireless*, fitur ini menjadi *spurious shortcut*. | `Connection Type` **diaudit di EDA** (uji kontingensi & ablasi S2) dan secara default **dikeluarkan dari fitur utama**. |

---

## 2. Audit Skema & Anomali Data Mentah

Sebelum menulis kode pembersihan, tim wajib memahami kondisi aktual kedua file sumber beserta anomali yang sudah teridentifikasi dari paper ACI-IoT-2023 [1], Payload-Byte [2], dan pratinjau Kaggle Versi 7:

### 2.1 File 1: `ACI-IoT-2023.csv` (Flow Tabular - 626 MB, 1.231.411 baris, 85 kolom)

| Jenis Anomali | Penyebab Teknis di Data Asli | Dampak Jika Diabaikan | Penanganan di Pipeline |
|---|---|---|---|
| **Spasi tersembunyi pada nama kolom** | Ekspor standar `CICFlowMeter-3.0` kerap menyertakan spasi di awal/akhir header (mis. `' Flow Duration'`). | `KeyError` saat mengakses nama kolom lintas skrip. | `df.columns = df.columns.str.strip()` (P1.1). |
| **Format `Timestamp` campuran & zona waktu lokal** | Sebagian hari terekam sebagai `dd/mm/yyyy` dan sebagian `mm/dd/yyyy`; selain itu waktu memakai **EDT (UTC−4)**, sementara Payload CSV memakai **Unix Epoch UTC** [1]. | Gagal total saat menautkan paket ke flow di P3 (selisih 4 jam atau bulan tertukar hari!). | Parser disambiguasi berbasis rentang tanggal valid **30 Okt–3 Nov 2023** + konversi eksplisit EDT → UTC epoch (P1.2). |
| **Nilai `Infinity` (`Inf`, `-Inf`) dan `NaN`** | Pada flow singkat 1-paket atau sub-mikrodetik, `Flow Duration == 0`. Pembagian `Total Bytes / Flow Duration` menghasilkan `Inf` atau `NaN` (`0/0`) pada `Flow Bytes/s` & `Flow Packets/s`. | `ValueError` pada Scikit-Learn/PyTorch, gradien `NaN` pada MLP. | Ganti `±Inf` → `NaN` di P1.3, buat flag biner opsional, lalu **imputasi median Train** di P5a. |
| **Kolom konstan (*zero-variance*)** | Beberapa counter CICFlowMeter (mis. flag `URG`/`CWR`/Bulk tertentu) bernilai `0` di seluruh baris. | Membuang memori, memicu pembagian nol saat standarisasi (`std == 0`). | Identifikasi pada Train / dataset penuh & buang (P1.4). |
| **Baris duplikat & konflik label (*label noise*)** | Perekaman berulang atau tumpang tindih *Injection Timing* menghasilkan vektor fitur identik dengan label sama maupun berbeda. | Duplikat persis membiaskan bobot latih dan berpotensi bocor antar-split; konflik label membingungkan batas keputusan. | Hapus duplikat persis; audit & dokumentasikan konflik label (P1.5). |
| **Kelas tidak ada / super minoritas** | `Host Discovery` tidak ada di Flow CSV; `ARP Spoofing` (Layer-2) sangat jarang tertangkap oleh CICFlowMeter (Layer-3/4) sehingga jumlah barisnya ekstrem kecil. | Error saat `StratifiedKFold` atau `SMOTE(k_neighbors=5)` karena jumlah sampel $< 6$. | Kebijakan eksplisit dual-level + penyesuaian dinamis `k_neighbors` (P2). |

### 2.2 File 2: `ACI-IoT-2023-Payload.csv` (Packet Payload - 5,5 GB, ±631 ribu baris, 10 kolom)

| Jenis Anomali | Penyebab Teknis | Dampak Jika Diabaikan | Penanganan di Pipeline |
|---|---|---|---|
| **Ukuran file 5,5 GB dalam 1 CSV** | String heksadesimal panjang pada 631 ribu baris membuat `pd.read_csv()` utuh menyedot >15–20 GB RAM sekaligus. | *Out-of-Memory (OOM) Crash* di Kaggle Notebook. | **Chunked streaming** (`chunksize=100_000`) + konversi langsung ke array `uint8` padat (P1'). |
| **Sufiks `.0` pada nomor protokol** | Konversi *float* saat pengolahan pandas sebelumnya (dikonfirmasi langsung oleh Nack dkk. [1]). | Protokol `'6.0'` gagal cocok dengan `'6'` atau `'tcp'` saat penautan P3. | Normalisasi string & pemetaan kanonik IANA `6↔tcp`, `17↔udp`, `1↔icmp` (P1'). |
| **Panjang payload sangat bervariasi** | Paket dapat berisi 1 byte hingga >1500 byte (MTU Ethernet [2]); beberapa baris bisa korup atau ganjil karakter hex-nya. | Tidak bisa dibentuk menjadi tensor seragam untuk CNN; error `bytes.fromhex()`. | Validasi hex, simpan panjang asli, **hitung histogram 256-byte penuh sebelum truncation**, lalu potong ke 1024 byte (P1' & P5b). |
| **Dominasi `Benign` (±95%) & absennya serangan *zero-payload*** | `Payload-Byte` membuang seluruh paket tanpa isi payload (SYN Flood, sebagian besar Port Scan, ICMP kosong, ARP). | CNN mudah terjebak memprediksi `Benign` terus-menerus; banyak flow di P3 tidak punya pasangan paket. | *Benign capping* + *class weight* pada Train (P5b) & **Modality-Aware Fallback** pada S5 (P5c). |

---

## 3. Pipeline Preprocessing Terperinci (Tahap P0 – P6)

Berikut adalah desain langkah demi langkah yang siap langsung diterjemahkan ke modul Python di `src/`.

---

### P0 - Pembuatan Development Sample Lokal

- **Tujuan:** Membuat mini-dataset representatif (±30–60 MB) di Kaggle agar seluruh tim dapat menulis, men-debug, dan menjalankan *unit test* modul `src/` di laptop lokal tanpa mengunduh data mentah 6,1 GB.
- **Mengapa BUKAN Random Sampling Baris?**
  Jika kita mengambil 1% baris acak dari Flow CSV dan 1% baris acak dari Payload CSV secara terpisah, peluang paket dan flow yang bersesuaian ikut terpilih bersama sangat kecil ($0{,}01 \times 0{,}01 = 0{,}01\%$). Akibatnya, logika penautan P3 tidak bisa diuji!
- **Langkah Teknis (Time-Sliced Coordinated Sampling):**
  1. Baca jadwal waktu tiap serangan (*timesheet* 5 hari dari dokumentasi ACI-IoT-2023) atau ambil interval waktu berdurasi pendek (mis. **2–3 menit**) dari **masing-masing 12 kelas** (ditambah semua baris kelas super minoritas seperti `ARP Spoofing` & `UDP Flood` agar tetap terwakili).
  2. Ekstrak **seluruh baris Flow** yang `t_start_utc`-nya jatuh di dalam kumpulan jendela waktu tersebut.
  3. Ekstrak **seluruh baris Payload** yang `stime`-nya jatuh di dalam jendela waktu yang sama (±5 detik buffer).
  4. Potong kolom `payload` hex menjadi maksimal 2048 karakter (1024 byte) + simpan kolom `byte_freq_256` (jika ingin uji ByteStack-ID di sampel).
  5. Simpan sebagai `dev_flows.parquet` dan `dev_payload.parquet` (terkompresi ZSTD/Snappy).
- **Verifikasi P0:** Ukuran gabungan < 100 MB, seluruh 12 kelas (yang ada di data asli) hadir, dan penautan P3 pada sampel dev menghasilkan tingkat tautan realistis (>0% untuk kelas ber-payload seperti `Benign`, `DNS Flood`, `Slowloris`).

---

### P1 - Pembersihan & Normalisasi Cabang Flow

**Input:** `ACI-IoT-2023.csv` (1.231.411 baris × 85 kolom).

#### P1.1 Sanitasi Header & String
- Hapus spasi berlebih pada seluruh nama kolom: `df.columns = [c.strip() for c in df.columns]`.
- Hapus spasi dan seragamkan penulisan pada `Label`, `Connection Type`, `Src IP`, dan `Dst IP`.

#### P1.2 Disambiguasi & Konversi `Timestamp` (EDT → Unix Epoch UTC)
Ini adalah langkah paling krusial agar penautan lintas modalitas (P3) akurat.
- **Fakta Perekaman:** Perekaman berlangsung pada **30 Oktober – 3 November 2023** di West Point, NY (**EDT = UTC−4**, karena *Daylight Saving Time* AS 2023 baru berakhir pada Minggu, 5 November 2023 pukul 02.00 lokal).
- **Algoritma Disambiguasi Deterministik:**
  ```python
  # Rentang valid perekaman dalam waktu lokal EDT:
  VALID_START = pd.Timestamp("2023-10-29 00:00:00", tz="America/New_York")
  VALID_END   = pd.Timestamp("2023-11-05 00:00:00", tz="America/New_York")

  # Untuk setiap string Timestamp:
  # 1) Coba parse format "%d/%m/%Y %I:%M:%S %p" atau "%d/%m/%Y %H:%M:%S" (dayfirst=True)
  # 2) Coba parse format "%m/%d/%Y %I:%M:%S %p" atau "%m/%d/%Y %H:%M:%S" (dayfirst=False)
  # 3) Pilih kandidat yang jatuh di dalam [VALID_START, VALID_END].
  #    Catatan: 30/10 dan 31/10 langsung tak ambigu (bulan <= 12).
  #    Untuk 1–3 Nov (mis. "01/11/2023" vs "11/01/2023"), hanya interpretasi yang
  #    jatuh pada Nov 2023 (bukan Jan 2023!) yang masuk rentang valid!
  # 4) Konversi dari America/New_York (EDT, UTC-4) -> UTC -> float64 Unix Epoch detik (t_start_utc).
  ```
- **Menghitung Waktu Akhir Flow (`t_end_utc`):**
  $$t_{\text{end\_utc}} = t_{\text{start\_utc}} + \frac{\max(\text{Flow Duration},\; 0)}{10^6}$$
  *(Catatan: CICFlowMeter-3.0 menyimpan `Flow Duration` dalam **mikrodetik**; satuan ini tetap wajib dikonfirmasi ulang pada Notebook 01 EDA dengan membandingkan selisih `t_start` antar-flow dan rentang `stime` payload).*
- **Validasi Silang:** Cocokkan rentang `t_start_utc` setiap kelas serangan terhadap jadwal hari perekaman (Hari 1–5) pada dokumentasi ACI-IoT-2023. Pastikan **0 baris gagal parse (`NaT`)**.

#### P1.3 Penanganan `±Inf` & Nilai Tidak Valid
- Ganti seluruh `+inf` dan `-inf` (umumnya di `Flow Bytes/s` dan `Flow Packets/s`) menjadi `np.nan`.
- Simpan kolom indikator biner `is_zero_duration = (Flow Duration == 0).astype(np.int8)` sebelum imputasi, karena durasi nol secara fisik sering mencirikan paket probe tunggal (`Port Scan` / `SYN Flood`), sehingga informasinya tidak hilang!
- Periksa nilai negatif ilegal pada fitur yang secara fisik non-negatif (`Flow Duration`, `IAT`, `Header Length`); tandai dan ubah ke `np.nan` bila ditemukan anomali *integer overflow* CICFlowMeter.
- **PENTING:** Jangan melakukan imputasi median di tahap P1! Biarkan sebagai `NaN` sampai **setelah split di P4**, lalu lakukan imputasi menggunakan median **Train Split saja** di P5a.

#### P1.4 Penghapusan Kolom Konstan (*Zero-Variance*)
- Identifikasi kolom numerik dengan jumlah nilai unik $\le 1$ (setelah mengabaikan `NaN`).
- Buang kolom tersebut dan catat daftar namanya di `preprocess_report.json` (literatur ACI-IoT-2023 mencatat pengurangan dari 85 menjadi sekitar 75–77 fitur aktif setelah pembersihan kolom konstan dan metadata).

#### P1.5 Deduplikasi & Audit *Label Noise*
- **Duplikat Persis:** Jika dua baris memiliki seluruh nilai fitur statistik + metadata sesi + `Label` identik (atau seluruh fitur numerik + `Label` identik), simpan 1 baris unik pertama dan laporkan jumlah baris yang dibuang per kelas.
- **Konflik Label (*Feature-Identical, Label-Different*):** Identifikasi grup baris dengan seluruh fitur numerik 100% identik tetapi `Label` berbeda (sering muncul di batas jendela *Injection Timing*).
  - Catat jumlah dan pasangan kelas yang berkonflik di `preprocess_report.json`.
  - Kebijakan default: hapus baris berkonflik pada tahap pembersihan agar tidak merusak evaluasi, atau simpan sebagai *flag* `is_ambiguous_label` untuk uji sensitivitas.

#### P1.6 Penetapan `flow_uid` & Optimasi Memori
- Berikan ID integer unik berurutan `flow_uid = 0, 1, ..., N_clean - 1` setelah pengurutan deterministik berdasarkan `(t_start_utc, Src IP, Dst IP, Src Port, Dst Port, Protocol)`.
- *Downcast* tipe numerik: `float64` → `float32` (kecuali `t_start_utc` dan `t_end_utc` yang **WAJIB tetap `float64`** agar presisi mikrodetik Unix epoch `~1.698e9` tidak hilang!), `int64` → `int32`/`int16`.

---

### P1' - Streaming Cleaning Cabang Payload

**Input:** `ACI-IoT-2023-Payload.csv` (5,5 GB, ±631 ribu baris, 10 kolom).

#### Mengapa Harus *Chunked Streaming* + Hitung Histogram Sebelum Pemotongan?
1. Memuat 5,5 GB teks hex langsung ke Pandas membutuhkan >15–20 GB RAM sebelum operasi lain berjalan. Dengan membaca per **100.000 baris (`chunksize=100_000`)**, RAM puncak terjaga di bawah **3–4 GB**.
2. **Detail Kritis untuk ByteStack-ID [3]:** Representasi *Byte Frequency Grayscale Image ($16 \times 16$)* menghitung frekuensi kemunculan tiap nilai byte `0..255` pada **keseluruhan payload paket** (hingga 1500 byte MTU [2, 3]). Jika kita memotong payload ke 1024 byte terlebih dahulu baru menghitung histogram, informasi pada byte ke-1025..1500 akan hilang! Oleh karena itu, **di dalam loop streaming P1'**, kita menghitung **dua keluaran sekaligus** dari string hex asli:
   - `raw_bytes_1024` (`uint8`, shape `(M, 1024)`): 1024 byte pertama + *zero-padding* (untuk representasi Prefix 32/64B, 1D-CNN, dan 2D Spatial Image di S1).
   - `byte_freq_256` (`uint16` / `float32`, shape `(M, 256)`): histogram distribusi frekuensi 256 nilai byte yang dihitung dari **payload penuh** (untuk representasi $16 \times 16$ ByteStack-ID di S1 & S4).

#### Langkah Teknis per Chunk (100.000 baris)
1. **Baca kolom eksplisit:** `usecols=['srcip', 'sport', 'dstip', 'dsport', 'protocol_m', 'sttl', 'total_len', 'payload', 'stime', 'label']`.
2. **Validasi & Sanitasi String Hex:**
   - Hapus spasi/prefix `0x` jika ada; buang baris dengan `payload` kosong (`NaN`/`""`) atau mengandung karakter non-heksadesimal (`[^0-9a-fA-F]`).
   - Jika panjang karakter hex ganjil, potong 1 karakter terakhir yang korup (dan catat jumlah kasusnya di laporan).
   - Konversi ke array byte `b = np.frombuffer(bytes.fromhex(hex_str), dtype=np.uint8)`.
   - Catat metadata `payload_orig_len = len(b)` (fitur analitik penting untuk EDA!).
3. **Ekstraksi Ganda dalam Satu Pass:**
   - **Histogram penuh (ByteStack-ID):** `counts = np.bincount(b, minlength=256)` (panjang selalu 256). Normalisasi per paket dilakukan saat membentuk matriks `float32`:
     $$\tilde{h}(v) = \frac{\text{counts}[v]}{\max_{k \in \{0,\dots,255\}} \text{counts}[k]}, \quad v \in \{0, 1, \dots, 255\}$$
     *(Jika `counts.max() == 0`, baris tersebut sudah terbuang pada langkah validasi kosong).*
   - **Potongan 1024 byte pertama:** Alokasikan buffer `arr = np.zeros(1024, dtype=np.uint8)`; isi `arr[:min(len(b), 1024)] = b[:1024]`.
4. **Normalisasi Protokol & Tipe Header:**
   - Bersihkan sufiks `.0` pada `protocol_m`, `sport`, `dsport` (sesuai temuan Nack dkk. [1]): `'6.0'` → `'6'` → dipetakan ke kode integer IANA standar (`tcp → 6`, `udp → 17`, `icmp → 1`, lainnya → kode asli atau `-1`).
   - Pastikan `stime` bertipe `float64` (Unix epoch UTC detik).
5. **Deduplikasi Persis:**
   - Hitung hash cepat (mis. `xxhash`/`blake2b` 64-bit) dari `raw_bytes_1024` + `payload_orig_len`, lalu buang duplikat persis pada kunci `(canonical_5tuple, stime, payload_hash, label)` lintas chunk.
6. **Berikan `pkt_uid`** unik untuk setiap paket bersih yang tersisa.

---

### P2 - Penyeragaman Taksonomi Label & Kebijakan Kelas Ekstrem

#### P2.1 Peta Dual-Level (`label_map.json`)
Nama string mentah di `ACI-IoT-2023.csv` dan `ACI-IoT-2023-Payload.csv` diseragamkan (case-insensitive trim + pengecekan ejaan eksak saat EDA, mis. `ARP Spoofing` vs `ARP Poisoning`) ke dua kolom target resmi:

| ID (`y_12`) | `label_12` (12 Kelas Halus) | ID (`y_5`) | `label_5` (5 Kategori Makro) |
|---:|---|---:|---|
| `0` | `Benign` | `0` | `Benign` |
| `1` | `Ping Sweep` | `1` | `Recon` |
| `2` | `Port Scan` | `1` | `Recon` |
| `3` | `OS Scan` | `1` | `Recon` |
| `4` | `Vulnerability Scan` | `1` | `Recon` |
| `5` | `ICMP Flood` | `2` | `DoS` |
| `6` | `Slowloris` | `2` | `DoS` |
| `7` | `SYN Flood` | `2` | `DoS` |
| `8` | `UDP Flood` | `2` | `DoS` |
| `9` | `DNS Flood` | `2` | `DoS` |
| `10` | `Dictionary Attack` | `3` | `Brute Force` |
| `11` | `ARP Spoofing` | `4` | `Spoofing` |

#### P2.2 Kebijakan Khusus untuk Kelas Ekstrem Minoritas (`ARP Spoofing`)
Dalam ACI-IoT-2023, `ARP Spoofing` dilaporkan memiliki jumlah flow yang sangat sedikit (bahkan $n \approx 5$ baris pada versi mentah Flow CSV). Tanpa aturan eksplisit, proses *stratified split*, *5-Fold CV*, dan *SMOTE* akan langsung error! Berikut kebijakan teknis yang disiapkan:
1. **Saat Split 70/15/15 (P4):**
   - Jika suatu kelas memiliki $n \ge 10$: gunakan `StratifiedShuffleSplit` standar 70/15/15.
   - Jika suatu kelas memiliki $3 \le n < 10$ (mis. $n = 5$): lakukan alokasi deterministik terstratifikasi minimal 1 sampel di Validation dan 1 sampel di Test (mis. $n = 5 \rightarrow 3\text{ Train} / 1\text{ Val} / 1\text{ Test}$), agar kelas tetap teruji di ketiga split.
   - Jika setelah pembersihan $n < 3$: dokumentasikan secara transparan di laporan dan keluarkan dari skema 12-kelas (menjadi 11 kelas aktif) sambil tetap melaporkannya sebagai keterbatasan dataset (sejalan dengan praktik literatur ACI-IoT-2023).
2. **Saat SMOTE / Borderline-SMOTE (S2):**
   - Setel `k_neighbors = min(5, n_class_train - 1)` secara dinamis (jika $n_{\text{train}} < 2$, lewati oversampling untuk kelas tersebut dan gunakan *class weighting* atau duplikasi aman terkontrol).
3. **Saat 5-Fold OOF Stacking (S4):**
   - Jika kelas terkecil memiliki $n_{\text{train}} < 5$, gunakan `n_splits = min(5, n_min_valid)` atau tangani kelas super minoritas secara terpisah pada OOF agar tidak ada fold kosong.

---

### P3 - Penautan Paket ke Flow (*Cross-Modal Alignment*)

Ini adalah **inti arsitektural** proyek multimodal: memastikan setiap fitur statistik flow dan setiap byte payload yang digabungkan benar-benar berasal dari **koneksi jaringan yang sama** (sejalan dengan Algorithm 1 Kiflay dkk. [4]).

#### P3.1 Kunci Kanonik Dua Arah (*Bidirectional Canonical 5-Tuple*)
Dalam satu sesi TCP/UDP, paket mengalir dua arah:
- **Paket Maju (*Forward*):** `192.168.1.50:54321  →  192.168.1.10:80  (TCP)`
- **Paket Balik (*Backward*):** `192.168.1.10:80     →  192.168.1.50:54321  (TCP)`

Karena `CICFlowMeter-3.0` menggabungkan paket maju dan paket balik menjadi **satu bidirectional flow**, pencocokan naif `(Src IP == srcip AND Dst IP == dstip)` akan kehilangan seluruh paket balik! Solusinya adalah mengurutkan pasangan endpoint `(ip, port)` secara leksikografis agar arah menjadi simetris:

$$\text{ep}_1 = (\text{ip}_A, \text{port}_A), \quad \text{ep}_2 = (\text{ip}_B, \text{port}_B)$$

$$\text{key}_{\text{canon}} = \big(\min(\text{ep}_1, \text{ep}_2),\; \max(\text{ep}_1, \text{ep}_2),\; \text{proto}_{\text{norm}}\big)$$

**Contoh Konkret:**
| Paket | Arah Asli | `key_canon` Hasil Normalisasi | Cocok ke Flow yang Sama? |
|---|---|---|---|
| Paket 1 (HTTP GET) | `192.168.1.50:54321 → 192.168.1.10:80 (6)` | `(('192.168.1.10', 80), ('192.168.1.50', 54321), 6)` | **YA** |
| Paket 2 (HTTP 200 OK) | `192.168.1.10:80 → 192.168.1.50:54321 (6)` | `(('192.168.1.10', 80), ('192.168.1.50', 54321), 6)` | **YA** |

*(Catatan Khusus ICMP/ARP tanpa port: jika `proto_norm == 1` [ICMP], setel `port = 0` di kedua sisi agar pencocokan tetap bekerja pada pasangan IP + protokol).*

#### P3.2 Pencocokan Jendela Waktu (*Temporal Window Matching*) dengan Binary Search
Satu pasangan `key_canon` bisa muncul di beberapa sesi flow berbeda pada waktu yang berjauhan (mis. port dipakai ulang). Oleh karena itu, paket $p$ dengan waktu `stime` ($t_p$) hanya boleh ditautkan ke flow $f$ jika:

$$t_{\text{start}}(f) - \Delta t \;\le\; t_p \;\le\; t_{\text{end}}(f) + \Delta t$$

- **Toleransi waktu awal:** $\Delta t = 1{,}0\text{ detik}$ (untuk mengompensasi pembulatan detik pada timestamp CSV dan sedikit *clock skew* antar-antarmuka; akan diuji sensitivitasnya pada $\Delta t \in \{0{,}5,\; 1{,}0,\; 2{,}0\}$ detik di EDA).
- **Algoritma Cepat $O((N+M)\log N)$ (Hindari Nested Loop!):**
  1. Kelompokkan semua flow berdasarkan `key_canon` dan urutkan setiap grup berdasarkan `t_start_utc` menaik.
  2. Untuk setiap paket dengan `key_canon` yang sama, cari indeks kandidat flow terdekat menggunakan `np.searchsorted(flow_starts, t_p)`.
  3. Periksa kandidat di sekitar indeks tersebut yang memenuhi syarat interval $[t_{\text{start}} - \Delta t,\; t_{\text{end}} + \Delta t]$.
  4. **Aturan *Tie-Breaking*:** Jika $> 1$ kandidat flow cocok, pilih flow yang **secara ketat melingkupi $t_p$** ($t_{\text{start}} \le t_p \le t_{\text{end}}$); jika masih seri, pilih yang memiliki selisih $|t_p - t_{\text{start}}|$ terkecil.
  5. Simpan hasil `flow_uid` pada metadata paket (isi `-1` / `null` jika tidak ada flow yang cocok).

#### P3.3 Audit Kualitas Penautan (Wajib Dilaporkan!)
Output penautan wajib menghasilkan dua laporan diagnostik dalam `preprocess_report.json`:
1. **Linkage Rate per Kelas:**
   - Dari sisi Flow: persentase flow per kelas yang memiliki $\ge 1$ paket payload (`has_payload == 1`). Ini secara kuantitatif menunjukkan kelas mana yang mendapat manfaat multimodal penuh dan kelas mana yang bergantung pada *Fallback Routing*.
   - Dari sisi Payload: persentase paket per kelas yang berhasil menemukan `flow_uid` (paket tak tertaut biasanya berasal dari PCAP >1 GB yang gagal diekstrak CICFlowMeter [1]).
2. **Cross-Modal Label Agreement Rate:**
   - Memeriksa apakah `flow.label_12 == packet.label_12` pada seluruh pasangan tertaut.
   - Jika terjadi ketidaksepakatan label (akibat konflik 6-tuple saat perekaman yang dicatat Nack dkk. [1]), catat persentasenya; untuk evaluasi level flow di S5, gunakan `flow.label_12` sebagai *ground truth* sesi (atau lakukan analisis sensitivitas dengan membuang pasangan berkonflik).

---

### P4 - Pembagian Data Terpadu (*Unified Flow-Level Split*)

Seluruh eksperimen S1–S6 menggunakan **satu file split tunggal (`splits.parquet`)** dengan rasio **Train 70% / Validation 15% / Test 15%** (`RANDOM_STATE = 42`):

```text
                ┌────────────────────────────────────────────────────┐
                │  SEMUA FLOW BERSIH (flow_uid = 0 .. N-1)          │
                │  Stratified Split berdasarkan label_12 (70/15/15)  │
                └──────────┬──────────────────┬─────────────────┬────┘
                           ▼                  ▼                 ▼
                      [ TRAIN 70% ]      [ VAL 15% ]      [ TEST 15% ]
                           │                  │                 │
         ┌─────────────────┴────┐             │                 │
         │ Untuk Stacking (S4): │             │                 │
         │ • Flow: 5-Fold OOF   │             │                 │
         │ • ByteStack-ID:      │             │                 │
         │   D1 (71% tr ≈ 50%)  │             │                 │
         │   D2 (29% tr ≈ 20%)  │             │                 │
         └──────────────────────┘             │                 │
                                              ▼                 ▼
                    Tuning & Model Selection S1–S5      ⛔ TERKUNCI (Evaluasi Final S6)
```

**Aturan Pewarisan Split untuk Paket Payload:**
1. **Paket Tertaut (`flow_uid >= 0`):** Langsung mewarisi kolom `split` (`train` / `val` / `test`) dari `flow_uid` induknya. **Jaminan:** 0% kebocoran sesi antar-split!
2. **Paket Tidak Tertaut (`flow_uid == -1`):** Tetap dapat dimanfaatkan pada pelatihan/evaluasi *packet-level* S1 dengan membaginya menggunakan `StratifiedGroupKFold` / grup deterministik berbasis kunci sesi semu:
   $$\text{pseudo\_session\_id} = \big(\text{key}_{\text{canon}},\; \lfloor \text{stime} / 60 \rfloor\big)$$
   sehingga paket-paket dari komunikasi yang sama dalam jendela 60 detik tetap berada dalam satu split yang sama. *(Catatan: pada S5 Multimodal level flow, hanya paket tertaut yang digunakan).*

---

### P5a - Feature Engineering & Transformasi Cabang Flow

**Prinsip Mutlak:** Seluruh parameter statistik (median, mean, std, mutual information, tree importance, PCA eigenvectors, SMOTE synthetic neighbors) **HANYA di-fit pada `flows_train`**, lalu diterapkan (`.transform()`) ke `flows_val` dan `flows_test`.

1. **Penghapusan Kolom Identitas & Shortcut:**
   - **Wajib dibuang:** `Flow ID`, `Src IP`, `Dst IP`, `Src Port`, `Timestamp`, serta kolom konstan hasil P1.4.
   - **Audit `Connection Type`:** Diperiksa korelasinya terhadap `label_12` pada EDA (menggunakan *Cramér's V* dan tabel kontingensi). Secara default **dibuang** dari fitur model agar model tidak bergantung pada medium fisik lab, namun pengaruhnya diuji secara eksplisit dalam ablasi S2.
2. **Encoding Fitur Kategorikal Jaringan (`Protocol` & `Dst Port`):**
   - `Protocol`: *One-Hot Encoding* ke kategori kanonik (`proto_tcp`, `proto_udp`, `proto_icmp`, `proto_other`).
   - `Dst Port`: Jangan dimasukkan sebagai angka kontinu mentah ke KNN/LR/MLP (karena port `80` dan `81` tidak memiliki makna jarak numerik yang linier!). Terapkan transformasi berbasis domain:
     - Kategori rentang IANA (*One-Hot*): `well_known` (`0–1023`), `registered` (`1024–49151`), `ephemeral` (`49152–65535`).
     - *Top-K Frequency Encoding* (berdasarkan Train Split saja, mis. top-15 port paling sering seperti 53/DNS, 80/HTTP, 443/HTTPS, 22/SSH, 1883/MQTT, 8123/HomeAssistant + kategori `other`).
3. **Imputasi Nilai Hilang (`NaN`):**
   - Imputasi setiap fitur numerik menggunakan **median dari Train Split** (lebih tahan *outlier* daripada mean).
   - Pertahankan kolom indikator `is_zero_duration` dari P1.3.
4. **Transformasi Ekor Panjang (*Heavy-Tailed Skewness*):**
   - Fitur lalu lintas jaringan (`Flow Duration`, `Flow Bytes/s`, `Flow IAT Mean`, dll.) sering memiliki sebaran rentang $10^0$ hingga $10^9$ (*skewness* ekstrem).
   - Untuk fitur dengan $|\text{skewness}_{\text{train}}| > 2{,}0$, terapkan **Signed Log Transform**:
     $$\text{signed\_log1p}(x) = \text{sign}(x) \cdot \ln(1 + |x|)$$
   - Transformasi ini aman untuk nilai `0` maupun nilai negatif kecil (jika ada) dan menstabilkan gradien MLP/LR serta jarak KNN.
5. **Scaling (Khusus Model Sensitif Skala):**
   - Siapkan dua versi matriks fitur flow:
     - `X_flow_tree`: pasca-imputasi + encoding (tanpa wajib scaling, ideal untuk DT, RF, XGBoost, LightGBM, sekaligus menjaga interpretabilitas nilai asli pada TreeSHAP!).
     - `X_flow_scaled`: pasca-imputasi + encoding + `signed_log1p` + `StandardScaler` (atau `RobustScaler`), wajib untuk **Logistic Regression**, **KNN**, **MLP**, dan **PCA**.
6. **Varian Seleksi Fitur & Penanganan Imbalance (Eksperimen S2):**
   - Seluruh varian (`F0–F4` × `I0–I3`) dibungkus menggunakan `imblearn.pipeline.Pipeline` agar transformasi resampling hanya aktif saat `.fit()` pada data train dan **tidak pernah menyentuh data validasi/test**.

---

### P5b - Konstruksi 4 Representasi Cabang Payload

Dari artefak streaming P1' (`raw_bytes_1024` dan `byte_freq_256`), kita membentuk **4 representasi terstandar** yang diuji pada S1:

| # | Representasi | Bentuk Tensor (*Shape*) | Formula Transformasi | Intuisi Teknis |
|---|---|---|---|---|
| **1** | **Compact Prefix Vector** *(Kiflay dkk. [4])* | `(32,)` atau `(64,)` | $x_i = b_i / 255.0,\; i \in [0, N-1]$ dengan $N \in \{32, 64\}$ | Menangkap *magic bytes* & header awal protokol aplikasi (HTTP method, DNS header, TLS ClientHello) dengan biaya komputasi minimal. |
| **2** | **1D Raw Byte Sequence** *(Payload-Byte [2])* | `(N, 1)` dengan $N \in \{256, 784, 1024\}$ | $x_i = b_i / 255.0$; potong jika $> N$, *zero-pad* jika $< N$ | Mempertahankan urutan kronologis byte sehingga filter `Conv1D` bisa bertindak layaknya detektor *n-gram* byte otomatis. |
| **3** | **2D Spatial Grayscale Image** | `(16, 16, 1)`, `(28, 28, 1)`, atau `(32, 32, 1)` | Reshape linear (*row-major*) vektor 1D ternormalisasi ke matriks $\sqrt{N} \times \sqrt{N}$ | Memungkinkan kernel `Conv2D` menangkap pola spasial lokal & struktur periodik antar-baris payload. |
| **4** | **Byte Frequency Distribution Grayscale Image** *(ByteStack-ID [3])* | `(16, 16, 1)` | Hitung $c(v) = \sum_{t=1}^{L_{\text{full}}} \mathbb{I}(b_t = v)$ untuk $v \in \{0,\dots,255\}$; normalisasi per paket $\tilde{h}(v) = \frac{c(v)}{\max_k c(k)}$; reshape linear ke $16 \times 16 \times 1$ | Menghasilkan "sidik jari statistik" (*byte distribution fingerprint*) unik tiap paket yang **tahan terhadap pergeseran posisi byte (*shift-invariant*)** dan merangkum seluruh payload hingga 1500 byte dalam hanya 256 piksel! |

#### Contoh Mini Transformasi ByteStack-ID (16×16):
Misalkan sebuah paket DNS Flood berukuran 60 byte memiliki kemunculan terbanyak pada byte `0x00` sebanyak **24 kali**, byte `0x01` sebanyak **6 kali**, byte `0x61` (`'a'`) sebanyak **12 kali**, dan byte lainnya 0–3 kali:
- Nilai piksel posisi `(0, 0)` (byte `0x00`) = $24 / 24 = \mathbf{1{,}00}$ (putih penuh).
- Nilai piksel posisi `(0, 1)` (byte `0x01`) = $6 / 24 = \mathbf{0{,}25}$ (abu-abu gelap).
- Nilai piksel posisi `(6, 1)` (byte `0x61` = desimal 97 → baris $97 // 16 = 6$, kolom $97 \bmod 16 = 1$) = $12 / 24 = \mathbf{0{,}50}$ (abu-abu sedang).
- Pola kontras piksel $16 \times 16$ ini berbeda tajam antara kueri DNS Flood yang repetitif, header HTTP Slowloris (terkonsentrasi pada rentang ASCII teks `0x20–0x7E`), dan trafik terenkripsi TLS (distribusi mendekati seragam di seluruh `0x00–0xFF`).

#### Penanganan Imbalance Ekstrem Cabang Payload (Train Split Saja!)
Karena `ACI-IoT-2023-Payload.csv` mengandung ±95% paket `Benign`:
1. **Benign Capping / Undersampling di Train:** Batasi jumlah paket `Benign` di *Train Split* (hanya di Train, **Validation & Test tetap distribusi asli!**) menggunakan acuan *Payload-Byte* [2] ($1{,}5\times$ jumlah kelas serangan terbesar kedua, atau *cap* terkalibrasi mis. $\le 50.000$ paket Benign, dipilih terstratifikasi berdasarkan `flow_uid` agar keragaman sesi tetap terjaga). **Semua paket kelas serangan di Train dipertahankan 100%** (tidak ada serangan yang dibuang).
2. **Inverse-Frequency Class Weight pada Loss Function:**
   $$w_c = \frac{N_{\text{train}}}{C \cdot n_c} \quad \text{(opsional: smoothed } w_c = \left(\frac{N_{\text{train}}}{C \cdot n_c}\right)^{0{,}5} \text{ agar gradien kelas sangat kecil stabil)}$$

---

### P5c - Agregasi Multi-Paket ke Level Flow & Zero-Payload Handling

Ketika masuk ke **Skenario 5 (Fusi Multimodal)**, cabang Flow menghasilkan **1 vektor per flow**, sedangkan cabang Payload bekerja pada **level paket** di mana satu flow dapat tertaut ke $K \in \{0, 1, 2, \dots, 500+\}$ paket.

#### Aturan Pemilihan & Agregasi Paket per Flow
1. Urutkan seluruh paket yang tertaut ke `flow_uid` tertentu secara kronologis berdasarkan `stime` menaik.
2. Ambil maksimal **$K_{\max} = 5$ paket pertama** (karena beberapa paket awal sesi paling membawa konteks *handshake* aplikasi/serangan sekaligus menjaga latensi inferensi tetap konstan $O(1)$ per flow; uji sensitivitas opsional $K_{\max} \in \{1, 3, 5, 10\}$).
3. Lakukan agregasi sesuai strategi fusi:
   - **Untuk Late Fusion (Probabilitas):**
     - *Mean Probability Pooling (Utama):* $P_{\text{payload}}(f) = \frac{1}{K}\sum_{k=1}^{K} P_{\text{payload}}(p_k)$
     - *Max-Attack-Confidence Pooling (Pembanding):* pilih vektor probabilitas dari paket $k^* = \arg\max_k (1 - P_{\text{Benign}}(p_k))$ — berguna jika dalam satu sesi panjang hanya 1–2 paket yang membawa muatan serangan!
   - **Untuk Early / Intermediate Fusion (Embedding):**
     - Ekstrak vektor fitur layer *penultimate* CNN $\mathbf{e}(p_k) \in \mathbb{R}^{d}$ ($d \in \{16, 32, 64\}$), lalu hitung $\mathbf{e}_{\text{flow}}(f) = \frac{1}{K}\sum_{k=1}^{K} \mathbf{e}(p_k)$.
4. **Penanganan Flow Tanpa Payload ($K = 0$, `has_payload == 0`):**
   - Pada **Late Fusion (*Modality-Aware Fallback*):** Langsung gunakan $P_{\text{final}}(f) = P_{\text{flow}}(f)$ tanpa mencampur prediksi kosong.
   - Pada **Early / Intermediate Fusion:** Isi vektor embedding payload dengan vektor nol $\mathbf{0} \in \mathbb{R}^{d}$ **disertai fitur indikator eksplisit** `has_payload = 0` dan `log_n_linked_pkts = 0`, sehingga model belajar secara sadar bahwa cabang payload sedang tidak tersedia pada flow tersebut.

---

### P6 - Spesifikasi Artefak Keluaran & Anggaran Penyimpanan

Seluruh keluaran `02_preprocessing.ipynb` disimpan dalam format kolumnar/biner hemat memori agar mudah dibagikan antar-PIC melalui Kaggle Dataset Output:

| Nama File Artefak | Format | Isi & Skema Ringkas | Estimasi Ukuran | Dipakai di Skenario |
|---|---|---|---:|---|
| `flows_{train,val,test}.parquet` | Parquet (ZSTD) | Fitur flow bersih + `flow_uid` + `y_12` + `y_5` + `has_payload` + `n_linked_pkts` + `is_zero_duration` | ±80–120 MB total | S2, S3, S4, S5, S6 |
| `payload_raw1024_{train,val,test}.npy` | NumPy `uint8` | Array 2D `(M_split, 1024)` (otomatis bisa di-slice ke 32, 64, 256, 784, 1024 tanpa simpan ulang!) | ±400–600 MB total *(atau `.npz` terkompresi ±150–250 MB)* | S1, S3, S5 |
| `payload_bytefreq_{train,val,test}.npy` | NumPy `float32` | Array 2D `(M_split, 256)` hasil histogram payload penuh ternormalisasi per paket (tinggal `.reshape(-1, 16, 16, 1)`) | ±300–550 MB total *(atau `float16` setengahnya)* | S1, S3, S4, S5 |
| `payload_meta_{train,val,test}.parquet` | Parquet | `pkt_uid`, `flow_uid` (`-1` jika unlinked), `stime`, `sttl`, `total_len`, `protocol_m`, `payload_orig_len`, `y_12`, `y_5`, `pkt_order_in_flow` | ±15–25 MB total | S1, S3, S4, S5 |
| `splits.parquet` | Parquet | Pemetaan resmi `flow_uid → split` (`train`/`val`/`test`) + `y_12` + `y_5` | ±10 MB | Semua (S1–S6) |
| `label_map.json` | JSON | Kamus pemetaan string mentah ↔ `y_12` ↔ `y_5` | < 5 KB | Semua + Streamlit |
| `preprocess_report.json` | JSON | Log jumlah baris tiap langkah (P1–P4), daftar kolom konstan, *linkage rate* per kelas, *label agreement matrix*, distribusi kelas tiap split | < 50 KB | Laporan & Validasi |

---