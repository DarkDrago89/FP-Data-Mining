# Desain Preprocessing — MultiFusion-IDS (ACI-IoT-2023)

Tanggal: 2026-12-02 · Status: draf, menunggu persetujuan

## 1. Tujuan

Menghasilkan dataset siap model untuk dua cabang (flow tabular dan payload paket) dengan **satu split bersama** yang dipakai skenario S1–S5, sehingga semua hasil dapat dibandingkan secara adil dan bebas kebocoran.

- **Goals:** pipeline yang dapat diulang (reproducible), keluaran kecil yang bisa diunduh, laporan EDA untuk bab laporan.
- **Non-goals (tahap ini):** pelatihan model, Streamlit.
- **Anti-goals:** skor tinggi akibat kebocoran (split acak per paket, transformasi di-fit sebelum split, pasangan flow–paket berdasarkan label).

## 2. Batasan

- Kuota internet terbatas: data mentah **tidak diunduh**. Proses berat dijalankan di **Kaggle Notebook** (dataset `emilynack/aci-iot-network-traffic-dataset-2023`, versi 7).
- Laptop: CPU saja (Ryzen 9, 31 GB RAM); Python 3.12 lewat `uv` untuk pengembangan lokal.
- Payload CSV 5,5 GB → dibaca per chunk.

## 3. Pendekatan yang dipertimbangkan

| Pendekatan | Kelebihan | Kekurangan |
|---|---|---|
| **Kaggle Notebook (dipilih)** | 0 unduhan data mentah, RAM ±30 GB, GPU gratis | iterasi lewat notebook di browser |
| Unduh CSV flow saja | iterasi cabang flow cepat di laptop | ratusan MB kuota, payload tetap di Kaggle |
| Unduh semua | paling sederhana | ±6 GB, melebihi kuota |

Alur kerja: kode ditulis sebagai modul Python (`src/`) → diuji lokal pada **sampel kecil** (puluhan MB, dibuat oleh notebook Kaggle) → dijalankan penuh di Kaggle → keluaran olahan diunduh.

## 4. Data masukan

| File | Ukuran | Isi |
|---|---|---|
| `ACI-IoT-2023.csv` | 626 MB | ±1,23 jt flow, 85 kolom CICFlowMeter (Flow ID, Src/Dst IP & Port, Protocol, Timestamp, fitur statistik, Label, Connection Type) |
| `ACI-IoT-2023-Payload.csv` | 5,5 GB | ±631 rb paket, 10 kolom: `srcip, sport, dstip, dsport, protocol_m, sttl, total_len, payload` (hex), `stime` (epoch), `label` |

Catatan dari pratinjau Kaggle/README: payload ±95% Benign, ±3% DNS Flood; paket tanpa payload sudah dibuang. Host Discovery tidak punya data flow; ARP Spoofing minim. `Timestamp` flow memiliki format tanggal campuran.

## 5. Langkah preprocessing

### P0 — Sampel pengembangan (Kaggle)
Ambil irisan waktu pendek dari tiap jendela serangan (README timesheet) + Benign, berisi **semua flow dan semua paket** pada irisan itu, agar logika penautan dapat diuji lokal. Payload dipotong ke 1024 byte. Simpan sebagai parquet.

### P1 — Pembersihan flow
1. Rapikan nama kolom (strip spasi) dan string label.
2. Perbaiki `Timestamp`: deteksi format (dd/mm vs mm/dd) dengan memeriksa interpretasi mana yang jatuh dalam 30 Okt–3 Nov 2023; konversi waktu lokal (EDT, UTC−4) → epoch UTC; validasi terhadap jadwal serangan README.
3. `±Inf` → NaN; tandai, imputasi dilakukan setelah split (statistik train).
4. Buang kolom konstan.
5. Buang duplikat persis (fitur + label); laporkan jumlah per kelas. Laporkan fitur identik dengan label berbeda (noise label).

### P1' — Pembersihan payload
1. Baca per chunk (`usecols`, mis. 100 rb baris), simpan panjang payload asli, potong hex ke 2×1024 karakter.
2. Buang hex kosong/tidak valid; buang duplikat persis (5-tuple, `stime`, payload, label).

### P2 — Seragamkan label
Dua level: **12 kelas halus** dan **5 kategori**.

| Kategori | Kelas |
|---|---|
| Benign | Benign |
| Recon | Ping Sweep, OS Scan, Vulnerability Scan, Port Scan |
| DoS | ICMP Flood, Slowloris, SYN Flood, UDP Flood, DNS Flood |
| Brute Force | Dictionary Attack |
| Spoofing | ARP Spoofing |

(Nama string persis dikonfirmasi saat EDA.)

### P3 — Tautkan paket ke flow
- Kunci kanonik: pasangan endpoint `(ip, port)` diurutkan + protokol (6/17 ↔ tcp/udp), sehingga paket dua arah cocok ke flow yang sama.
- Syarat waktu: `stime ∈ [start − 1 dtk, start + durasi + 1 dtk]`; jika lebih dari satu kandidat, pilih start terdekat.
- Keluaran: `flow_uid` pada tiap paket (kosong = tidak tertaut). Laporkan **tingkat tautan per kelas** dan **kesepakatan label** paket vs flow (bahan analisis keterbatasan).

### P4 — Split (sekali, dipakai semua skenario)
- Unit: flow. Split terstratifikasi per kelas halus: **train 70 / val 15 / test 15**, seed tetap.
- Paket tertaut mewarisi split flow-nya. Paket tak tertaut dibagi dengan aturan yang sama memakai grup (5-tuple kanonik + jendela 60 dtk).
- Disimpan sebagai `splits.parquet`. Test set hanya dipakai pada evaluasi akhir.

### P5a — Fitur cabang flow (fit pada train saja)
1. Buang: Flow ID, Src IP, Dst IP, Src Port, Timestamp. Pertahankan Dst Port dan Protocol (one-hot). `Connection Type` diperiksa di EDA; dibuang jika menjadi jalan pintas.
2. Imputasi NaN (median train), `log1p` untuk fitur berekor panjang, StandardScaler (untuk KNN/LR/MLP; model pohon memakai fitur tanpa scaling).
3. Varian untuk S2: seleksi fitur (tanpa / mutual information / importance / PCA) × imbalance (tanpa / class weight / SMOTE / random undersampling), hanya pada train.

### P5b — Representasi cabang payload
1. Hex → `uint8`; ambil N byte pertama (N ∈ {256, 784, 1024}), zero-padding; normalisasi /255.
2. Tiga representasi untuk S1: sekuens 1D (N), citra 2D (16×16 / 28×28 / 32×32), histogram frekuensi byte (256 → 16×16).
3. Fitur header opsional: `sttl`, `total_len`, `protocol_m`.
4. Imbalance: batasi Benign di train (mis. ≤ 50 rb paket), class weight pada loss.
5. Agregasi per flow (untuk S5): rata-rata probabilitas/embedding dari maks. 5 paket pertama flow.

### P6 — Keluaran
`flows_{train,val,test}.parquet`, `payload_N1024_{split}.npy` + `payload_meta_{split}.parquet`, `splits.parquet`, `label_map.json`, `preprocess_report.json` (jumlah baris tiap langkah, tingkat tautan, distribusi kelas).

## 6. Pemeriksaan kebenaran
- Tidak ada `flow_uid` yang muncul di dua split; setiap kelas ada di ketiga split.
- Transformer/scaler hanya di-fit dari train (diuji di kode).
- Jumlah baris tiap langkah tercatat di laporan.

## 7. Diserahkan ke pembangun
Ukuran chunk, nilai cap Benign, toleransi waktu penautan, dan format penyimpanan rinci dapat disesuaikan setelah EDA pada sampel.
