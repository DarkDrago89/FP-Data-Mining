# MultiFusion-IDS

**Multimodal Ensemble Learning-Based IoT Network Intrusion Detection: Fusing Flow Statistical Features and Packet Payload Byte Representations on the ACI-IoT-2023 Dataset**

Final Project Data Mining — Kelompok 8

> Status: tahap perencanaan dan preprocessing. Struktur folder dan perintah di bawah adalah rencana, dan akan diperbarui seiring pengerjaan.

## Anggota dan pembagian skenario

| Nama | NRP | Skenario (PIC) |
|---|---|---|
| Farrel Hasudungan Immanuel Limbong | 5025241016 | S1 — Representasi payload |
| Very Ardiansyah | 5025241026 | S2 — Variasi preprocessing |
| Agil Lukman Hakim Muchdi | 5025241037 | S3 — Perbandingan model tunggal |
| Afsal Murtaza | 5025241190 | S4 — Ensemble multi-base-model |
| Davin Adiputra Suryolaksana | 5025241220 | S5 — Fusi multimodal |

## Deskripsi

Proyek ini membangun sistem deteksi intrusi untuk jaringan Internet of Things (IoT) dengan pendekatan multimodal dan ensemble learning. Dua jenis data digabungkan:

- **Fitur statistik flow** (tabular, terstruktur): durasi, jumlah paket, ukuran byte, flag TCP, dan lainnya.
- **Byte payload paket** (tidak terstruktur): isi mentah paket yang direpresentasikan sebagai sekuens 1D, citra grayscale 2D, atau histogram frekuensi byte.

Tujuannya mengklasifikasikan serangan siber seperti DoS, Reconnaissance, Brute Force, dan Spoofing, lalu menyajikan model terbaik dalam prototipe Streamlit.

## Dataset

[ACI IoT Network Traffic Dataset 2023](https://www.kaggle.com/datasets/emilynack/aci-iot-network-traffic-dataset-2023) dari Army Cyber Institute (West Point), lisensi CC BY 4.0. Data direkam selama 5 hari di lab IoT yang meniru rumah pintar, dengan perangkat wired dan wireless.

| File | Modalitas | Ukuran | Isi |
|---|---|---|---|
| `ACI-IoT-2023.csv` | Flow (tabular) | 626 MB | ±1,23 juta flow, 85 kolom fitur CICFlowMeter |
| `ACI-IoT-2023-Payload.csv` | Payload (tidak terstruktur) | 5,5 GB | ±631 ribu paket; payload hex + 5-tuple + waktu |

### Label

| Kategori | Kelas |
|---|---|
| Benign | Lalu lintas normal (otomasi Home Assistant) |
| Recon | Ping Sweep, OS Scan, Vulnerability Scan, Port Scan |
| DoS | ICMP Flood, Slowloris, SYN Flood, UDP Flood, DNS Flood |
| Brute Force | Dictionary Attack |
| Spoofing | ARP Spoofing |

Evaluasi dilakukan pada dua level: **12 kelas halus** dan **5 kategori**.

> Dataset tidak disimpan di repository ini. Preprocessing dijalankan di Kaggle Notebook, tempat dataset sudah tersedia.

## Metodologi

```text
ACI-IoT-2023.csv          ACI-IoT-2023-Payload.csv
      │                              │
 Bersihkan flow               Bersihkan payload
 (timestamp, Inf/NaN,         (baca per chunk,
  duplikat)                    hex valid)
      └──────────────┬───────────────┘
            Seragamkan label (12 kelas + 5 kategori)
                     │
            Tautkan paket ke flow (5-tuple + jendela waktu)
                     │
            Split sekali di level flow (70/15/15)
      ┌──────────────┴───────────────┐
 Fitur flow                   Representasi payload
 (buang ID, log, scaling,     (N byte → 1D / 2D / histogram,
  seleksi fitur, imbalance)    batasi Benign, class weight)
      │                              │
 S2 → S3 → S4                       S1
      └──────────────┬───────────────┘
              S5 Fusi multimodal
                     │
        Evaluasi di test set → Streamlit
```

1. **EDA:** distribusi kelas, korelasi fitur flow, panjang payload per kelas, contoh citra payload.
2. **Preprocessing:** detail lengkap di [docs/2026-12-02-preprocessing-design.md](docs/2026-12-02-preprocessing-design.md).
3. **Pemodelan:** skenario S1–S5 (di bawah).
4. **Evaluasi:** macro-F1 (metrik utama), accuracy, precision/recall/F1 per kelas, confusion matrix, ROC-AUC, serta waktu training dan inferensi.
5. **Deploy:** prototipe Streamlit untuk prediksi dan visualisasi citra payload.

Prinsip pencegahan kebocoran data:
- Split dilakukan sekali di level flow, dan paket mengikuti split flow-nya.
- Scaling, seleksi fitur, dan resampling hanya di-fit pada data train.
- Kolom identitas (IP, Flow ID, Timestamp) tidak dipakai sebagai fitur.

## Skenario pengujian

| # | Skenario | Variasi yang diuji | Hasil dipakai di |
|---|---|---|---|
| S1 | Representasi payload | 1D-CNN vs 2D-CNN (citra grayscale) vs histogram frekuensi byte; N = 256 / 784 / 1024 byte | S3, S5 |
| S2 | Variasi preprocessing | Seleksi fitur (tanpa / mutual information / importance / PCA) × imbalance (tanpa / class weight / SMOTE / random undersampling) | S3, S4, S5 |
| S3 | Model tunggal | DT, KNN, LR, RF, XGBoost, LightGBM, MLP pada flow; CNN terbaik S1 pada payload | S4 |
| S4 | Ensemble multi-base-model | Hard voting, soft voting, stacking (meta-learner Logistic Regression) dari model berbeda jenis | S5 |
| S5 | Fusi multimodal | Flow saja vs payload saja vs early fusion (embedding CNN + fitur flow) vs late fusion (soft voting / stacking antar-cabang) | Streamlit |

Catatan: RF dan XGBoost diperlakukan sebagai model tunggal di S3. Skenario ensemble (S4) menggabungkan beberapa base model yang berbeda, sesuai ketentuan Final Project.

## Struktur repository (rencana)

```text
FP/
├── docs/          # desain dan catatan metodologi
├── notebooks/     # notebook Kaggle: EDA, preprocessing, S1–S5
├── src/           # modul Python: loader, cleaning, linking, split, fitur
├── app/           # prototipe Streamlit
├── reference/     # paper rujukan (tidak di-commit)
└── README.md
```

## Cara menjalankan (rencana)

1. Buka notebook di Kaggle, lalu tambahkan dataset `emilynack/aci-iot-network-traffic-dataset-2023` lewat **Add Input**.
2. Jalankan notebook preprocessing untuk menghasilkan dataset olahan.
3. Jalankan notebook skenario S1–S5.
4. Untuk menjalankan Streamlit secara lokal (Python 3.12):

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
streamlit run app/app.py
```

## Referensi

1. E. A. Nack, M. C. McKenzie, and N. D. Bastian, "ACI-IoT-2023: A Robust Dataset for Internet of Things Network Security Analysis," in *Proc. IEEE MILCOM*, 2024, doi: [10.1109/MILCOM61039.2024.10773916](https://ieeexplore.ieee.org/document/10773916).
2. Y. A. Farrukh, I. Khan, S. Wali, D. Bierbrauer, J. A. Pavlik, and N. D. Bastian, "Payload-Byte: A Tool for Extracting and Labeling Packet Capture Files of Modern Network Intrusion Detection Datasets," in *Proc. IEEE/ACM BDCAT*, 2022, pp. 58–67, doi: [10.1109/BDCAT56447.2022.00015](https://ieeexplore.ieee.org/document/10062281).
3. I. Khan, Y. A. Farrukh, and S. Wali, "ByteStack-ID: Integrated Stacked Model Leveraging Payload Byte Frequency for Grayscale Image-based Network Intrusion Detection," in *Proc. IEEE ICC*, 2024, doi: [10.1109/ICC51166.2024.10622596](https://ieeexplore.ieee.org/document/10622596).
4. A. Kiflay, A. Tsokanos, M. Fazlali, and R. Kirner, "Network intrusion detection leveraging multimodal features," *Array*, vol. 22, Art. no. 100349, 2024, doi: [10.1016/j.array.2024.100349](https://www.sciencedirect.com/science/article/pii/S2590005624000158).
5. N. Bastian, D. Bierbrauer, M. McKenzie, and E. Nack, "ACI IoT Network Traffic Dataset 2023," IEEE DataPort, 2023, doi: [10.21227/qacj-3x32](https://dx.doi.org/10.21227/qacj-3x32).
