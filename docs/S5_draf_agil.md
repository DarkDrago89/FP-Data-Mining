# Skenario 5 (S5) — Fusi Multimodal (Flow + Payload) & Fallback Zero-Payload

- **Notebook:** `notebooks/07_s5_fusion.ipynb` (sumber: `07_s5_fusion.py`), output run tersimpan di notebook.
- **PIC:** Davin Adiputra Suryolaksana (`5025241220`). Draf ini disiapkan Agil dan dijalankan lokal sebagai titik awal; silakan dilanjutkan/diubah.
- **Alur (README):** S4 → **S5** → S6. Masukan: $h_{flow}$ = stacking LR set B (S4), $h_{payload}$ = weighted soft voting RF+CNN (S4).
- **Lama run:** 6 menit (CPU laptop). Test set **tidak dibuka**.

## 1. Data dan protokol

- **P5c:** maksimal **5 paket pertama** per flow (urut `pkt_order_in_flow`, kronologis), mean pooling probabilitas / embedding; uji sensitivitas *max-attack-confidence pooling*.
- **Track A** = 5.632 flow validation yang punya ≥ 1 paket payload (Benign 3.709, DNS Flood 1.270, SYN Flood 318, Slowloris 225, Dictionary 67, Port Scan 20, Vuln Scan 10, UDP 8, OS Scan 5).
- **Track B** = seluruh 176.273 flow validation; flow tanpa payload memakai $P_{flow}$ (*modality-aware fallback*).
- **Anti-kebocoran:** α (L2) dituning dengan cross-fitting 2 bagian di Track A; stacking L3 dinilai dengan CV 5-fold di Track A; early/intermediate fusion dilatih di **train** (I1 memakai 10% train sebagai holdout early stopping).

## 2. Hasil (Macro-F1 robust, validation)

| ID | Pendekatan | Track A | Track B | Kritis (serangan → Benign) A / B |
|---|---|---:|---:|---:|
| **S5-H1** | **Routing: E2 bila ada payload, $h_{flow}$ bila tidak** | **0,9889** | **0,9938** | 3 / **56** |
| S5-H2 | Routing: E1 bila ada payload, $h_{flow}$ bila tidak | 0,9855 | 0,9938 | 3 / 56 |
| S5-E2 | Early: fitur flow + embedding CNN S1-E1 → LightGBM | **0,9889** | 0,9915 | 3 / 71 |
| S5-E1 | Early: fitur flow + 32 byte pertama → LightGBM | 0,9855 | 0,9915 | 3 / 74 |
| S5-L1 | Late: soft voting α = 0,5 | 0,9800 | 0,9926 | 11 / 64 |
| S5-0A | Unimodal Flow ($h_{flow}$) | 0,9771 | 0,9938 | 5 / 58 |
| S5-L2 | Late: weighted soft voting (cross-fit; α deploy 0,59) | 0,9771 | 0,9934 | 6 / 59 |
| S5-L2 max | L2 + max-attack pooling | 0,9771 | 0,9938 | 5 / 58 |
| S5-E1 RF | Early: 32 byte → Random Forest | 0,9707 | 0,9886 | 11 / 102 |
| S5-L3 | Late: stacking LR multimodal (CV) | 0,9572 | 0,9937 | 4 / 57 |
| S5-0B | Unimodal Payload | 0,9522 | — | 25 / — |
| S5-I1 | Intermediate: dual-branch gated + modality dropout | 0,9407 | 0,8890 | 12 / 543 |

**F1 per kelas di Track A** (E2 vs flow-only): Vulnerability Scan **+0,059** (0,889 → 0,947), Port Scan **+0,023** (0,952 → 0,976); kelas lain sudah ~1,0. Payload saja gagal total pada UDP Flood (F1 0) dan lemah pada OS Scan (0,53).

**Error rescue (Track A):** E2 memperbaiki 3 kesalahan flow dan 30 kesalahan payload, **tanpa satu pun regresi** pada sampel yang benar di kedua unimodal. I1 justru merusak 27 sampel yang sudah benar.

## 3. Jawaban pertanyaan riset (RQ5)

1. **Multimodal vs unimodal (Track A):** ya — fusi terbaik (E2) mengungguli flow-only (+0,012) dan payload-only (+0,037).
2. **Strategi fusi terbaik:** pada data ini **early fusion** (embedding CNN) unggul atas late fusion. Hipotesis README (late fusion terbaik, mengikuti Kiflay dkk.) **tidak terbukti**: $h_{flow}$ sudah sangat kuat (0,977 di Track A), sehingga blending probabilitas dengan payload yang lebih lemah (0,952) hampir tidak menambah; α optimal condong ke flow (0,59) dan L2 = flow-only.
3. **Track B dengan fallback:** hanya 3,2% flow punya payload, jadi dampak fusi pada keseluruhan sangat kecil. Routing H1 menyamai/sedikit melampaui flow-only (0,99378 vs 0,99377) dan mengurangi false negative kritis 58 → 56. Model early fusion yang dipakai **tanpa** routing (E1/E2 di Track B) justru turun ke 0,9915 karena satu LightGBM lebih lemah daripada stacking 4 model untuk flow tanpa payload.

**Kandidat untuk S6:** **S5-H1** (E2 untuk flow ber-payload, $h_{flow}$ untuk sisanya). Catatan: E2 dipilih berdasarkan Track A di validation yang sama, sehingga skornya sedikit optimistis — konfirmasi di test set.

### 3.1 Uji: apakah fusi benar-benar lebih baik? (`tools/check_fusion_gain.py`)

| Track | Flow-only | Fusi H1 | Δ | CI 95% bootstrap (1000×) | Diperbaiki / dirusak | McNemar exact |
|---|---:|---:|---:|---|---:|---:|
| A (5.632 flow ber-payload) | 0,9771 | 0,9889 | +0,0118 | [0,0000; +0,0303] | **3 / 0** | p = 0,25 |
| B (176.273 flow) | 0,9938 | 0,9938 | +0,00002 | [0; 0] | 3 / 0 | p = 0,25 |

- Flow-only sudah benar pada **99,88%** flow Track A (hanya 7 salah), jadi fusi paling banyak bisa memperbaiki 7 sampel.
- Fusi memperbaiki **3 sampel** dan tidak merusak satu pun: Vulnerability Scan dan DNS Flood yang tadinya diprediksi Benign kini benar (false negative kritis berkurang 2), serta 1 Benign yang tadinya dianggap Port Scan.
- Kenaikan Macro-F1 +0,012 di Track A **berasal dari 3 sampel itu** di kelas sangat kecil (Vuln Scan 10 flow, Port Scan 20 flow); satu sampel menggeser F1 kelas kecil sebesar 0,02–0,06.
- **Kesimpulan:** arahnya positif dan tanpa regresi, tetapi **belum signifikan secara statistik** (McNemar p = 0,25; CI bootstrap menyentuh 0). Klaim "fusi lebih baik" belum bisa dibuktikan di validation; perlu konfirmasi di test set (S6), sebaiknya dengan uji yang sama.

## 4. Catatan untuk Davin

- **S5-I1 tidak stabil:** Macro-F1 holdout naik-turun (0,74 → 0,89 → 0,73); early stopping memilih epoch 3. Cabang flow-nya MLP (plafon ~0,88 seperti MLP S3). Ide perbaikan: learning rate lebih kecil + scheduler, input flow memakai probabilitas $h_{flow}$ alih-alih fitur mentah, atau class weight yang lebih halus.
- **S5-L3 lemah di Track A (0,957):** meta LR `class_weight="balanced"` dengan kelas sangat kecil (OS Scan 5, UDP 8 flow) di CV 5-fold. Coba tanpa class weight atau regularisasi lebih kuat.
- Early fusion memakai `reg_lambda=1` dan 300 pohon tanpa early stopping (tidak boleh memakai validation); bisa dituning dengan holdout train seperti I1.

## 5. Keluaran (`results/s5/`, tidak di-commit)

| File | Isi |
|---|---|
| `s5_best_config.json` | metode terbaik Track A/B, α deploy L2, h_flow/h_payload yang dipakai |
| `s5_leaderboard.csv`, `s5_error_rescue.csv`, `s5_trackA_per_class.csv` | tabel hasil |
| `s5_best_trackB_val_probs.npy` | probabilitas S5-H1 di validation (urutan `flows_val.parquet`) |
| `s5_E1_lgbm.joblib`, `s5_E2_lgbm.joblib`, `s5_I1_gated.pt`, `s5_L3_stacking_deploy.joblib` | model untuk S6 |

## 6. Cara menjalankan

```powershell
.venv\Scripts\python.exe tools\run_notebook.py notebooks\07_s5_fusion.ipynb
```

Butuh keluaran S4 di `results/s4/`. `S5_SMOKE=1` memakai `results/s4_smoke` (jalankan S4 smoke dulu).
