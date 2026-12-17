# Deploy Streamlit (gratis) — Streamlit Community Cloud dari GitHub

Aplikasi `app/app.py` (PCAP Analyzer, Manual Flow Simulator, XAI, Benchmark S6) di-deploy gratis di
**Streamlit Community Cloud** langsung dari repo GitHub, branch **`dev-modular`**.

## 1. Yang disiapkan di repo

| File | Fungsi |
|---|---|
| `app/requirements.txt` | Dependensi deploy yang ramping, tanpa torch, shap, xgboost, dan optuna. Streamlit Cloud membaca file di folder entrypoint **lebih dulu** daripada `requirements.txt` root, jadi file root untuk notebook tidak berubah. `scikit-learn` dan `lightgbm` dipin sama dengan versi saat model di-pickle. |
| `packages.txt` | Paket apt `libgomp1` (OpenMP untuk LightGBM di Linux). |
| `.streamlit/config.toml` | Tema terang, batas upload PCAP 200 MB, telemetri mati. |
| `app/model_bundle/` | Model produksi ter-commit (~29 MB). Ada pengecualian `!app/model_bundle/*.joblib` di `.gitignore`. |
| `app/export_model_bundle.py` | Membuat bundle dari artefak pipeline lokal (`results/s4/models`, `models/s1_header_scaler.joblib`). |
| `app/train_deploy_flow_model.py` | Melatih ulang LightGBM flow khusus deploy tanpa kolom Idle bertimestamp (lihat §3). |

Perubahan kode supaya ringan di cloud:
- `app/demo_engine.py`: TreeSHAP memakai `booster_.predict(pred_contrib=True)` bawaan LightGBM. Hasilnya TreeSHAP eksak yang sama, tanpa paket `shap`/numba.
- Folder model dicari berurutan: env `MFIDS_MODELS_DIR` → `models/` (ekspor Kaggle lokal) → `app/model_bundle/`.
- `src/pipeline_common.py` dan `src/fusion.py`: `import torch` dibuat opsional. Notebook tetap memakai torch seperti biasa; app inferensi tidak membutuhkannya.
- `app/app.py`: bila model S5-E2 tidak ada di bundle, mode utama diberi label **S5-L2 Late Fusion + Fallback** (α = 0,59 dari validasi S5). Penggeser α aktif.

## 2. Langkah deploy (sekali saja, ±5 menit)

1. Push branch `dev-modular` (sudah berisi file di atas) ke GitHub.
2. Buka **https://share.streamlit.io**, lalu login **Continue with GitHub** dan izinkan akses repo.
3. Klik **Create app**, pilih **Deploy a public app from GitHub**, lalu isi:
   - Repository: `DarkDrago89/FP-Data-Mining`
   - Branch: `dev-modular`
   - Main file path: `app/app.py`
   - App URL (opsional): misalnya `multifusion-ids`
4. **Advanced settings**, lalu pilih Python version **3.12**.
5. Klik **Deploy**. Build pertama memakan ±3–5 menit. Setiap `git push` ke `dev-modular` memicu redeploy otomatis.

> Catatan: Community Cloud memerlukan repo **publik**, atau akun GitHub pemilik repo private yang memberi izin.
> App yang tidak dibuka beberapa hari akan "tidur". Klik **Wake up** untuk menyalakannya lagi.

## 3. Temuan saat deploy: kolom Idle berisi timestamp

Pada ACI-IoT-2023, `Idle Mean/Std/Max/Min` bernilai sekitar 1,6989e15 (epoch µs, November 2023), bukan durasi idle.
Median `Idle Max` per kelas hanya berbeda pada digit ke-4 hingga ke-6, karena tiap serangan direkam di jam yang berbeda.
Model S3/S6 menjadikan `Idle Max` fitur teratas. Artinya model ikut mempelajari **waktu perekaman**, bukan pola
trafik. Akibatnya pada PCAP baru semua flow diprediksi Benign (diuji pada sampel PCAP bawaan app).

Karena itu model flow di bundle dilatih ulang dengan resep S3/S4 yang sama (P5a, S2 I2, LightGBM 128 pohon),
tetapi dengan `drop_idle_timestamp_bug=True`. Model ini hanya memakai train dan validation; test set tidak disentuh.

| LightGBM flow (resep S3, validation) | Fitur | Macro-F1 robust | Macro-F1 (12) |
|---|---|---|---|
| Dengan Idle (replikasi S3) | 93 | **0,9922** | 0,9095 |
| Tanpa Idle (bundle deploy) | 89 | **0,7262** | 0,6657 |

Per kelas, model tanpa Idle tetap kuat untuk Benign (0,982), ICMP Flood (0,996), Slowloris (0,998), DNS Flood (0,996),
Dictionary Attack (0,993), Vulnerability Scan (0,960), SYN Flood (0,924), dan Port Scan (0,918). Yang runtuh adalah
**Ping Sweep (F1 0,036)** dan **OS Scan (0,058)**: hampir semuanya diprediksi Port Scan karena ketiganya sama-sama
probe TCP SYN 1 paket. Selain itu **UDP Flood (0,127)** tertukar dengan Benign. Kesimpulannya, pada ACI-IoT-2023 jenis
scan Nmap praktis hanya dapat dibedakan lewat jam perekaman. Hal ini perlu dicatat sebagai keterbatasan/ablation pada
laporan S3–S6, karena split flow-level acak membuat train dan test berbagi jendela waktu yang sama.

Pergeseran domain kedua: PCAP sampel bawaan app dan profil Manual Simulator adalah trafik sintetis. Bentuk flow-nya
(jumlah paket, durasi, `Protocol` ICMP = 0 di ACI) berbeda dari flow CICFlowMeter ACI-IoT, sehingga model produksi
masih sering memprediksi Benign. Karena itu sidebar app menyediakan pilihan **Model Engine**: *Production*
(model ACI-IoT di atas) atau *Demo* (model kecil pada profil sintetis bawaan app, untuk peragaan UI).
Tab **S1–S6 Test Benchmarks** tetap menampilkan hasil resmi S6 (test set sekali buka).

## 4. App online & cara mencoba

URL: **https://kelompok8-fpdatamining.streamlit.app/** (dicek: keempat tab dan kedua engine jalan).

1. **Sidebar → Model Engine.** *Production* memakai model ACI-IoT asli. *Demo* memakai model profil sintetis, cocok untuk peragaan karena sampel PCAP terdeteksi sesuai label (9 dari 10 flow menjadi alert).
2. **Sidebar → Deployment Profile.** Pilih *L2 Late Fusion + Fallback* (utama), *Payload-Only RF*, atau *Fast Edge (LightGBM saja)*. Penggeser α mengatur bobot flow vs payload.
3. **Tab PCAP Analyzer.** Sampel bawaan langsung dianalisis. Unggah `.pcap/.pcapng` sendiri lewat **Upload** (maks. 200 MB), atau unduh sampelnya. Hasilnya: KPI (paket, flow, alert, flow ber-payload vs fallback), distribusi kelas, dan tabel flow yang bisa difilter lalu diekspor ke CSV. Di bawahnya ada **Flow Inspector**: pilih satu flow untuk melihat probabilitas cabang flow/payload/fusi, citra payload 16×16 dan 32×32, serta TreeSHAP lokal.
4. **Tab Manual Flow Simulator.** Pilih *Reference Traffic Profile* di sidebar (Slowloris, DNS Flood, SYN Flood, …). Buka *Edit Flow Features and Hex Payload* untuk mengubah angka atau payload hex. Kosongkan payload untuk melihat rute *Zero-Payload Fallback*.
5. **Tab Explainable AI.** Kontribusi TreeSHAP per fitur dan byte payload dominan untuk sampel simulator.
6. **Tab S1–S6 Test Benchmarks.** Tabel resmi hasil test set S6 dan efisiensi.

Membuat PCAP sendiri: `tcpdump -i <iface> -w uji.pcap` atau Wireshark (*File → Save As → pcap*). Perhatikan bahwa trafik baru berbeda distribusinya dengan ACI-IoT (lihat §3).

### PCAP dummy untuk mencoba

`app/sample_pcaps/` berisi PCAP dummy buatan `app/make_dummy_pcaps.py`. Bentuk flow-nya ditiru dari median flow
ACI-IoT-2023 per kelas (header TCP, initial window, panjang payload, jeda antar-paket, port). Semua file bisa dipilih
langsung di tab PCAP Analyzer (*Sample / dummy capture*) atau diunduh lalu diunggah ulang.

| File | Isi | Prediksi engine Production |
|---|---|---|
| `dummy_campuran_semua.pcap` | 8 kelas × 6 flow (48 flow) | 48/48 benar (42 alert, 6 Benign) |
| `dummy_benign.pcap` | TLS/443 perangkat IoT | Benign 15/15 |
| `dummy_port_scan.pcap` | SYN (win 1024) → RST, port acak | Port Scan 15/15 |
| `dummy_vulnerability_scan.pcap` | SYN (hdr 40, win 64240) → RST | Vulnerability Scan 15/15 |
| `dummy_syn_flood.pcap` | 3 SYN retransmisi, tanpa balasan | SYN Flood 15/15 |
| `dummy_slowloris.pcap` | header HTTP parsial ke port 80 | Slowloris 15/15 |
| `dummy_dictionary_attack.pcap` | banner SSH/22 + FIN | Dictionary Attack 15/15 |
| `dummy_dns_flood.pcap` | query DNS 28 B → respons 101 B | DNS Flood 15/15 |
| `dummy_icmp_flood.pcap` | 2 echo request berjarak ~9 s | ICMP Flood 15/15 |

Ping Sweep dan OS Scan tidak dibuat karena flow-nya identik dengan Port Scan di ACI-IoT (lihat §3). Engine *Demo*
dilatih pada profil lain, sehingga untuk file dummy ini gunakan engine *Production*.

Agar fitur PCAP sama dengan konvensi CICFlowMeter di ACI-IoT, `src/pcap_analyzer.py` diselaraskan:
std memakai `ddof=1`, Init Win yang tidak ada diisi 0 (bukan -1), dan flow ICMP ditulis sebagai Protocol 0 tanpa
panjang L4. Kolom tampilan `protocol` tetap "ICMP".
