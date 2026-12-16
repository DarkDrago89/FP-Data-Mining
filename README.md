# MultiFusion-IDS

**Multimodal Ensemble Learning-Based IoT Network Intrusion Detection: Fusing Flow Statistical Features and Packet Payload Byte Representations on the ACI-IoT-2023 Dataset**

**Final Project Data Mining Kelompok 8**
---

## Daftar Isi

1. [Anggota Tim & Pembagian Skenario](#1-tim-peneliti--pembagian-skenario)
2. [Latar Belakang, Permasalahan, & Kontribusi Riset](#2-latar-belakang-permasalahan--kontribusi-riset)
3. [Penjelasan Mendalam Dataset ACI-IoT-2023](#3-penjelasan-mendalam-dataset-aci-iot-2023)
4. [Metodologi Penelitian & Ringkasan Preprocessing](#4-metodologi-penelitian--ringkasan-preprocessing)
5. [Definisi Rinci Skenario Eksperimen (S1–S6)](#5-definisi-rinci-skenario-eksperimen-s1s6)
6. [Protokol Evaluasi & Pencegahan Kebocoran Data](#6-protokol-evaluasi--pencegahan-kebocoran-data)
7. [Struktur Repository & Alur Eksekusi](#7-struktur-repository--alur-eksekusi)
8. [Daftar Referensi](#8-daftar-referensi)

---

## 1. Anggota Tim & Pembagian Skenario

| Nama | NRP | Skenario (PIC) | Fokus Utama |
|---|---|---|---|
| **Farrel Hasudungan Immanuel Limbong** | `5025241016` | **S1** - Representasi & Pemodelan Payload | Perbandingan 1D/2D Raw Bytes, Compact Prefix (32/64B), & Byte-Frequency Image (ByteStack-ID) |
| **Very Ardiansyah** | `5025241026` | **S2** - Preprocessing & Penanganan Imbalance (Flow) | Eksperimen faktorial seleksi/reduksi fitur × strategi penanganan ketidakseimbangan kelas |
| **Agil Lukman Hakim Muchdi** | `5025241037` | **S3** - Benchmark Model Tunggal (Flow & Payload) | Evaluasi 7 paradigma model tunggal pada Flow + baseline klasik vs Deep Learning pada Payload |
| **Afsal Murtaza** | `5025241190` | **S4** - Ensemble Learning Multi-Base-Model | Hard/Soft/Weighted Voting, Out-of-Fold Stacking (Flow), & Integrated Stacking (Payload) |
| **Davin Adiputra Suryolaksana** | `5025241220` | **S5** - Fusi Multimodal & Fallback Zero-Payload | Early, Intermediate, & Late Fusion (Soft Voting/Stacking) + Modality-Aware Fallback Routing |
| **Seluruh Tim (Kolaboratif)** | `Kelompok 8` | **S6** - Granularitas 12 vs 5 Kelas, XAI (SHAP), & Efisiensi | Analisis intra/inter-kategori, interpretabilitas SHAP lintas modalitas, profil latensi, & Streamlit |

---

## 2. Latar Belakang, Permasalahan, & Kontribusi Riset

### 2.1 Mengapa Deteksi Intrusi IoT Membutuhkan Pendekatan Multimodal?

Perangkat *Internet of Things* (IoT), mulai dari kamera pengawas, sensor gerak, *smart thermostat*, hingga *smart hub*, umumnya dirancang hemat daya dengan *firmware* yang jarang diperbarui. Studi skala besar yang dikutip oleh Nack dkk. [1] mencatat bahwa dari **1.362.906 perangkat IoT** yang diaudit, setidaknya **385.060 perangkat** mengandung kerentanan *N-day* aktif, dan ekosistem IoT secara umum mencakup hampir **30% dari total serangan pada jaringan komunikasi** [3].

Untuk mendeteksi serangan tersebut secara otomatis, *Network Intrusion Detection System* (NIDS) berbasis *Machine Learning* secara tradisional terbagi menjadi dua kubu yang masing-masing memiliki **titik buta (*blind spot*)**:

| Pendekatan | Sumber Data | Keunggulan Utama | Kelemahan / Titik Buta | Contoh Serangan yang Sulit Dideteksi |
|---|---|---|---|---|
| **Flow-Based NIDS** *(Tabular)* | Ringkasan statistik sesi komunikasi (durasi, jumlah paket, *Inter-Arrival Time*, flag TCP, total byte). | Ringan, skalabel, sangat kuat menangkap anomali volumetrik dan perilaku header lapisan Network/Transport. | Tidak membaca isi pesan (*user data*), sehingga "buta" terhadap serangan pada lapisan aplikasi; rentan turun performa di topologi jaringan berbeda [2, 4]. | Serangan berbasis konten payload (mis. permintaan HTTP berbahaya, *dictionary credential payload*, *malformed DNS query*). |
| **Payload-Based NIDS** *(Tidak Terstruktur)* | Deretan byte mentah (*raw payload*) di dalam paket jaringan (lapisan aplikasi/transport). | Mampu mengenali pola/tanda tangan serangan tersembunyi di dalam isi paket tanpa perlu rekayasa fitur manual yang rumit [2, 3]. | Biaya komputasi tinggi, sensitif terhadap enkripsi, dan **sama sekali tidak bisa memproses serangan yang paketnya tidak membawa payload** [4]. | Serangan *header-only / zero-payload* seperti **SYN Flood**, **Port Scan (SYN scan)**, **Ping Sweep**, **ICMP Flood**, dan **ARP Spoofing**. |

### 2.2 Peta Sintesis 4 Paper Referensi Utama

Desain **MultiFusion-IDS** dibangun secara sistematis dengan mensintesis kontribusi spesifik dari empat publikasi acuan utama:

| No | Paper Referensi | Fokus & Dataset Asal | Kontribusi yang Diadopsi ke Proyek Kami | Keterbatasan Paper yang Kami Kembangkan |
|---|---|---|---|---|
| **1** | **Nack, McKenzie, & Bastian (IEEE MILCOM 2024)** <br> *ACI-IoT-2023* [1] | Perancangan dataset IoT realistis (*IoTRL*, 5 hari, wired + wireless). | Menjadi dataset utama kami (`ACI-IoT-2023.csv` + `ACI-IoT-2023-Payload.csv`); dokumentasi taksonomi serangan, *Injection Timing*, dan keterbatasan teknis (IPv6, PCAP >1 GB, konflik 6-tuple) langsung menjadi dasar aturan pembersihan di preprocessing. | Paper ini berfokus pada kurasi dataset, belum membangun sistem klasifikasi multimodal maupun benchmark ensemble. |
| **2** | **Farrukh dkk. (IEEE/ACM BDCAT 2022)** <br> *Payload-Byte* [2] | Ekstraksi & pelabelan PCAP terstandar (UNSW-NB15, CIC-IDS2017). | Prinsip pemisahan *metadata pencocokan* (IP/Port hanya untuk penautan, lalu dibuang agar bebas bias), konversi hex → integer `0–255` dengan *zero-padding* panjang tetap, penyertaan fitur header ringan (`sttl`, `total_len`, `protocol`), dan *undersampling* kelas Benign. | Hanya membandingkan model *flow-only* vs *payload-only* secara terpisah (belum menggabungkan keduanya secara multimodal). |
| **3** | **Khan, Farrukh, & Wali (IEEE ICC 2024)** <br> *ByteStack-ID* [3] | Klasifikasi payload berbasis citra grayscale & *Integrated Stacking* (CIC-IDS2017). | Transformasi distribusi frekuensi byte payload → citra grayscale **$16 \times 16$ ternormalisasi per paket**, arsitektur **Deep Concatenated 2D-CNN** (4 blok), dan konsep **Integrated Stacking** (base learner *One-vs-All* dibekukan → layer *penultimate* digabung ke *meta-learner* dense). | Hanya beroperasi di level paket (tanpa fitur flow) dan belum diuji pada lingkungan IoT modern (ACI-IoT-2023). |
| **4** | **Kiflay dkk. (Elsevier *Array*, 2024)** <br> *Multimodal NIDS* [4] | Fusi multimodal flow + payload dengan *Soft Voting* & *SHAP* (UNSW-NB15). | Arsitektur **Decision-Level Late Fusion (Soft Voting)** vs **Early Fusion**, pengujian **prefix payload ringkas (32–64 byte)** & fitur flow minimal (6 fitur IPFIX), penautan wajib pada *flow yang sama*, serta analisis **SHAP Explainability** per modalitas. | Hanya menggunakan Random Forest tunggal di tiap cabang (belum mengeksplorasi Deep CNN + Ensemble heterogen) dan membuang semua flow tanpa payload (belum menangani *zero-payload fallback*). |

**Kebaruan (*Novelty*) MultiFusion-IDS:**
1. Mengaplikasikan dan menguji **fusi multimodal (Flow + Payload)** secara komprehensif pada dataset IoT modern **ACI-IoT-2023** (yang menyediakan kedua modalitas sekaligus).
2. Membandingkan secara adil representasi payload dari tiga generasi metode: *compact prefix* (32–64B, Kiflay dkk.), *raw byte sequence/image* (256–1024B, Payload-Byte), dan *packet-normalized byte frequency grayscale image* ($16 \times 16$, ByteStack-ID).
3. Menggabungkan kekuatan **Ensemble Learning heterogen** di cabang tabular dan **Deep CNN / Integrated Stacking** di cabang payload.
4. Menyelesaikan celah praktis NIDS multimodal dunia nyata melalui **Modality-Aware Fallback Routing** agar flow tanpa payload (seperti Port Scan dan SYN Flood) tetap terklasifikasi optimal pada test set penuh.

---

## 3. Penjelasan Mendalam Dataset ACI-IoT-2023

### 3.1 Identitas, Sumber, & Lingkungan Pengambilan Data (IoTRL)

- **Nama Resmi:** *Army Cyber Institute Internet of Things Network Traffic Dataset 2023* (`ACI-IoT-2023`) [1, 5].
- **Institusi Pengembang:** Army Cyber Institute (ACI), United States Military Academy (USMA), West Point, New York, USA.
- **Sumber Akses:** [Kaggle - `emilynack/aci-iot-network-traffic-dataset-2023`](https://www.kaggle.com/datasets/emilynack/aci-iot-network-traffic-dataset-2023) (Versi 7) & IEEE DataPort (`DOI: 10.21227/qacj-3x32`).
- **Lisensi:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Periode Perekaman:** **5 hari berturut-turut** (30 Oktober – 3 November 2023, waktu lokal EDT / UTC−4).

`ACI-IoT-2023` direkam di **Internet of Things Research Lab (IoTRL)** yang dirancang menyerupai ekosistem rumah pintar (*smart home*) nyata dengan perangkat fisik **kabel (*wired*)** dan **nirkabel (*wireless*)**:

```text
                        [ Ubiquiti UniFi Security Gateway ]
                                         │
                             [ Ubiquiti EdgeSwitch 48 ]
                                         │
                          [ Ubiquiti Switch 48 (Port Mirror) ]
                       ┌─────────────────┴───────────────────┐
                       │ (Wireless)                          │ (Wired)
          [ UniFi Access Point AC Pro ]          ┌───────────┼───────────┬───────────────┐
                       │                         │           │           │               │
        ┌──────────────┴──────────────┐    [Wired Sniffer] [Attacker] [Home Assistant] [IoT Hubs & Servers]
   [Wireless Sniffer]         [Wireless IoT] (Razer Blade  (Kali Linux (Mac Pro)       • SmartThings Hub +
   (Razer Blade Pro 17)       • Canary Pro    Pro 17 +      Razer Blade                Aeotec/Fibaro/Kasa
   + TCPDUMP                  • Ring Camera   TCPDUMP)      Pro 17)                    • Philips Hue Bridge
                              • Samsung TV                                              + 6 Bulbs/Strip/Sensors
                              • Echo Dot                                               • Axis Cam (×4), Meraki,
                              • Ecobee Thermostat                                       D-Link Cam, QNAP NAS,
                              • Levoit & Honeywell                                     • Supermicro (×6), Dell (×2)
                              • iPhone 11 (×2), LattePanda (×4)
```

**Detail Teknis Perekaman & Pelabelan Asli [1]:**
1. **Otomasi Trafik Normal (*Benign*):** Menggunakan **Home Assistant** (berjalan di Mac Pro) untuk memicu interaksi realistis antar-perangkat (contoh: sensor gerak mendeteksi pergerakan lalu otomatis mengubah warna lampu Philips Hue).
2. **Penyadapan Trafik (*Sniffing*):** Menggunakan *port mirroring* pada switch untuk jalur kabel dan antarmuka Wi-Fi untuk jalur nirkabel, direkam paralel dengan `tcpdump` menjadi ratusan file `.pcap` tanpa menggunakan *hardware network TAP*.
3. **Ekstraksi Fitur Flow:** File `.pcap` diproses dengan **CICFlowMeter-3.0** untuk membentuk *bidirectional flow* (aliran dua arah) dan mengekstrak fitur statistiknya.
4. **Pelabelan Otomatis:** Menerapkan prinsip **Injection Timing (IT)**, peneliti mencatat stempel waktu mulai dan selesai setiap serangan dari laptop penyerang (Kali Linux), lalu skrip Python otomatis memberi label semua trafik pada jendela waktu tersebut dan menambahkan kolom `Connection Type` (`wired`/`wireless`).
5. **Generate Dataset Payload:** File `.pcap` diproses ulang menggunakan tool **Payload-Byte** [2] yang dimodifikasi khusus oleh tim ACI (standardisasi format timestamp, pembersihan sufiks `.0` pada nomor protokol, dan penyaringan label ganda pada pencocokan *6-tuple*).

---

### 3.2 Dua Modalitas File di Kaggle

| Aspek | File 1: `ACI-IoT-2023.csv` | File 2: `ACI-IoT-2023-Payload.csv` |
|---|---|---|
| **Modalitas Data** | **Flow Statistik (Tabular / Terstruktur)** | **Packet Payload Bytes (Tidak Terstruktur / Sekuensial)** |
| **Unit Baris (*Granularity*)** | 1 baris = **1 Bidirectional Network Flow** (kumpulan paket dalam 1 sesi komunikasi) | 1 baris = **1 Network Packet** (hanya paket yang memiliki isi payload non-kosong) |
| **Tool Generate** | `CICFlowMeter-3.0` | `Payload-Byte` (parser Scapy + pencocokan metadata) |
| **Ukuran File di Kaggle** | ±626 MB | ±5,5 GB |
| **Jumlah Baris Mentah** | **1.231.411 flow** | **±631.000 paket** *(paket tanpa payload sudah dibuang)* |
| **Jumlah Kolom** | **85 kolom** (7 metadata + 76 statistik flow + `Label` + `Connection Type`) | **10 kolom** (`srcip`, `sport`, `dstip`, `dsport`, `protocol_m`, `sttl`, `total_len`, `payload`, `stime`, `label`) |
| **Tantangan Utama** | Ketidakseimbangan ekstrem (termasuk `ARP Spoofing` sangat minim), nilai `±Inf`/`NaN`, `Timestamp` format ganda, duplikat flow. | Ukuran besar (5,5 GB → harus dibaca per *chunk*), sangat timpang (±95% Benign, ±3% DNS Flood), panjang string hex bervariasi. |

---

### 3.3 Anatomi Lengkap Fitur pada Kedua Modalitas

#### A. Pengelompokan 85 Kolom `ACI-IoT-2023.csv` (Flow Tabular)

Agar mudah dipahami, 85 kolom keluaran CICFlowMeter-3.0 + kolom tambahan ACI dikelompokkan menjadi **8 keluarga fitur**:

| Kelompok Fitur | Jumlah | Contoh Kolom Utama | Makna Jaringan & Peran dalam Deteksi Serangan |
|---|---:|---|---|
| **1. Identitas & Metadata Sesi** | 7 | `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Dst Port`, `Protocol`, `Timestamp` | Identitas komunikasi (*5-tuple* + waktu). **IP, Flow ID, Src Port, dan Timestamp WAJIB dibuang sebagai fitur model** agar model tidak menghafal IP penyerang Kali Linux (mencegah *shortcut learning*), namun dipakai untuk penautan paket! |
| **2. Durasi, Volume, & Laju Trafik** | 10 | `Flow Duration`, `Total Fwd Packet`, `Total Bwd packets`, `Total Length of Fwd/Bwd Packet`, `Flow Bytes/s`, `Flow Packets/s`, `Fwd/Bwd Packets/s`, `Down/Up Ratio` | Mengukur seberapa lama dan seberapa deras aliran data. Sangat kuat membedakan **DoS/Flood** (laju paket sangat tinggi, asimetri Fwd≫Bwd) dan **Slowloris** (durasi sangat panjang, byte per detik sangat kecil). |
| **3. Statistik Panjang Paket** | 16 | `Fwd/Bwd Packet Length (Max, Min, Mean, Std)`, `Packet Length (Min, Max, Mean, Std, Variance)`, `Average Packet Size`, `Fwd/Bwd Segment Size Avg` | Menggambarkan variasi ukuran paket. Trafik normal (streaming kamera, otomasi) memiliki variasi ukuran paket alami; serangan *flood* atau *scan* cenderung mengirim paket berukuran seragam/kecil (`Std ≈ 0`). |
| **4. Statistik Waktu Antar-Paket (IAT)** | 14 | `Flow IAT (Mean, Std, Max, Min)`, `Fwd IAT (Total, Mean, Std, Max, Min)`, `Bwd IAT (Total, Mean, Std, Max, Min)` | *Inter-Arrival Time* (selisih waktu antar-paket berturut-turut). Alat serangan otomatis (`hping3`, `nmap`, `hydra`) menghasilkan pola IAT yang sangat ritmis/singkat atau jeda terkontrol (seperti `slowloris`). |
| **5. Flag TCP & Panjang Header** | 14 | `FIN`, `SYN`, `RST`, `PSH`, `ACK`, `URG`, `CWR`, `ECE Flag Count`; `Fwd/Bwd PSH/URG Flags`; `Fwd/Bwd Header Length` | Menangkap status *handshake* TCP. **SYN Flood** memicu lonjakan `SYN` tanpa `ACK`; **Port Scan** memicu rasio `SYN` + `RST` tinggi. |
| **6. Bulk, Subflow, & TCP Window** | 14 | `Fwd/Bwd Bytes/Packet/Rate Bulk Avg`, `Subflow Fwd/Bwd Packets/Bytes`, `FWD/Bwd Init Win Bytes`, `Fwd Act Data Pkts`, `Fwd Seg Size Min` | Karakteristik pengiriman massal dan parameter *TCP stack* OS. `Init Win Bytes` membantu mengenali sidik jari OS penyerang (mis. `nmap` OS Scan). |
| **7. Dinamika Aktif & Idle** | 8 | `Active (Mean, Std, Max, Min)`, `Idle (Mean, Std, Max, Min)` | Durasi fase aktif pengiriman paket dibanding fase diam sebelum *timeout*. Sangat informatif membedakan koneksi persisten (seperti Slowloris atau sesi kamera) dari *burst* singkat. |
| **8. Target & Konteks Fisik** | 2 | `Label`, `Connection Type` (`wired`/`wireless`) | `Label` adalah target klasifikasi. `Connection Type` harus diaudit saat EDA: karena penyerang Kali Linux terhubung lewat jalur *wired*, fitur ini berisiko menjadi *shortcut* tak realistis jika langsung dipakai tanpa kajian. |

#### B. Anatomi 10 Kolom `ACI-IoT-2023-Payload.csv` (Packet Payload)

| Kolom | Tipe | Deskripsi | Peran dalam Pipeline |
|---|---|---|---|
| `srcip`, `dstip` | String | Alamat IPv4 sumber dan tujuan paket | **Hanya untuk penautan ke Flow (P3)**, dibuang sebelum pelatihan model [2]. |
| `sport`, `dsport` | Integer | Port sumber dan port tujuan | **Hanya untuk penautan ke Flow (P3)** (port tujuan tidak dijadikan fitur mentah payload agar bebas bias layanan) [2]. |
| `stime` | Float | Stempel waktu pengiriman paket dalam **Unix Epoch (UTC, detik)** | Kunci pencocokan jendela waktu paket terhadap interval `[t_start, t_end]` flow. |
| `protocol_m` | String/Int | Protokol komunikasi (TCP/UDP/ICMP/dll.; perlu pembersihan sufiks `.0` sesuai [1]) | Kunci penautan + **fitur header opsional** untuk uji ablasi S1 [2]. |
| `sttl` | Integer | *Source Time-To-Live* (batas maksimum *hop* router pada header IP) | **Fitur header opsional** untuk uji ablasi S1 (mengikuti Fig. 3 Payload-Byte [2]). |
| `total_len` | Integer | Total panjang paket IP (byte) | **Fitur header opsional** untuk uji ablasi S1 [2]. |
| `payload` | Hex String | Isi data mentah paket dalam format heksadesimal (2 karakter = 1 byte bernilai `0–255`) | **Input utama cabang Payload** → diubah menjadi vektor 1D, citra 2D, dan citra frekuensi byte $16 \times 16$. |
| `label` | String | Label trafik hasil pencocokan *Payload-Byte* | Target evaluasi *packet-level* (S1) & bahan audit kesepakatan label dengan Flow (P3). |

---

### 3.4 Taksonomi Serangan, Mekanisme Teknis, & Komplementaritas Modalitas

ACI-IoT-2023 mencakup trafik normal dan serangan dari 4 kategori besar. Evaluasi proyek dilakukan pada **dua tingkat granularitas**: **12 kelas halus (*fine-grained*)** dan **5 kategori makro (*coarse-grained*)**.

| Kategori (5 Class) | Soft Class (12 Kelas) | Tool Penyerang [1] | Mekanisme Serangan & Pola Trafik | Sinyal di **Flow** | Sinyal di **Payload** | Catatan Khusus di Dataset |
|---|---|---|---|---|---|---|
| **Benign** | `Benign` | Home Assistant + Perangkat IoT | Komunikasi normal sensor, kamera, otomasi, pembaruan status, web/cloud. | Kuat (pola periodik, rasio Fwd/Bwd seimbang) | Sangat Kuat (konten protokol beragam) | Mendominasi Payload CSV (±95%) karena hampir semua paket normal membawa data. |
| **Recon** | `Port Scan` | `nmap` | Memindai banyak port secara cepat untuk mencari layanan terbuka. | **Sangat Kuat** (durasi sangat singkat, 1–2 paket, flag SYN/RST tinggi) | **Sangat Lemah / Kosong** (paket probe umumnya tanpa payload) | Salah satu kelas terbesar di Flow CSV; minim di Payload CSV. |
| **Recon** | `Ping Sweep` | `nmap` | Mengirim ICMP Echo Request ke seluruh rentang IP subnet untuk mencari host aktif. | **Sangat Kuat** (protokol ICMP, ukuran paket kecil seragam) | Lemah / Minimal (data echo ICMP generik) | Signifikan di Flow CSV. |
| **Recon** | `OS Scan` | `nmap` | Mengirim paket probe TCP/UDP/ICMP khusus untuk mendeteksi *fingerprint* OS target. | **Kuat** (kombinasi flag TCP tak lazim, ukuran window bervariasi) | Lemah / Terbatas | Hadir di Flow CSV. |
| **Recon** | `Vulnerability Scan` | `nmap` (NSE scripts) | Menjalankan skrip pengujian kerentanan terhadap layanan & port terbuka. | Kuat (burst koneksi ke port layanan tertentu) | **Sedang–Kuat** (skrip NSE mengirim payload probe protokol) | Menjadi jembatan baik untuk fusi multimodal. |
| **Recon** | *(Host Discovery)* | `whois`, `traceroute` | Mengumpulkan informasi domain/rute jaringan. | — | — | **Tidak memiliki baris di Flow CSV** (tercatat di Table I [1], tidak muncul sebagai kelas di CSV olahan). |
| **DoS** | `ICMP Flood` | `hping3` | Membanjiri target dengan paket ICMP secara masif untuk menghabiskan bandwidth/CPU. | **Sangat Kuat** (laju paket ekstrem, protokol ICMP, IAT ≈ 0) | Sangat Lemah / Kosong | Kelas DoS terbesar di Flow CSV. |
| **DoS** | `SYN Flood` | `hping3` | Membanjiri paket TCP SYN tanpa menyelesaikan *3-way handshake* agar tabel koneksi penuh. | **Sangat Kuat** (flag SYN tinggi, 0 payload, `Total Bwd = 0`) | **Kosong** (paket SYN tidak membawa payload aplikasi) | Contoh klasik mengapa **Modality-Aware Fallback** wajib ada! |
| **DoS** | `UDP Flood` | `hping3` | Membanjiri port acak target dengan datagram UDP untuk memicu beban pemrosesan. | **Kuat** (protokol UDP, laju paket tinggi, tanpa respons atau ICMP Unreachable) | Sedang (jika membawa data acak/berulang) | Kelas minoritas di Flow CSV (~791 flow pada referensi standar). |
| **DoS** | `DNS Flood` | `python-dns-flood` | Membanjiri server/perangkat dengan kueri DNS massal (port 53). | Kuat (UDP/53, laju paket tinggi) | **Sangat Kuat** (struktur payload kueri DNS repetitif, entropi rendah) | Kelas serangan terbesar di Payload CSV (±3% dari total paket). |
| **DoS** | `Slowloris` | `slowloris` | Membuka banyak koneksi HTTP dan mengirim header parsial sangat lambat agar server macet. | Kuat (durasi sangat lama, laju byte rendah, banyak koneksi terbuka) | **Sangat Kuat** (fragmen header HTTP parsial berulang dalam payload) | Sangat diuntungkan oleh fusi Flow (durasi) + Payload (header HTTP). |
| **Brute Force** | `Dictionary Attack` | `hydra` | Mencoba ribuan kombinasi username/password ke layanan otentikasi (SSH/HTTP/Telnet). | Sedang (banyak sesi singkat berulang ke port auth yang sama) | **Kuat** (pola payload autentikasi/percobaan login berulang) | Kelas minoritas; penting diukur dengan per-class Recall & Macro-F1. |
| **Spoofing** | `ARP Spoofing` *(ARP Poisoning)* | `ettercap` | Mengirim balasan ARP palsu untuk memetakan MAC penyerang ke IP gateway (serangan MitM Layer-2). | **Sangat Terbatas** (CICFlowMeter berfokus pada Layer-3/4 IPv4) | **Sangat Terbatas / Kosong** (ARP bekerja di Layer-2 tanpa TCP/UDP payload) | **Kelas minoritas ekstrem** di Flow CSV (dilaporkan hanya beberapa sampel; wajib verifikasi di EDA & ditangani khusus saat split/SMOTE!). |

### 3.5 Profil Ketidakseimbangan Kelas (*Class Imbalance*) & Keterbatasan Dataset

1. **Ketidakseimbangan Ekstrem pada Kedua Modalitas:**
   - Pada **`ACI-IoT-2023.csv`** (1.231.411 baris), literatur benchmark melaporkan distribusi yang sangat timpang: kelas mayoritas seperti `Port Scan` (~441 ribu), `Benign` (~329 ribu), dan `ICMP Flood` (~225 ribu) mendominasi lebih dari 80% data, sementara kelas minoritas seperti `Dictionary Attack` (~6,4 ribu), `UDP Flood` (~791), hingga `ARP Spoofing` (sangat minim, hingga $n \approx 5$ pada versi tertentu) hanya menyumbang sebagian kecil dari total baris. *(Catatan: Angka distribusi persis per kelas pada Kaggle Versi 7 akan diverifikasi dan dicatat langsung melalui Notebook 01 EDA sebelum pemodelan).*
   - Pada **`ACI-IoT-2023-Payload.csv`** (±631 ribu baris), sekitar **±95%** data adalah `Benign` dan **±3%** adalah `DNS Flood`, sedangkan kelas lain sangat kecil atau bahkan absen karena **Payload-Byte membuang semua paket tanpa payload** [2].
   - **Implikasi:** Metrik *Accuracy* saja dapat menghasilkan angka semu >95% meskipun model gagal total mendeteksi serangan minoritas. Oleh karena itu, **Macro F1-Score** ditetapkan sebagai metrik utama proyek ini.

2. **Keterbatasan Bawaan Dataset (Berdasarkan Nack dkk. [1] & Audit Awal):**
   - **Tanpa IPv6:** `CICFlowMeter-3.0` tidak mampu mem-parsing paket IPv6, sehingga seluruh trafik IPv6 tidak masuk ke dataset berlabel.
   - **Flow Hilang dari PCAP >1 GB:** Pemrosesan file PCAP berukuran lebih dari 1 GB oleh CICFlowMeter menyebabkan sebagian flow hilang (*missing flows*), sehingga di tahap penautan (P3) akan ada sebagian paket Payload yang tidak menemukan induk Flow-nya (*unlinked packets*).
   - **Penyerang Tunggal (1 Laptop Kali Linux):** Semua serangan berasal dari perangkat penyerang terbatas; inilah alasan mutlak mengapa kolom `Src IP`, `Dst IP`, dan `Flow ID` harus dibuang agar model belajar **pola perilaku jaringan**, bukan menghafal alamat IP penyerang.
   - **Ambiguitas Stempel Waktu & Konflik 6-Tuple:** Format tanggal `Timestamp` di Flow CSV bercampur (`dd/mm/yyyy` vs `mm/dd/yyyy`) dan memakai zona waktu lokal EDT (UTC−4), sedangkan `stime` di Payload CSV berupa Unix Epoch UTC. Selain itu, jika dua serangan dilakukan cepat dari host yang sama, pencocokan 6-tuple dapat memicu konflik label [1]. Seluruh isu ini ditangani secara deterministik di [docs/PREPROCESSING.md](docs/PREPROCESSING.md).

---

## 4. Metodologi Penelitian & Ringkasan Preprocessing

### 4.1 Alur Metodologi End-to-End

```mermaid
flowchart TD
    A1["ACI-IoT-2023.csv<br/>(Flow Tabular: 1,23 jt baris, 85 kolom)"] --> B1["P1: Pembersihan Flow<br/>(Sanitasi kolom, fix Timestamp EDT→UTC,<br/>±Inf→NaN, drop konstan & duplikat)"]
    A2["ACI-IoT-2023-Payload.csv<br/>(Packet Payload: 5,5 GB, ±631 rb baris)"] --> B2["P1': Streaming Cleaning Payload<br/>(Chunk 100k, validasi hex, hitung<br/>histogram byte penuh, potong 1024B)"]

    B1 --> C["P2: Penyeragaman Label Dual-Level<br/>(12 Kelas Halus + 5 Kategori Makro)"]
    B2 --> C

    C --> D["P3: Penautan Lintas Modalitas<br/>(Canonical Bidirectional 5-Tuple + Jendela Waktu ±1 dtk)<br/>→ Menghasilkan flow_uid & Audit Kesepakatan Label"]

    D --> E["P4: Single Unified Split di Level Flow (70 / 15 / 15)<br/>(Stratified per 12 kelas; paket mewarisi split induk flow-nya)<br/>⛔ TEST SET DIKUNCI HINGGA EVALUASI AKHIR"]

    E --> F1["P5a: Cabang Flow (Fit di Train Saja)<br/>Buang ID/IP/Timestamp, median imputasi,<br/>signed_log1p, scaling, seleksi fitur & imbalance"]
    E --> F2["P5b: Cabang Payload (Fit di Train Saja)<br/>Prefix 32/64B, Sekuens 1D, Citra 2D,<br/>Byte-Freq Image 16×16, Benign cap + class weight"]

    F1 --> S2["S2: Variasi Preprocessing & Imbalance"]
    S2 --> S3["S3: Benchmark 7 Model Tunggal (Flow)"]
    S3 --> S4["S4: Ensemble Multi-Base-Model<br/>(Voting + OOF Stacking)"]

    F2 --> S1["S1: Eksplorasi Representasi Payload<br/>(Compact Prefix vs 1D/2D-CNN vs ByteStack-ID)"]
    S1 --> S3P["S3: Benchmark Model Tunggal (Payload)"]
    S3P --> S4P["S4: Integrated Stacking (ByteStack-ID)"]

    S4 --> S5["S5: Fusi Multimodal (Flow + Payload)<br/>Early vs Intermediate vs Late Fusion<br/>+ Modality-Aware Fallback (Zero-Payload)"]
    S4P --> S5
    F2 -.->|"P5c: Agregasi maks. 5 paket/flow"| S5

    S5 --> S6["S6: Evaluasi 12 vs 5 Kelas,<br/>SHAP Explainability, & Profil Efisiensi"]
    S6 --> DEP["Prototipe Interaktif Streamlit<br/>(Prediksi, Visualisasi Citra Payload, Grafik SHAP)"]
```

### 4.2 Enam Tahapan Pelaksanaan Riset

1. **Tahap 1 - Exploratory Data Analysis (EDA) & Audit Kualitas Data:**
   Menjalankan Notebook EDA di Kaggle untuk memverifikasi skema persis versi 7: distribusi 12 kelas & 5 kategori pada kedua file, proporsi `NaN`/`±Inf`, korelasi dan skewness fitur flow, uji *shortcut leakage* pada kolom `Connection Type`, distribusi panjang payload asli per kelas, serta visualisasi contoh citra grayscale $16 \times 16$ dan $32 \times 32$ untuk tiap jenis serangan.
2. **Tahap 2 - Preprocessing Terpadu & Penautan Antar-Modalitas:**
   Menghasilkan satu set artefak data bersih dengan **satu pembagian split bersama (`splits.parquet`)** agar seluruh skenario S1–S6 dapat dibandingkan secara adil (*apples-to-apples*) tanpa kebocoran data.
   > **Panduan teknis lengkap (algoritma, rumus, contoh konkret, penanganan edge-case, hingga 10 unit test validasi) tersedia di [docs/PREPROCESSING.md](docs/PREPROCESSING.md).**
3. **Tahap 3 - Pemodelan & Eksperimen Bertahap (S1–S5):**
   Menjalankan eksperimen berjenjang secara paralel oleh masing-masing PIC, di mana hasil terbaik dari tahap hulu (representasi terbaik S1, konfigurasi preprocessing terbaik S2, model tunggal terbaik S3, dan ensemble terbaik S4) menjadi masukan terstandar untuk fusi multimodal S5.
4. **Tahap 4 - Analisis Granularitas, Interpretabilitas (XAI), & Efisiensi (S6):**
   Menguji ketangguhan model pada dua level label (12 kelas vs 5 kategori), menjelaskan faktor keputusan menggunakan **SHAP** (fitur flow dominan dan posisi/nilai byte payload dominan), serta mengukur latensi inferensi untuk kelayakan *deployment* IoT.
5. **Tahap 5 - Evaluasi Final pada Test Set Terkunci:**
   Seluruh pemilihan model dan *hyperparameter tuning* dilakukan hanya pada *Validation Set* (atau CV internal di *Train Set*). *Test Set* (15%) dibuka **hanya satu kali** di akhir untuk pelaporan hasil objektif.
6. **Tahap 6 - Pengembangan Prototipe Streamlit:**
   Menyajikan model terbaik dalam antarmuka web interaktif yang memungkinkan pengguna mengunggah/memilih sampel trafik (fitur flow + hex payload), melihat visualisasi citra payload, membandingkan probabilitas cabang Flow vs Payload vs Fusi, serta melihat penjelasan SHAP lokal.

### 4.3 Ringkasan 7 Tahap Pipeline Preprocessing (`P0`–`P6`)

| Tahap | Nama Tahap | Ringkasan Proses Utama | Detail Lengkap |
|---|---|---|---|
| **P0** | *Dev Sample* Lokal | Mengambil irisan jendela waktu pendek dari tiap serangan + Benign (berisi semua flow & paket pada jendela itu) agar kode `src/` dapat diuji di laptop tanpa mengunduh 6 GB data mentah. | [docs/PREPROCESSING.md — P0](docs/PREPROCESSING.md#p0--pembuatan-development-sample-lokal) |
| **P1** | Pembersihan Flow | Strip spasi kolom, disambiguasi `Timestamp` (`dd/mm` vs `mm/dd`, EDT → UTC), ubah `±Inf` → `NaN`, buang kolom konstan & duplikat persis, audit konflik label, beri `flow_uid`. | [docs/PREPROCESSING.md — P1](docs/PREPROCESSING.md#p1--pembersihan--normalisasi-cabang-flow) |
| **P1'** | Streaming Payload | Baca 5,5 GB per *chunk* (100 ribu baris), validasi hex, catat panjang asli, **hitung histogram 256-byte dari payload penuh sebelum dipotong ke 1024 byte**, bersihkan `.0` protokol, deduplikasi. | [docs/PREPROCESSING.md — P1'](docs/PREPROCESSING.md#p1--streaming-cleaning-cabang-payload) |
| **P2** | Taksonomi Label | Pemetaan deterministik ke `label_12` dan `label_5` (`label_map.json`) + kebijakan khusus kelas super minoritas (`ARP Spoofing`) agar split dan SMOTE tidak gagal. | [docs/PREPROCESSING.md — P2](docs/PREPROCESSING.md#p2--penyeragaman-taksonomi-label--kebijakan-kelas-ekstrem) |
| **P3** | Penautan Flow–Paket | Pencocokan *canonical bidirectional 5-tuple* + jendela waktu $[t_{\text{start}} - \Delta t,\; t_{\text{end}} + \Delta t]$ menggunakan *binary search* cepat; laporkan *linkage rate* & kesepakatan label. | [docs/PREPROCESSING.md — P3](docs/PREPROCESSING.md#p3--penautan-paket-ke-flow-cross-modal-alignment) |
| **P4** | Split Terpadu | Stratified split **70/15/15** sekali di level `flow_uid`; paket tertaut mewarisi split induknya; paket tak tertaut dibagi dengan *Group Split* `(5-tuple kanonik, bucket 60 dtk)`. | [docs/PREPROCESSING.md — P4](docs/PREPROCESSING.md#p4--pembagian-data-terpadu-unified-flow-level-split) |
| **P5–P6** | Transformasi & Output | Cabang Flow (buang ID/IP/Timestamp, median imputasi, `signed_log1p`, scaling di train saja); Cabang Payload (Prefix 32/64B, 1D, 2D, Byte-Freq $16\times16$, agregasi maks. 5 paket/flow); simpan Parquet & `.npy`. | [docs/PREPROCESSING.md — P5a–P6](docs/PREPROCESSING.md#p5a--feature-engineering--transformasi-cabang-flow) |

---

## 5. Definisi Rinci Skenario Eksperimen (S1–S6)

Seluruh eksperimen dirancang secara **modular dan berurutan** agar setiap keputusan desain (representasi data, teknik preprocessing, pemilihan algoritma, strategi ensemble, hingga arsitektur fusi) didukung oleh bukti empiris yang terukur.

```text
  [P0–P6 Data Siap Pakai dengan 1 Split Bersama: Train 70% / Val 15% / Test 15%]
           │                                                  │
           ▼                                                  ▼
   ┌───────────────────┐                              ┌───────────────────┐
   │ S1 (PIC: Farrel)  │                              │  S2 (PIC: Very)   │
   │ Representasi      │                              │  Variasi Preproc  │
   │ Payload (4 tipe)  │                              │  (Seleksi × Imb.) │
   └─────────┬─────────┘                              └─────────┬─────────┘
             │ (Representasi terbaik)                           │ (Pipeline terbaik)
             ▼                                                  ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │                   S3 (PIC: Agil) - Benchmark Model Tunggal           │
   │     Cabang Flow (7 paradigma)        │     Cabang Payload (DL vs ML) │
   └──────────────────┬───────────────────┴──────────────────┬────────────┘
                      │ (Top base models diverse)            │ (Top CNN base)
                      ▼                                      ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │              S4 (PIC: Afsal) - Ensemble Learning Multi-Base          │
   │  Flow: Hard/Soft/Weighted Voting,    │  Payload: ByteStack-ID        │
   │        Out-of-Fold Stacking          │           Integrated Stacking │
   └──────────────────┬───────────────────┴──────────────────┬────────────┘
                      └──────────────────┬───────────────────┘
                                         ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │        S5 (PIC: Davin) - Fusi Multimodal & Zero-Payload Fallback     │
   │  Unimodal vs Early vs Intermediate vs Late (Soft Voting / Stacking)  │
   │  Evaluasi Ganda: Track A (Linked Flows) & Track B (Full Test Set)    │
   └─────────────────────────────────────┬────────────────────────────────┘
                                         ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │      S6 (Kolaboratif) - 12 vs 5 Kelas, SHAP XAI, & Profil Efisiensi  │
   └──────────────────────────────────────────────────────────────────────┘
```

---

### Skenario 1 (S1): Eksplorasi Representasi & Pemodelan Byte Payload
- **PIC:** Farrel Hasudungan Immanuel Limbong (`5025241016`)
- **Landasan Referensi:** *Payload-Byte* [2], *ByteStack-ID* [3], dan temuan panjang payload optimal *Kiflay dkk.* [4].
- **Tujuan:** Menentukan representasi data payload dan arsitektur ekstraktor fitur terbaik (dari sisi Macro-F1 maupun efisiensi komputasi) sebelum digabungkan ke sistem multimodal.
- **Pertanyaan Riset (RQ1):**
  1. Apakah representasi **distribusi frekuensi byte ($16 \times 16$ grayscale, ByteStack-ID)** lebih unggul dibandingkan deretan byte mentah (*raw bytes* 1D maupun 2D spasial) dalam mengenali serangan IoT pada ACI-IoT-2023?
  2. Seberapa besar pengaruh panjang potongan payload $N$, apakah **prefix ringkas 32–64 byte** [4] sudah mendekati performa $N = 1024$ byte dengan biaya komputasi jauh lebih rendah?
  3. Apakah penambahan 3 fitur header ringan (`sttl`, `total_len`, `protocol_m` [2]) meningkatkan deteksi secara signifikan?
- **Hipotesis:** Representasi *Byte Frequency Grayscale Image ($16 \times 16$)* + Deep Concatenated 2D-CNN akan paling stabil terhadap pergeseran posisi byte (*shift-invariant*) dan efisien, sementara 1D-CNN pada $N=256$ atau $N=784$ unggul dalam menangkap urutan string protokol (seperti header HTTP Slowloris). Penambahan prefix 32–64 byte diperkirakan sudah mencapai >90% kapasitas deteksi maksimum dengan latensi terkecil.
- **Variabel Kontrol:** Split data payload yang identik (turunan `splits.parquet`), kebijakan *Benign capping* + *class-weighted Cross-Entropy* yang sama, optimizer Adam, *early stopping* pada validation Macro-F1, `seed = 42`.
- **Variabel Independen (Matriks Eksperimen S1):**

| ID | Representasi Input | Dimensi / Panjang $N$ | Normalisasi | Model Utama | Referensi |
|---|---|---|---|---|---|
| `S1-A1` | Compact Raw Byte Vector | $N = 32$ byte | `/ 255.0` | Random Forest & 1D-CNN Ringan | Kiflay dkk. [4] |
| `S1-A2` | Compact Raw Byte Vector | $N = 64$ byte | `/ 255.0` | Random Forest & 1D-CNN Ringan | Kiflay dkk. [4] |
| `S1-B1` | 1D Raw Byte Sequence | $N = 256$ byte `(256, 1)` | `/ 255.0` | 1D-CNN (3 blok Conv1D + GlobalAvgPool) | Payload-Byte [2] |
| `S1-B2` | 1D Raw Byte Sequence | $N = 784$ byte `(784, 1)` | `/ 255.0` | 1D-CNN (3 blok Conv1D + GlobalAvgPool) | Payload-Byte [2] |
| `S1-B3` | 1D Raw Byte Sequence | $N = 1024$ byte `(1024, 1)` | `/ 255.0` | 1D-CNN (3 blok Conv1D + GlobalAvgPool) | DeepMAL / [2] |
| `S1-C1` | 2D Spatial Grayscale Image | $16 \times 16$ ($N=256$) | `/ 255.0` | 2D-CNN (3 blok Conv2D) | Wang dkk. / [3] |
| `S1-C2` | 2D Spatial Grayscale Image | $28 \times 28$ ($N=784$) | `/ 255.0` | 2D-CNN (3 blok Conv2D) | Standar 2D-IDS |
| `S1-C3` | 2D Spatial Grayscale Image | $32 \times 32$ ($N=1024$) | `/ 255.0` | 2D-CNN (3 blok Conv2D) | Standar 2D-IDS |
| `S1-D1` | **Byte Frequency Grayscale Image** | $16 \times 16$ (dari 256 nilai byte, **payload penuh**) | **Packet-specific max-norm** ($\text{count}(b)/\max \text{count}$) | **Deep Concatenated 2D-CNN** (4 blok, filter 8→16→32 + skip concat, Dense 64→32→16) | **ByteStack-ID [3]** |
| `S1-E1` | Ablasi Header (+3 fitur) | Representasi terbaik S1 + `[sttl, total_len, protocol_m]` | StandardScaler (train) | Arsitektur terbaik S1 (cabang dense tambahan) | Payload-Byte Fig. 3 [2] |

- **Metrik Evaluasi:** Validation Macro-F1 (utama), Per-class Recall/F1 (khususnya `DNS Flood`, `Slowloris`, `Dictionary Attack`, `Vulnerability Scan`), ROC-AUC OvR, ukuran memori tensor, dan waktu inferensi per 1.000 paket.
- **Output untuk Skenario Berikutnya:** (1) Representasi payload pemenang + bobot modelnya untuk S3 & S4, (2) ekstraktor *embedding* penultimate (16–64 dimensi) untuk Early Fusion di S5.

---

### Skenario 2 (S2): Variasi Preprocessing, Seleksi Fitur, & Penanganan Imbalance pada Cabang Flow
- **PIC:** Very Ardiansyah (`5025241026`)
- **Landasan Referensi:** Kiflay dkk. [4] (seleksi 6 fitur IPFIX & Feature Importance), Farrukh dkk. [2] (pembersihan & *undersampling*), serta karakteristik *extreme imbalance* ACI-IoT-2023 [1].
- **Tujuan:** Menemukan kombinasi strategi seleksi/reduksi fitur dan penanganan *class imbalance* terbaik untuk data tabular flow yang memaksimalkan deteksi kelas minoritas tanpa menyebabkan *overfitting* atau lonjakan *False Positive Rate* (FPR).
- **Pertanyaan Riset (RQ2):**
  1. Seberapa jauh reduksi dimensi (dari ~77 fitur menjadi top-$k$ atau bahkan 6 fitur IPFIX ala Kiflay dkk.) memengaruhi Macro-F1 dan kecepatan pelatihan?
  2. Strategi penanganan imbalance mana (*Class Weight*, *SMOTE/Borderline-SMOTE*, atau *Hybrid Resampling*) yang paling efektif mengangkat Recall kelas minoritas (`UDP Flood`, `Dictionary Attack`, `Slowloris`, `ARP Spoofing`) tanpa merusak Precision `Benign`?
- **Hipotesis:** Seleksi fitur berbasis *Tree Importance* atau *Mutual Information* (top-25/30 fitur) akan menyamai atau melampaui performa seluruh ~77 fitur dengan menghilangkan fitur redundan/kolinear, sedangkan kombinasi *Class Weight* atau *Hybrid Resampling* (undersampling mayoritas + oversampling terkontrol minoritas) akan memberikan rasio Macro-F1 vs FPR lebih baik daripada *full SMOTE* (yang rawan membuat sampel sintetis bising di ruang berdimensi tinggi).
- **Variabel Kontrol:** Split flow identik (`splits.parquet`), pembersihan P1 identik, dua model penguji tetap lintas karakter: **LightGBM** (representasi *tree-based*, tahan skala) dan **MLP / Logistic Regression** (representasi *gradient/linear*, sensitif terhadap skala & dimensi). *Catatan: Semua transformer di-fit HANYA di Train Split!*
- **Variabel Independen (Desain Faktorial 5 × 4 = 20 Kombinasi):**
  - **Faktor A - Seleksi / Reduksi Fitur (5 level):**
    1. `F0` - **All Clean Features** (~77 fitur setelah buang ID/IP/Timestamp & kolom konstan)
    2. `F1` - **IPFIX-Compact (6 Fitur)** (adaptasi Kiflay dkk. [4]: `Flow Duration`, `Total Fwd Packet`, `Total Bwd packets`, `Total Length of Fwd Packet`, `Total Length of Bwd Packet`, `Flow Bytes/s`)
    3. `F2` - **Mutual Information Filter** (Top-$k$, dengan $k \in \{20, 35\}$ dipilih lewat validasi)
    4. `F3` - **Embedded Tree Importance** (Top-$k$ berbasis LightGBM/RF *gain importance* pada train)
    5. `F4` - **PCA** (mempertahankan 95% varians kumulatif, pada fitur terskala)
  - **Faktor B - Penanganan Imbalance di Train Split (4 level):**
    1. `I0` - **None (Baseline)** (distribusi alami train)
    2. `I1` - **Cost-Sensitive Class Weighting** (`class_weight='balanced'` / bobot invers frekuensi)
    3. `I2` - **SMOTE / Borderline-SMOTE** (dengan *cap* sintetis rasional & `k_neighbors = min(5, n_min - 1)` agar aman untuk kelas super minoritas)
    4. `I3` - **Hybrid (Random Undersampling Mayoritas + Moderate SMOTE Minoritas)** (memangkas dominasi kelas besar ke batas tertentu sambil mengangkat kelas kecil, menghemat waktu latih & menekan noise)
  - **Uji Ablasi Tambahan (`S2-Ablation`):** Menguji dampak kehadiran vs penghapusan `Connection Type` (`wired`/`wireless`) dan `Dst Port` untuk membuktikan secara kuantitatif ada/tidaknya *spurious shortcut*.
- **Metrik Evaluasi:** Validation Macro-F1 (utama), Per-class Recall untuk 4 kelas paling minoritas, FPR pada kelas `Benign`, serta waktu pelatihan & ukuran matriks fitur.
- **Output untuk Skenario Berikutnya:** Pipeline preprocessing flow pemenang (`flow_pipeline_best`: daftar fitur terpilih + transformasi + strategi imbalance) yang dibakukan untuk S3, S4, dan S5.

---

### Skenario 3 (S3): Benchmark Model Tunggal Lintas Paradigma (Flow & Payload)
- **PIC:** Agil Lukman Hakim Muchdi (`5025241037`)
- **Landasan Referensi:** Tabel komparasi model pada *Payload-Byte* (Table V [2]) dan *ByteStack-ID* (Table II [3]).
- **Tujuan:** Memetakan performa, karakteristik error, dan *trade-off* akurasi-kecepatan dari berbagai keluarga algoritma tunggal pada masing-masing modalitas, sekaligus menyediakan kandidat *base model* yang beragam (*diverse*) untuk S4.
- **Pertanyaan Riset (RQ3):**
  1. Keluarga algoritma tunggal mana yang paling unggul pada cabang Flow tabular ACI-IoT-2023 dan mengapa?
  2. Pada cabang Payload, sejauh mana model Deep Learning (CNN terbaik S1) melampaui algoritma ML klasik (RF, LR, MLP) dan *hybrid* 1D-CNN+LSTM [2]?
  3. Apakah terdapat perbedaan pola kesalahan (*error diversity*) antar-keluarga model yang mendukung pembentukan ensemble di S4?
- **Hipotesis:** Pada cabang Flow, *Gradient Boosted Decision Trees* (LightGBM/XGBoost) dan Random Forest akan mencatat Macro-F1 tertinggi, sedangkan MLP memberikan *decision boundary* halus yang komplementer untuk ensembling. Pada cabang Payload, arsitektur CNN terbaik S1 akan jauh mengungguli model klasik (mengonfirmasi temuan ByteStack-ID [3] di mana 2D-CNN mencapai F1 78% vs RF 58% dan LR 42%).
- **Variabel Kontrol:** Menggunakan pipeline preprocessing terbaik hasil **S2** (untuk Flow) dan representasi payload terbaik hasil **S1** (untuk Payload) pada split yang sama. *Hyperparameter tuning* terukur (Randomized/Optuna Search pada Validation Set dengan anggaran evaluasi setara).
- **Matriks Model yang Diuji:**

| Cabang | Keluarga Algoritma | Model | Catatan Preprocessing Khusus |
|---|---|---|---|
| **Flow** | Linear | **Logistic Regression (Multinomial)** | Memakai `signed_log1p` + `StandardScaler` |
| **Flow** | Instance-Based | **K-Nearest Neighbors (KNN)** | Memakai `StandardScaler` + fitur tereduksi (S2) agar cepat |
| **Flow** | Single Tree | **Decision Tree (CART)** | Tanpa scaling; baseline interpretabel |
| **Flow** | Bagging Tree* | **Random Forest (RF)** | Tanpa scaling; acuan Kiflay dkk. [4] |
| **Flow** | Gradient Boosting* | **XGBoost** | Tanpa scaling; `hist` GPU/CPU |
| **Flow** | Gradient Boosting* | **LightGBM** | Tanpa scaling; cepat pada >800 ribu baris train |
| **Flow** | Neural Network | **Multi-Layer Perceptron (MLP)** | Memakai `signed_log1p` + `StandardScaler` + BatchNorm/Dropout |
| **Payload** | Classical ML Baseline | **Random Forest & Logistic Regression** | Input dari representasi terbaik S1 (diratakan) — acuan [2, 3] |
| **Payload** | Shallow/Deep Tabular NN | **MLP / 3-Layer DNN** | Acuan Table II Payload-Byte [2] |
| **Payload** | Sequence Deep Learning | **1D-CNN + LSTM** | Acuan Table II Payload-Byte [2] & ByteStack-ID [3] |
| **Payload** | Spatial/Freq Deep Learning | **CNN Terbaik dari S1** (1D-CNN / 2D-CNN / ByteStack-ID Base) | Arsitektur pemenang S1 |

*\*Catatan Penting Ketentuan Final Project:* Random Forest, XGBoost, dan LightGBM diperlakukan sebagai **model tunggal (*single estimator*)** pada S3. Penggabungan beberapa *base model* dari **keluarga algoritma yang berbeda** (*heterogeneous ensemble*) dilakukan secara khusus di S4.

- **Metrik Evaluasi:** Validation Macro-F1, Weighted-F1, Accuracy, ROC-AUC OvR, PR-AUC, FPR, matriks korelasi prediksi antar-model (*disagreement/diversity matrix*), waktu training (detik), dan latensi inferensi (ms/1000 sampel).
- **Output untuk Skenario Berikutnya:** Peringkat seluruh model tunggal + 3–4 model Flow terbaik yang paling beragam (*diverse*) untuk S4, serta model Payload tunggal terbaik untuk S4 & S5.

---

### Skenario 4 (S4): Ensemble Learning Multi-Base-Model (Flow & Payload)
- **PIC:** Afsal Murtaza (`5025241190`)
- **Landasan Referensi:** Prinsip diversitas ensemble Polikar yang diadopsi di *ByteStack-ID* [3] (Integrated Stacking) dan teknik Voting/Stacking heterogen.
- **Tujuan:** Membuktikan apakah penggabungan beberapa *base model* lintas paradigma mampu meningkatkan Macro-F1, menstabilkan varians prediksi, dan menekan FPR dibandingkan model tunggal terbaik S3 pada masing-masing modalitas.
- **Pertanyaan Riset (RQ4):**
  1. Pada cabang Flow, mekanisme agregasi ensemble mana (**Hard Voting**, **Soft Voting**, **Weighted Soft Voting**, atau **Out-of-Fold Stacking**) yang memberikan kenaikan Macro-F1 terbesar atas model tunggal terbaik S3?
  2. Pada cabang Payload, apakah **Integrated Stacking (ByteStack-ID)** [3] yang menggabungkan *base learner* One-vs-All dan dibekukan ke *meta-learner* dense mampu mengungguli satu model 2D-CNN multiclass tunggal (S3)?
- **Hipotesis:** *Weighted Soft Voting* dan *Out-of-Fold Stacking* (dengan meta-learner Logistic Regression terregulasi) pada kombinasi heterogen (mis. LightGBM + XGBoost + Random Forest + MLP) akan mengungguli model tunggal terbaik S3 terutama pada kelas-kelas yang sering tertukar (`Port Scan` vs `OS Scan`, `Slowloris` vs `Benign`), dan *ByteStack-ID Integrated Stacking* akan mengangkat Macro-F1 cabang Payload (+2–4% seperti temuan [3]: 78% → 81%).
- **Variabel Kontrol:** Set *base model* identik dari S3, split `splits.parquet` identik. **Aturan Anti-Leakage Khusus Stacking:** *Meta-features* pada tahap pelatihan *meta-learner* **WAJIB dihasilkan melalui Out-of-Fold (OOF) Stratified 5-Fold CV** di dalam *Train Split* (untuk Flow), atau melalui sub-split terpisah $D_1$ (base) dan $D_2$ (meta) di dalam *Train Split* (untuk ByteStack-ID), sehingga *meta-learner* tidak pernah dilatih pada prediksi *in-sample* yang terlalu percaya diri.
- **Matriks Eksperimen S4:**

| ID | Cabang | Metode Ensemble | Komposisi / Arsitektur | Mekanisme Penggabungan |
|---|---|---|---|---|
| `S4-F1` | Flow | **Hard Voting** | Top-3 / Top-4 *diverse base models* S3 (mis. LightGBM + XGBoost + RF + MLP) | Suara terbanyak (*majority class vote*) |
| `S4-F2` | Flow | **Uniform Soft Voting** | Sama dengan `S4-F1` | Rata-rata probabilitas: $P_j = \frac{1}{M}\sum_{m=1}^{M} P_j^{(m)}$ |
| `S4-F3` | Flow | **Weighted Soft Voting** | Sama dengan `S4-F1` | $P_j = \sum_{m=1}^{M} w_m P_j^{(m)}$, bobot $w_m$ dioptimasi di *Validation Set* (dengan $\sum w_m = 1$) |
| `S4-F4` | Flow | **Stacking (Linear Meta)** | Base: `S4-F1` (OOF 5-Fold probabilities) → Meta: **Logistic Regression** | *Meta-learner* belajar kalibrasi & korelasi error antar-kelas dari probabilitas OOF |
| `S4-F5` | Flow | **Stacking (Non-Linear Meta)** | Base: `S4-F1` (OOF 5-Fold probabilities) → Meta: **LightGBM / MLP Dangkal** | Menangkap interaksi non-linear antar-probabilitas base model (bandingkan risiko *overfitting* vs `S4-F4`) |
| `S4-P1` | Payload | **Heterogeneous Payload Soft Voting** | CNN terbaik S1 + 1D-CNN/LSTM + RF/MLP (Payload) | Rata-rata probabilitas lintas arsitektur payload |
| `S4-P2` | Payload | **ByteStack-ID Integrated Stacking** [3] | $C$ base learners Deep Concatenated 2D-CNN (*One-vs-All*, dilatih di $D_1$, bobot **dibekukan**, layer output dibuang → *concatenate* layer *penultimate* $16 \times C$ dim) → Meta-learner Dense (`512→256→128→64→32→C`, dilatih di $D_2$) | Penyatuan end-to-end representasi laten dari tiap detektor spesifik kelas menjadi satu jaringan terpadu |

- **Metrik Evaluasi:** Validation Macro-F1 (dibandingkan terhadap model tunggal terbaik S3 + uji signifikansi statistik McNemar/paired bootstrap), kalibrasi probabilitas (*Brier Score / Log-Loss*, sangat penting sebelum fusi probabilistik S5!), FPR, serta *overhead* waktu inferensi.
- **Output untuk Skenario Berikutnya:** (1) **Best Flow Ensemble ($h_{\text{flow}}$)** terkalibrasi, dan (2) **Best Payload Model/Ensemble ($h_{\text{payload}}$)** terkalibrasi sebagai dua cabang utama di S5.

---

### Skenario 5 (S5): Fusi Multimodal (Flow + Payload) & Mekanisme Fallback Zero-Payload
- **PIC:** Davin Adiputra Suryolaksana (`5025241220`)
- **Landasan Referensi:** *Kiflay dkk.* (Array 2024 [4] - Decision-Level Soft Voting vs Feature-Level Early Fusion).
- **Tujuan:** Menggabungkan informasi dari cabang Flow dan cabang Payload untuk membangun **MultiFusion-IDS**, membandingkan tiga paradigma fusi (*Early*, *Intermediate*, *Late*), serta menyelesaikan tantangan operasional **flow tanpa payload** secara elegan.
- **Pertanyaan Riset (RQ5):**
  1. Apakah sistem multimodal secara konsisten mengungguli *Unimodal Flow* dan *Unimodal Payload* pada flow yang memiliki kedua modalitas (*Track A*)?
  2. Di antara **Early Fusion**, **Intermediate Fusion**, dan **Late Fusion (Soft Voting / Weighted Soft Voting / Stacking)**, strategi fusi mana yang memberikan Macro-F1, stabilitas, dan kemudahan interpretasi terbaik?
  3. Bagaimana performa sistem pada **seluruh Test Set realistis (*Track B*)** yang mencakup flow tanpa payload (seperti SYN Flood & Port Scan) ketika menggunakan **Modality-Aware Fallback Routing**?
- **Hipotesis:** Mengonfirmasi dan memperluas temuan Kiflay dkk. [4], **Late Fusion (Weighted Soft Voting / Multimodal Stacking)** akan mengungguli Early Fusion maupun kedua sistem unimodal pada *Track A* (terutama pada serangan kaya konten seperti `Slowloris`, `DNS Flood`, `Dictionary Attack`, `Vulnerability Scan`), sekaligus mempertahankan keunggulan cabang Flow pada serangan tanpa payload melalui *Modality-Aware Fallback* di *Track B*.
- **Penyelarasan Multi-Paket ke 1 Flow (P5c):** Karena 1 flow dapat memiliki $K \ge 1$ paket payload, maksimal $K_{\max} = 5$ paket pertama (urut kronologis `stime`) diagregasi per flow:
  - *Late Fusion:* $P_{\text{payload}}(\text{flow}) = \frac{1}{K}\sum_{k=1}^{K} P_{\text{payload}}(\text{pkt}_k)$ (mean pooling probabilitas; dibandingkan juga dengan *max-attack-confidence pooling* sebagai uji sensitivitas).
  - *Early/Intermediate Fusion:* $\mathbf{e}_{\text{payload}}(\text{flow}) = \frac{1}{K}\sum_{k=1}^{K} \mathbf{e}_{\text{CNN}}(\text{pkt}_k)$ (mean pooling *embedding* layer *penultimate* CNN).
- **Protokol Evaluasi Ganda (Kunci Validitas Ilmiah!):**
  - **Track A - Paired/Linked Flows Subset (`has_payload == 1`):** Hanya flow yang memiliki pasangan $\ge 1$ paket payload. Mengukur **sinergi murni fusi multimodal** secara adil (semua metode melihat sampel yang 100% sama).
  - **Track B - Full Flow Test Set (`has_payload ∈ {0, 1}`):** Seluruh flow pada split evaluasi. Menerapkan **Modality-Aware Fallback Routing**:
    $$P_{\text{final}}(x) = \begin{cases} \mathcal{F}\!\big(P_{\text{flow}}(x),\, P_{\text{payload}}(x)\big), & \text{jika } \text{has\_payload}(x) = 1 \\ P_{\text{flow}}(x), & \text{jika } \text{has\_payload}(x) = 0 \end{cases}$$
    Dengan demikian, serangan *zero-payload* (`SYN Flood`, `Port Scan`, `ICMP Flood`, `ARP Spoofing`) tidak terbuang dan tidak dirusak oleh prediksi kosong!
- **Matriks Eksperimen S5:**

| ID | Pendekatan | Deskripsi Teknis | Track Evaluasi |
|---|---|---|---|
| `S5-0A` | **Baseline Unimodal Flow** | Ensemble Flow terbaik S4 ($h_{\text{flow}}$) saja | Track A & Track B |
| `S5-0B` | **Baseline Unimodal Payload** | Model/Ensemble Payload terbaik S1/S4 ($h_{\text{payload}}$) saja (diagregasi per flow) | Track A |
| `S5-E1` | **Early Fusion (Raw 32B + Flow)** | Penggabungan langsung fitur Flow terbaik S2 + 32 byte pertama payload (rata-rata/paket pertama) → diklasifikasi oleh LightGBM & RF (replikasi langsung pembanding Early Fusion Kiflay dkk. [4]) | Track A & B (zero-pad + flag `has_payload`) |
| `S5-E2` | **Early Fusion (CNN Embedding + Flow)** | Penggabungan fitur Flow terbaik S2 + vektor *embedding* CNN payload (16–64 dim, hasil P5c) → diklasifikasi oleh LightGBM / MLP | Track A & B (zero-pad + flag `has_payload`) |
| `S5-I1` | **Intermediate Fusion (Dual-Branch Joint NN)** | Cabang MLP (Flow) + Cabang CNN (Payload) digabung di layer fusi terpadu (*concat* + *gated attention*), dilatih *end-to-end* dengan *modality dropout* 20% agar tahan terhadap payload hilang | Track A & B |
| `S5-L1` | **Late Fusion - Uniform Soft Voting** | $P_j(x) = \frac{1}{2}\big(P_j(x, h_{\text{flow}}) + P_j(x, h_{\text{payload}})\big)$, formulasi langsung Eq. (2)–(3) Kiflay dkk. [4] | Track A & Track B (Fallback) |
| `S5-L2` | **Late Fusion - Weighted Soft Voting** | $P_j(x) = \alpha P_j(x, h_{\text{flow}}) + (1 - \alpha) P_j(x, h_{\text{payload}})$, dengan $\alpha \in [0, 1]$ dituning di Validation Set (opsional: bobot spesifik per kelas $\alpha_j$) | Track A & Track B (Fallback) |
| `S5-L3` | **Late Fusion - Multimodal Stacking** | Meta-learner (Logistic Regression / LightGBM dangkal) menerima vektor input $[P_{\text{flow}},\, P_{\text{payload}},\, \text{has\_payload},\, \log(1 + n_{\text{pkts}})]$ dari prediksi OOF/Val | Track A & Track B |

- **Metrik Evaluasi:** Macro-F1, Per-class F1 gain ($\Delta\text{F1}$ dibanding Unimodal Flow & Unimodal Payload), ROC-AUC OvR, Confusion Matrix, FPR, dan analisis *error rescue* (berapa banyak sampel salah di Flow yang berhasil "diselamatkan" oleh Payload, dan sebaliknya!).
- **Output untuk Skenario Berikutnya:** Model **MultiFusion-IDS** terbaik untuk evaluasi final S6 dan integrasi ke aplikasi Streamlit.

---

### Skenario 6 (S6): Evaluasi Granularitas Taksonomi (12 vs 5 Kelas), Explainability (SHAP), & Profil Efisiensi Deployment
- **PIC:** Kolaboratif Seluruh Tim (Kelompok 8)
- **Landasan Referensi:** Kiflay dkk. [4] Section 5.1 (*SHAP Model Explainability* & perbandingan explainability Early vs Late Fusion) dan kebutuhan praktis NIDS IoT [1, 3].
- **Tujuan:** Melengkapi evaluasi akademis dan praktis sistem terbaik hasil S5 dari tiga sudut pandang krusial: **granularitas label**, **transparansi keputusan (XAI)**, dan **kelayakan operasional (*deployment*)**.
- **Tiga Pilar Eksperimen S6:**
  1. **S6-A - Evaluasi Lintas Granularitas (12 Kelas Halus vs 5 Kategori Makro):**
     - Membandingkan model yang dilatih pada 12 kelas (lalu dipetakan ke 5 kategori saat evaluasi) vs model yang dilatih langsung pada 5 kategori makro.
     - Membedah kesalahan prediksi menjadi **kesalahan intra-kategori** (mis. `Port Scan` terdeteksi sebagai `OS Scan`, tetap terdeteksi sebagai ancaman *Recon*) vs **kesalahan inter-kategori kritis** (serangan terdeteksi sebagai `Benign` = *False Negative*, atau `Benign` terdeteksi sebagai serangan = *False Positive*).
  2. **S6-B - Explainable AI (SHAP) Lintas Modalitas:**
     - **TreeSHAP** pada cabang Flow Ensemble: mengidentifikasi 15 fitur statistik paling berpengaruh secara global dan per kelas serangan (mis. apakah `SYN Flag Count` mendominasi `SYN Flood`, `Flow Duration` mendominasi `Slowloris`?).
     - **DeepSHAP / GradientSHAP** pada cabang Payload CNN: memvisualisasikan *saliency/attribution map* pada posisi byte (0–31 dst.) atau indeks nilai byte (0–255 pada citra $16 \times 16$) untuk melihat byte mana yang memicu alarm serangan (sejalan dengan temuan Kiflay dkk. [4] Fig. 8).
     - **Perbandingan Transparansi Late Fusion vs Early Fusion:** Membuktikan secara visual bahwa Late Fusion mempertahankan atribusi kontribusi yang jelas per cabang (Flow vs Payload), sedangkan Early Fusion mencampur atribusi keduanya [4].
  3. **S6-C - Profil Efisiensi Komputasi & Prototipe Streamlit:**
     - Mengukur: (a) total ukuran artefak model di disk (MB), (b) waktu pelatihan (menit), (c) latensi inferensi rata-rata & p95 (ms per flow), dan (d) *throughput* (flow/detik) pada CPU laptop vs GPU Kaggle.
     - Merancang & mendemonstrasikan aplikasi **Streamlit** yang memuat model terpilih untuk inferensi interaktif, visualisasi citra grayscale payload, rincian skor probabilitas Flow vs Payload vs Fusi, dan *waterfall plot* SHAP.

---

## 6. Protokol Evaluasi & Pencegahan Kebocoran Data

### 6.1 Metrik Evaluasi Utama & Pendukung

| Metrik | Kategori | Alasan Penggunaan |
|---|---|---|
| **Macro F1-Score** | **Metrik Utama** | Memberi bobot setara kepada setiap kelas (termasuk kelas minoritas seperti `Dictionary Attack`, `UDP Flood`, `Slowloris`, `ARP Spoofing`), sehingga tidak tertipu oleh dominasi `Benign` / `Port Scan` [2, 3]. |
| **Per-Class Precision, Recall, F1** | Diagnostik Utama | Mengungkap kelas spesifik mana yang tertolong oleh cabang Payload vs cabang Flow. |
| **ROC-AUC (One-vs-Rest) & PR-AUC** | Kualitas Ranking | Mengukur kemampuan pemisahan probabilitas di seluruh *threshold*; **PR-AUC** sangat sensitif untuk kelas minoritas ekstrem [4]. |
| **False Positive Rate (FPR)** | Kelayakan Operasional | Di lingkungan SOC/IoT nyata, FPR tinggi memicu *alert fatigue* sehingga analis mengabaikan alarm serangan sungguhan [4]. |
| **Confusion Matrix (Raw & Normalized)** | Analisis Error | Memetakan pola kebingungan antar-kelas (intra-kategori vs inter-kategori). |
| **Training Time, Latency (ms/flow), & Model Size (MB)** | Efisiensi | Menilai kelayakan *trade-off* antara akurasi multimodal/ensemble dan keterbatasan sumber daya IoT/edge. |

### 6.2 Kontrak Nol Kebocoran Data (*Zero Data Leakage*)

1. **Split Sekali di Level Flow:** Pembagian `70 / 15 / 15` dilakukan hanya sekali pada `flow_uid` (`splits.parquet`). Semua paket yang tertaut **wajib mengikuti split flow induknya**—dilarang keras melakukan split acak di level paket.
2. **Fit Hanya pada Data Train:** Imputasi median, `StandardScaler`, seleksi fitur (MI/Tree Importance), PCA, *Benign capping*, dan SMOTE **hanya boleh di-fit pada Train Split**.
3. **Tanpa Kolom Identitas / Shortcut:** `Flow ID`, `Src IP`, `Dst IP`, `Src Port`, dan `Timestamp` tidak pernah masuk sebagai fitur model. `Connection Type` diaudit secara khusus sebelum diputuskan.
4. **Penautan Berbasis Sesi, Bukan Label:** Paket dan flow ditautkan murni lewat *canonical 5-tuple* + jendela waktu, **tidak pernah** mencocokkan menggunakan kolom `Label`.
5. **Stacking Bebas Overfitting (Out-of-Fold):** *Meta-learner* di S4 dan S5 hanya dilatih menggunakan prediksi *Out-of-Fold* (atau subset terpisah $D_2$ di dalam Train), bukan prediksi *in-sample* dari data yang sama.
6. **Kunci Test Set (*Test Set Vault*):** Seluruh iterasi dan tuning dilakukan pada Validation Set; Test Set hanya dievaluasi sekali pada tahap pelaporan akhir.

---

## 7. Struktur Repository & Alur Eksekusi

### 7.1 Rencana Struktur Folder Proyek

```text
MultiFusion-IDS/
├── docs/
│   └── PREPROCESSING.md          # Panduan teknis rinci pipeline preprocessing (P0–P6) & validasi
├── src/                          # Modul Python modular (diuji lokal, diimpor di Kaggle Notebook)
│   ├── config.py                 # Path, random seed, konstanta label & parameter
│   ├── flow_cleaner.py           # P1: sanitasi kolom, disambiguasi Timestamp EDT→UTC, ±Inf, deduplikasi
│   ├── payload_cleaner.py        # P1': chunked streaming, hex parser, full-payload byte histogram
│   ├── label_taxonomy.py         # P2: mapping 12 kelas & 5 kategori + guard kelas minoritas
│   ├── linker.py                 # P3: canonical 5-tuple + binary-search temporal linking + audit
│   ├── splitter.py               # P4: unified flow-level stratified split + group split unlinked
│   ├── flow_features.py          # P5a: signed_log1p, scaling, feature selection, imbalance pipeline
│   ├── payload_transforms.py     # P5b–P5c: prefix 32/64B, 1D/2D, Byte-Freq 16×16, pooling K paket
│   ├── models_payload.py         # Arsitektur 1D-CNN, 2D-CNN, ByteStack-ID Concatenated CNN & Stacking
│   ├── fusion.py                 # Early, Intermediate, Late Fusion + Modality-Aware Fallback Routing
│   └── evaluate.py               # Metrik Macro-F1, PR-AUC, FPR, Confusion Matrix, SHAP helpers
├── notebooks/                    # Notebook eksekusi di Kaggle (dataset di-mount langsung, 0 GB unduhan)
│   ├── 01_eda_audit.ipynb        # Verifikasi skema v7, distribusi kelas, Connection Type, citra payload
│   ├── 02_preprocessing.ipynb    # Eksekusi penuh P0–P6 → menghasilkan artefak Parquet & .npy
│   ├── 03_s1_payload_repr.ipynb  # Skenario S1 (PIC: Farrel)
│   ├── 04_s2_flow_preproc.ipynb  # Skenario S2 (PIC: Very)
│   ├── 05_s3_single_models.ipynb # Skenario S3 (PIC: Agil)
│   ├── 06_s4_ensemble.ipynb      # Skenario S4 (PIC: Afsal)
│   ├── 07_s5_multimodal.ipynb    # Skenario S5 (PIC: Davin)
│   └── 08_s6_xai_eval.ipynb      # Skenario S6 (Kolaboratif: 12 vs 5 kelas, SHAP, efisiensi, test final)
├── app/                          # Prototipe interaktif Streamlit
│   └── app.py
├── tests/                        # Unit test otomatis untuk kontrak preprocessing & anti-leakage
│   └── test_preprocessing.py
├── requirements.txt
└── README.md                     # Dokumen utama proyek (file ini)
```

### 7.2 Alur Kerja & Cara Menjalankan

1. **Siapkan Lingkungan Kaggle Notebook:**
   - Buat notebook baru di Kaggle dan tambahkan input dataset `emilynack/aci-iot-network-traffic-dataset-2023` (versi 7) melalui **Add Input**.
   - Jalankan `01_eda_audit.ipynb` untuk mengonfirmasi ejaan string label dan statistik mentah versi 7, lalu `02_preprocessing.ipynb` untuk menghasilkan artefak olahan (simpan sebagai Kaggle Dataset Output privat tim agar dapat langsung di-mount oleh notebook S1–S6).
2. **Jalankan Eksperimen S1–S6:**
   - Setiap PIC menjalankan notebook skenarionya (`03`–`08`) di Kaggle dengan membaca artefak preprocessing yang sama, lalu mencatat hasil metrik dan menyimpan bobot model terbaik.
3. **Jalankan Prototipe Streamlit secara Lokal (Python 3.12 via `uv`):**

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
pytest tests/test_preprocessing.py
streamlit run app/app.py
```

---

## 8. Ringkasan Hasil Akhir (Evaluasi Test Set Pra-Registrasi S6 — Pipeline Modular)

Evaluasi final dilakukan **satu kali** pada *Test Set* terkunci (`176.274` flow, `55.211` paket; `Track A = 5.506` flow ber-payload) dengan protokol pra-registrasi ([docs/S6.md](docs/S6.md)). Karena `ARP Spoofing` hanya memiliki 1 sampel di validasi/test, peringkat utama memakai **Macro-F1 robust** (kelas dengan $\ge 10$ sampel) berdampingan dengan Macro-F1 12 kelas:

| Sistem | Track | Macro-F1 Robust | Macro-F1 12 Kelas | Benign FPR | Serangan → Benign | Latensi 1-Flow (p50) | Ukuran Artefak |
|---|---|---:|---:|---:|---:|---:|---:|
| **LightGBM Tunggal (S3)** | Track B (Full) | 0,9909 | 0,9083 | 0,52% | **80** | **1,13 ms** | **38,36 MB** *(bundle S3)* |
| **$h_{\text{flow}}$ Stacking LR Set A (S4)** | Track B (Full) | 0,9902 | 0,9077 | **0,46%** | 109 | 20,89 ms | 39,45 MB |
| **Early Fusion `S5-E2` (Tanpa Routing)** | Track B (Full) | **0,9913** | **0,9087** | 0,50% | 82 | — | — |
| **MultiFusion-IDS `S5-H1` (Utama)** | Track B (Full) | 0,9902 | 0,9077 | 0,47% | 110 | 27,16 ms | 49,16 MB |
| **Flow-Only `S5-0A`** | Track A (Linked) | **0,9969** | **0,9976** | **0,03%** | **3** | — | — |
| **Late Fusion `S5-L2` ($\alpha=0{,}64$)** | Track A (Linked) | **0,9969** | **0,9976** | **0,03%** | 4 | — | — |
| **MultiFusion-IDS `S5-H1` / `S5-E2` (Utama)** | Track A (Linked) | 0,9942 | 0,9832 | 0,06% | 4 | — | — |
| **Payload-Only `S5-0B`** | Track A (Linked) | 0,9423 | 0,7745 | 0,25% | 29 | — | — |

**Temuan Kunci Proyek:**
- **Granularitas (`S6-A`):** Macro-F1 5 kategori robust mencapai **0,9981** (`S5-H1`/`h_flow`) hingga **0,9983** (`LightGBM`) dengan **0 kesalahan antar-kategori serangan** dan hanya `0–1` kesalahan intra-kategori — hampir 100% kesalahan terjadi murni pada batas `Benign ↔ Serangan`.
- **Signifikansi Statistik:** Di Test Set, cabang Flow pada Track A (`S5-0A`) sudah mencapai akurasi `99,93%` (`Macro-F1 Robust 0,9969`), sehingga fusi multimodal `S5-H1` setara secara statistik dengan Flow-only (McNemar $p = 0{,}6250$), begitu pula $h_{\text{flow}}$ vs LightGBM tunggal pada Track B ($p = 0{,}6705$).
- **Explainability (`S6-B`) & Deployment (`S6-C`):** TreeSHAP mengonfirmasi pendorong domain (`SYN Flag Count` → SYN Flood, `dstport_top_80` + `Idle Max` → Slowloris, `dstport_top_53` → DNS Flood, `dstport_top_22` → Dictionary Attack) serta proporsi `64% Flow / 36% Payload` pada `S5-L2`. Untuk *edge deployment* cepat, LightGBM tunggal (`1,13 ms p50`, `25.060 flow/dtk`) paling efisien; seluruh mode tersedia interaktif melalui `streamlit run app/app.py`.

---

## 9. Daftar Referensi

1. **E. A. Nack, M. C. McKenzie, and N. D. Bastian**, *"ACI-IoT-2023: A Robust Dataset for Internet of Things Network Security Analysis,"* in *Proc. IEEE Military Communications Conference (MILCOM)*, 2024, doi: [10.1109/MILCOM61039.2024.10773916](https://ieeexplore.ieee.org/document/10773916).
2. **Y. A. Farrukh, I. Khan, S. Wali, D. Bierbrauer, J. A. Pavlik, and N. D. Bastian**, *"Payload-Byte: A Tool for Extracting and Labeling Packet Capture Files of Modern Network Intrusion Detection Datasets,"* in *Proc. IEEE/ACM International Conference on Big Data Computing, Applications and Technologies (BDCAT)*, Dec. 2022, pp. 58–67, doi: [10.1109/BDCAT56447.2022.00015](https://ieeexplore.ieee.org/document/10062281).
3. **I. Khan, Y. A. Farrukh, and S. Wali**, *"ByteStack-ID: Integrated Stacked Model Leveraging Payload Byte Frequency for Grayscale Image-based Network Intrusion Detection,"* in *Proc. IEEE International Conference on Communications (ICC)*, 2024, pp. 2731–2736, doi: [10.1109/ICC51166.2024.10622596](https://ieeexplore.ieee.org/document/10622596).
4. **A. Kiflay, A. Tsokanos, M. Fazlali, and R. Kirner**, *"Network intrusion detection leveraging multimodal features,"* *Array*, vol. 22, Art. no. 100349, May 2024, doi: [10.1016/j.array.2024.100349](https://www.sciencedirect.com/science/article/pii/S2590005624000158).
5. **N. Bastian, D. Bierbrauer, M. McKenzie, and E. Nack**, *"ACI IoT Network Traffic Dataset 2023,"* IEEE DataPort, Dec. 2023, doi: [10.21227/qacj-3x32](https://dx.doi.org/10.21227/qacj-3x32). Kaggle mirror: [emilynack/aci-iot-network-traffic-dataset-2023](https://www.kaggle.com/datasets/emilynack/aci-iot-network-traffic-dataset-2023).
