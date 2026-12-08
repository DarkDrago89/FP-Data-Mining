# Beginner's Code Guide — MultiFusion-IDS (`src/`)

If the `src/` folder looks big at first, **you do NOT need to read all 11 files at once!**
Each file handles **one single job** from our preprocessing & experiment pipeline.

---

## 1. What Each File Does (In One Sentence)

| File | Stage | What It Does |
|---|---|---|
| `src/config.py` | Setup | Holds shared settings (`RANDOM_STATE = 42`, split ratios `70/15/15`, forbidden columns, and auto-detected Kaggle/local paths). |
| `src/label_taxonomy.py` | **P2** | Turns raw label strings into clean IDs: **12 fine classes (`y_12`)** and **5 macro categories (`y_5`)**. |
| `src/flow_cleaner.py` | **P1** | Cleans `ACI-IoT-2023.csv` (strips header spaces, fixes mixed dates `EDT → UTC`, replaces `±Inf` with `NaN`, removes constant/duplicate rows). |
| `src/payload_cleaner.py` | **P1'** | Streams the 5.5 GB `ACI-IoT-2023-Payload.csv` in chunks, builds the **full-packet 256-bin histogram** (for ByteStack-ID) and **first 1024 raw bytes**. |
| `src/linker.py` | **P3** | Matches packets to their parent flow using `(IP, port, protocol)` + timestamp window—**without ever looking at labels**. |
| `src/splitter.py` | **P0, P4, P6** | Splits data **once** at the flow level (`70 / 15 / 15`) so linked packets follow their parent flow, and saves clean Parquet/NumPy files. |
| `src/flow_features.py` | **P5a / S2** | Imputes `NaN` with **Train medians**, encodes `Protocol` & `Dst Port`, scales features, and runs `S2` feature selection & SMOTE/class weights. |
| `src/payload_transforms.py` | **P5b–P5c / S1** | Converts bytes into `prefix` (32/64B), `seq1d`, `spatial2d`, or `bytefreq2d` (`16×16`), caps Benign on Train, and pools up to `K=5` packets per flow. |
| `src/models_payload.py` | **S1, S3, S4** | PyTorch neural networks: `Payload1DCNN`, `Payload2DCNN`, `ByteStackConcatCNN`, `PayloadCNNLSTM`, and `ByteStackIntegratedStacking`. |
| `src/fusion.py` | **S5** | Combines Flow + Payload (Early, Intermediate Gated NN, Late Soft Voting/Stacking) with **Zero-Payload Fallback** for attacks like SYN Flood. |
| `src/evaluate.py` | **S1–S6** | One shared function `compute_classification_metrics()` so every teammate measures Macro-F1, Benign FPR, ROC-AUC, PR-AUC, and latency identically. |

---

## 2. Which Files Should *You* Read? (By Team Member)

- **Farrel (S1 — Payload Representations):** `payload_transforms.py` → `models_payload.py` → `evaluate.py` → `notebooks/03_s1_payload_repr.ipynb`
- **Very (S2 — Flow Preprocessing & Imbalance):** `flow_features.py` → `evaluate.py`
- **Agil (S3 — Single-Model Benchmarks):** `flow_features.py` → `models_payload.py` → `evaluate.py`
- **Afsal (S4 — Ensemble & ByteStack-ID Stacking):** `models_payload.py` (`ByteStackIntegratedStacking`) → `evaluate.py`
- **Davin (S5 — Multimodal Fusion & Fallback):** `payload_transforms.py` (`aggregate_packets_to_flows`) → `fusion.py` → `evaluate.py`

---

## 3. How the Whole Pipeline Connects (15-Line Bird's-Eye View)

```python
# 1. Clean both raw datasets (Stages P1 & P1')
flows_clean, _ = clean_flows(raw_flows_df)
pkts_clean, raw1024, bytefreq256, _ = clean_payload_dataframe(raw_payload_df)

# 2. Match packets to flows using 5-tuple + timestamp (Stage P3)
flows_linked, pkts_linked, _ = link_packets_to_flows(flows_clean, pkts_clean)

# 3. Split ONCE at the flow level (70/15/15) so Train/Val/Test never leak (Stage P4)
flows_split, pkts_split, splits_df, _ = create_unified_splits(flows_linked, pkts_linked)

# 4. Prepare Flow features (fit ONLY on Train!) (Stage P5a)
prep = FlowFeaturePreprocessor(scale_mode="tree")
X_train_flow = prep.fit_transform(flows_split[flows_split["split"] == "train"])
X_val_flow   = prep.transform(flows_split[flows_split["split"] == "val"])

# 5. Prepare Payload 16x16 Byte-Frequency images (Stage P5b)
X_val_payload = build_payload_representation(raw1024, bytefreq256, mode="bytefreq2d")
```

To see every step verified on synthetic data, run:

```powershell
.\.venv\Scripts\Activate.ps1
pytest -v
```
