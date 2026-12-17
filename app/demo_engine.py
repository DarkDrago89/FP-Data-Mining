"""
demo_engine.py — Inference, Payload Imaging, & TreeSHAP Engine for Streamlit
============================================================================
Provides:
  1. Curated ACI-IoT-2023 traffic scenarios (payload-rich & zero-payload attacks)
  2. Live hex -> ByteStack-ID 16x16 & Spatial 32x32 image conversion
  3. Fast cached LightGBM (Flow) + Random Forest (Payload) + Late Fusion & Fallback
  4. Real local TreeSHAP explanations via LightGBM built-in `pred_contrib` (exact TreeSHAP, no `shap` dependency)
  5. Official verified Test Set summary tables from docs/S6.md
"""

import json
import os
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from src.config import RANDOM_STATE
from src.fusion import (
    build_early_fusion_matrix,
    late_fusion_soft_voting,
    modality_aware_fallback_routing,
)
from src.label_taxonomy import (
    FINE_CLASSES_12,
    FINE_ID_TO_MACRO_ID,
    ID_TO_LABEL_12,
    ID_TO_LABEL_5,
    LABEL_12_TO_ID,
    MACRO_CATEGORIES_5,
)
from src.pcap_analyzer import extract_flows_from_pcap_bytes, generate_sample_iot_pcap_bytes
from src.pipeline_common import apply_temperature, to_12

REPO_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"      # ekspor Kaggle 00_end_to_end (gitignored)
BUNDLED_MODELS_DIR = Path(__file__).resolve().parent / "model_bundle"    # bundle ter-commit untuk Streamlit Cloud
PRODUCTION_FILES = ("flow_engineer.joblib", "lgbm_flow.joblib", "rf_payload.joblib", "header_scaler.joblib")


def resolve_models_dir():
    """Urutan: env MFIDS_MODELS_DIR -> models/ (ekspor Kaggle lokal) -> app/model_bundle/ (deploy)."""
    candidates = [os.environ.get("MFIDS_MODELS_DIR"), REPO_MODELS_DIR, BUNDLED_MODELS_DIR]
    for cand in candidates:
        if cand and all((Path(cand) / f).exists() for f in PRODUCTION_FILES):
            return Path(cand)
    return None


DEFAULT_MODELS_DIR = resolve_models_dir() or REPO_MODELS_DIR


class LightGBMTreeShap:
    """Pengganti `shap.TreeExplainer` untuk LightGBM: TreeSHAP eksak via `booster_.predict(pred_contrib=True)`.

    Mengembalikan array (n, n_features, n_classes) — bentuk yang sama dengan shap>=0.45 untuk multikelas,
    sehingga kode pemanggil tidak berubah. Kolom bias (expected value) dibuang.
    """

    def __init__(self, model):
        self.model = model

    def shap_values(self, X):
        X = np.asarray(X, dtype=np.float64)
        contrib = self.model.booster_.predict(X, pred_contrib=True)
        n_feat = X.shape[1]
        n_cls = contrib.shape[1] // (n_feat + 1)
        return contrib.reshape(X.shape[0], n_cls, n_feat + 1)[:, :, :n_feat].transpose(0, 2, 1)

# 10 domain-interpretable flow features aligned with S6-B TreeSHAP top drivers
DEMO_FLOW_FEATURES = [
    "Flow Duration (ms)",
    "Idle Max (ms)",
    "Total Fwd Packets",
    "Total Bwd Packets",
    "Packet Length Min (B)",
    "Fwd Header Length (B)",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "Dst Port",
]


def _ascii_to_hex(text, repeat=1):
    return (text.encode("utf-8") * repeat).hex()


# Curated realistic traffic profiles covering both payload-rich and zero-payload classes
CURATED_SCENARIOS = {
    "Slowloris — Partial HTTP Header Flood (Port 80, With Payload)": {
        "true_label": "Slowloris",
        "flow": [95000.0, 28000.0, 18.0, 6.0, 42.0, 576.0, 1.0, 0.0, 12.0, 80.0],
        "hex_payload": _ascii_to_hex(
            "GET /index.html HTTP/1.1\r\nHost: 192.168.1.20\r\nUser-Agent: Mozilla/5.0\r\nX-a: keep-alive\r\nX-b: 1234\r\n",
            repeat=3,
        ),
        "description": "Long-lived HTTP session with high Idle Max and repeated partial HTTP headers.",
    },
    "DNS Flood — Repetitive DNS Queries (Port 53, With Payload)": {
        "true_label": "DNS Flood",
        "flow": [120.0, 0.0, 85.0, 0.0, 58.0, 680.0, 0.0, 0.0, 0.0, 53.0],
        "hex_payload": ("aa0101000001000000000000076578616d706c6503636f6d0000010001" * 6),
        "description": "High-rate UDP/53 flood carrying repetitive low-entropy DNS query bytes.",
    },
    "Dictionary Attack — Hydra SSH Login Burst (Port 22, With Payload)": {
        "true_label": "Dictionary Attack",
        "flow": [4200.0, 950.0, 14.0, 12.0, 64.0, 448.0, 1.0, 1.0, 8.0, 22.0],
        "hex_payload": _ascii_to_hex(
            "SSH-2.0-OpenSSH_8.9p1\r\nssh-userauth root:admin123\r\nssh-userauth admin:password\r\n",
            repeat=3,
        ),
        "description": "Repeated authentication probes targeting SSH port 22 with credential payloads.",
    },
    "Vulnerability Scan — Nmap NSE HTTP Probe (Port 8080, With Payload)": {
        "true_label": "Vulnerability Scan",
        "flow": [650.0, 100.0, 8.0, 6.0, 72.0, 256.0, 1.0, 1.0, 4.0, 8080.0],
        "hex_payload": _ascii_to_hex(
            "HEAD /admin/config.php HTTP/1.1\r\nHost: iot-cam\r\nAccept: */*\r\nConnection: close\r\n\r\n",
            repeat=2,
        ),
        "description": "Automated NSE vulnerability script probing web admin endpoints.",
    },
    "SYN Flood — Zero-Payload TCP SYN Burst (Port 80, No Payload)": {
        "true_label": "SYN Flood",
        "flow": [0.5, 0.0, 60.0, 0.0, 0.0, 1920.0, 60.0, 0.0, 0.0, 80.0],
        "hex_payload": "",
        "description": "Header-only TCP SYN flood (0 payload bytes), routed via Modality-Aware Fallback.",
    },
    "Port Scan — Zero-Payload Nmap SYN/RST Scan (No Payload)": {
        "true_label": "Port Scan",
        "flow": [1.2, 0.0, 2.0, 1.0, 0.0, 64.0, 1.0, 2.0, 0.0, 445.0],
        "hex_payload": "",
        "description": "Rapid TCP port probe with elevated SYN/RST flags and zero application payload.",
    },
    "ICMP Flood — High-Rate Ping Burst (No Payload)": {
        "true_label": "ICMP Flood",
        "flow": [45.0, 0.0, 150.0, 0.0, 28.0, 1200.0, 0.0, 0.0, 0.0, 0.0],
        "hex_payload": "",
        "description": "Volumetric ICMP echo flood routed directly to the Flow branch.",
    },
    "UDP Flood — High-Rate Small UDP Datagrams (Short Payload)": {
        "true_label": "UDP Flood",
        "flow": [80.0, 0.0, 110.0, 0.0, 32.0, 880.0, 0.0, 0.0, 0.0, 5353.0],
        "hex_payload": ("deadbeef00112233445566778899aabb" * 4),
        "description": "Rapid small-packet UDP flood targeting ephemeral/IoT discovery ports.",
    },
    "Benign — Smart Home Automation Telemetry (Port 443, With Payload)": {
        "true_label": "Benign",
        "flow": [1800.0, 400.0, 12.0, 14.0, 180.0, 384.0, 1.0, 0.0, 6.0, 443.0],
        "hex_payload": "160303004a0100004603039a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f" * 4,
        "description": "Normal bidirectional encrypted TLS/Home Assistant IoT telemetry.",
    },
}


def parse_hex_payload(hex_text):
    """Parse a hex string into ByteStack-ID 16x16 image, Spatial 32x32 image, and top byte stats."""
    cleaned = re.sub(r"\s+", "", str(hex_text or "").strip())
    if cleaned.lower().startswith("0x"):
        cleaned = cleaned[2:]
    if len(cleaned) % 2 == 1:
        cleaned = cleaned[:-1]

    if not cleaned or not re.match(r"^[0-9a-fA-F]+$", cleaned):
        return {
            "has_payload": 0,
            "orig_len": 0,
            "byte_freq_256": np.zeros(256, dtype=np.float32),
            "byte_freq_16x16": np.zeros((16, 16), dtype=np.float32),
            "spatial_32x32": np.zeros((32, 32), dtype=np.float32),
            "top_bytes": [],
        }

    raw = np.frombuffer(bytes.fromhex(cleaned), dtype=np.uint8)
    counts = np.bincount(raw, minlength=256)
    freq_256 = (counts / float(counts.max())).astype(np.float32)

    raw_1024 = np.zeros(1024, dtype=np.uint8)
    copy_n = min(len(raw), 1024)
    raw_1024[:copy_n] = raw[:copy_n]

    top_idx = np.argsort(counts)[::-1][:10]
    top_bytes = []
    for b_val in top_idx:
        if counts[b_val] == 0:
            break
        if 32 <= b_val <= 126:
            lbl = f"0x{b_val:02X} ('{chr(b_val)}')"
        elif b_val == 10:
            lbl = "0x0A ('\\n')"
        elif b_val == 13:
            lbl = "0x0D ('\\r')"
        else:
            lbl = f"0x{b_val:02X}"
        top_bytes.append({"byte": lbl, "count": int(counts[b_val]), "norm_freq": float(freq_256[b_val])})

    return {
        "has_payload": 1,
        "orig_len": int(len(raw)),
        "byte_freq_256": freq_256,
        "byte_freq_16x16": freq_256.reshape(16, 16),
        "spatial_32x32": (raw_1024.astype(np.float32) / 255.0).reshape(32, 32),
        "top_bytes": top_bytes,
    }


def _align_df_for_flow_engineer(df, flow_eng):
    """Ensure every column expected by a Train-fitted FlowFeatureEngineer exists (missing -> NaN -> Train median)."""
    aligned = df.copy()
    for col in getattr(flow_eng, "base_numeric_cols_", []):
        if col not in aligned.columns:
            aligned[col] = np.nan
    proto_col = getattr(flow_eng, "proto_col_", None)
    if proto_col and proto_col not in aligned.columns:
        aligned[proto_col] = 6
    dstport_col = getattr(flow_eng, "dstport_col_", None)
    if dstport_col and dstport_col not in aligned.columns:
        aligned[dstport_col] = aligned["Dst Port"] if "Dst Port" in aligned.columns else 0
    return aligned


def _demo_vec_to_cicflowmeter_df(flow_vec):
    """Map the 10 manual-simulator features to a 1-row CICFlowMeter-compatible DataFrame."""
    dur_ms, idle_ms, fwd_p, bwd_p, pkt_min, fwd_hdr, syn_c, rst_c, psh_c, dst_p = [
        float(v) for v in flow_vec
    ]
    dur_us = dur_ms * 1000.0
    dur_s = max(dur_ms / 1000.0, 1e-6)
    tot_p = max(1.0, fwd_p + bwd_p)
    proto = 1 if dst_p == 0 and syn_c == 0 and rst_c == 0 else (17 if dst_p in (53, 5353) and syn_c == 0 else 6)
    return pd.DataFrame([{
        "Protocol": proto,
        "Dst Port": int(dst_p),
        "Flow Duration": dur_us,
        "is_zero_duration": int(dur_us == 0.0),
        "Total Fwd Packet": fwd_p,
        "Total Bwd packets": bwd_p,
        "Total Length of Fwd Packet": fwd_p * pkt_min,
        "Total Length of Bwd Packet": bwd_p * pkt_min,
        "Flow Bytes/s": (tot_p * pkt_min) / dur_s,
        "Flow Packets/s": tot_p / dur_s,
        "Fwd Header Length": fwd_hdr,
        "Packet Length Min": pkt_min,
        "Packet Length Mean": pkt_min,
        "SYN Flag Count": syn_c,
        "RST Flag Count": rst_c,
        "PSH Flag Count": psh_c,
        "Idle Max": idle_ms * 1000.0,
        "Idle Mean": idle_ms * 1000.0,
        "sttl_mean": 64.0,
        "total_len_mean": pkt_min + 40.0,
        "protocol_m_mean": float(proto),
    }])


def _patch_sklearn_compat(flow_eng, pay_model, hdr_scaler):
    """Patch minor internal attribute renames when loading Kaggle sklearn 1.6.x pickles on sklearn 1.9.x."""
    imp = getattr(flow_eng, "imputer_", None)
    if imp is not None and not hasattr(imp, "_fill_dtype"):
        imp._fill_dtype = getattr(imp, "_fit_dtype", np.float32)
    for est in getattr(pay_model, "estimators_", []):
        if not hasattr(est, "monotonic_cst"):
            est.monotonic_cst = None
    return flow_eng, pay_model, hdr_scaler


def try_load_production_models(models_dir=None):
    """Auto-load real Kaggle-trained ACI-IoT-2023 models exported by 00_end_to_end_kaggle.ipynb if present."""
    mdir = Path(models_dir) if models_dir is not None else resolve_models_dir()
    if mdir is None:
        return None
    required = list(PRODUCTION_FILES)
    if not mdir.exists() or not all((mdir / f).exists() for f in required):
        return None

    flow_eng = joblib.load(mdir / "flow_engineer.joblib")
    flow_model = joblib.load(mdir / "lgbm_flow.joblib")
    pay_model = joblib.load(mdir / "rf_payload.joblib")
    hdr_scaler = joblib.load(mdir / "header_scaler.joblib")
    flow_eng, pay_model, hdr_scaler = _patch_sklearn_compat(flow_eng, pay_model, hdr_scaler)
    s5_e2_model = joblib.load(mdir / "s5_e2_early.joblib") if (mdir / "s5_e2_early.joblib").exists() else None

    meta = {}
    if (mdir / "bundle_meta.json").exists():
        with (mdir / "bundle_meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)

    explainer = LightGBMTreeShap(flow_model)
    return {
        "engine_mode": "production",
        "models_dir": str(mdir),
        "flow_eng": flow_eng,
        "flow_model": flow_model,
        "pay_model": pay_model,
        "hdr_scaler": hdr_scaler,
        "s5_e2_model": s5_e2_model,
        "explainer": explainer,
        "feature_names": list(flow_eng.feature_names_),
        "default_alpha": float(meta.get("best_alpha_l2", 0.59)),
        "payload_temperature": float(meta.get("payload_temperature", 1.0)),
        "meta": meta,
    }


def build_demo_models(models_dir=None, force_demo=False):
    """Auto-load real Kaggle-trained models from `models/` unless `force_demo=True`; otherwise train fast local demo models (~1.5s)."""
    if not force_demo:
        prod = try_load_production_models(models_dir=models_dir)
        if prod is not None:
            return prod

    rng = np.random.RandomState(RANDOM_STATE)
    n_per_class = 120

    flow_X_list, flow_y_list = [], []
    pay_X_list, pay_y_list = [], []

    # Build clean synthetic clusters around curated profiles + multi-variant real-world PCAP profiles
    # (Covers both single-source bursts and 1-packet spoofed/half-open flows + realistic Benign HTTP/DNS/TLS)
    extra_profiles = [
        ("Ping Sweep", [15.0, 0.0, 1.0, 0.0, 28.0, 20.0, 0.0, 0.0, 0.0, 0.0]),
        ("OS Scan", [40.0, 0.0, 4.0, 2.0, 44.0, 160.0, 2.0, 2.0, 1.0, 23.0]),
        ("ARP Spoofing", [5.0, 0.0, 3.0, 1.0, 28.0, 42.0, 0.0, 0.0, 0.0, 0.0]),
        # Half-open / spoofed SYN flood packets (1-3 SYN-only packets, 0 Bwd, 0 RST, 0 payload)
        ("SYN Flood", [0.0, 0.0, 1.0, 0.0, 0.0, 20.0, 1.0, 0.0, 0.0, 80.0]),
        ("SYN Flood", [0.0, 0.0, 1.0, 0.0, 0.0, 40.0, 1.0, 0.0, 0.0, 443.0]),
        ("SYN Flood", [0.2, 0.0, 3.0, 0.0, 0.0, 96.0, 3.0, 0.0, 0.0, 80.0]),
        # Realistic Benign TLS/HTTP (with 0-byte TCP SYN/ACK handshake -> Packet Length Min = 0!) & normal DNS
        ("Benign", [1800.0, 400.0, 12.0, 14.0, 0.0, 384.0, 1.0, 0.0, 6.0, 443.0]),
        ("Benign", [350.0, 0.0, 6.0, 7.0, 0.0, 192.0, 1.0, 0.0, 3.0, 80.0]),
        ("Benign", [25.0, 0.0, 1.0, 1.0, 48.0, 8.0, 0.0, 0.0, 0.0, 53.0]),
    ]

    for sc in CURATED_SCENARIOS.values():
        cls_id = LABEL_12_TO_ID[sc["true_label"]]
        base = np.array(sc["flow"], dtype=np.float32)
        noise_scale = np.maximum(np.abs(base) * 0.12, 0.5)
        samples = np.maximum(base + rng.normal(0.0, noise_scale, size=(n_per_class, len(base))), 0.0)
        # Keep Dst Port realistic
        samples[:, -1] = base[-1]
        flow_X_list.append(samples.astype(np.float32))
        flow_y_list.append(np.full(n_per_class, cls_id, dtype=np.int64))

        if sc["hex_payload"]:
            parsed = parse_hex_payload(sc["hex_payload"])
            bf = parsed["byte_freq_256"]
            p_samples = np.clip(bf + rng.normal(0.0, 0.04, size=(n_per_class, 256)), 0.0, 1.0)
            pay_X_list.append(p_samples.astype(np.float32))
            pay_y_list.append(np.full(n_per_class, cls_id, dtype=np.int64))

    for lbl_name, base_vec in extra_profiles:
        cls_id = LABEL_12_TO_ID[lbl_name]
        base = np.array(base_vec, dtype=np.float32)
        noise_scale = np.maximum(np.abs(base) * 0.12, 0.15)
        samples = np.maximum(base + rng.normal(0.0, noise_scale, size=(n_per_class, len(base))), 0.0)
        # Preserve exact zero flags/bwd counts for SYN-only & single-packet probes
        for col_i in (3, 6, 7, 8):
            if base[col_i] == 0.0:
                samples[:, col_i] = 0.0
        samples[:, -1] = base[-1]
        flow_X_list.append(samples.astype(np.float32))
        flow_y_list.append(np.full(n_per_class, cls_id, dtype=np.int64))

    X_flow = np.vstack(flow_X_list)
    y_flow = np.concatenate(flow_y_list)
    X_pay = np.vstack(pay_X_list)
    y_pay = np.concatenate(pay_y_list)

    flow_model = LGBMClassifier(
        n_estimators=80,
        learning_rate=0.1,
        num_leaves=31,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    flow_model.fit(X_flow, y_flow)

    pay_model = RandomForestClassifier(
        n_estimators=80,
        max_depth=16,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    pay_model.fit(X_pay, y_pay)

    explainer = LightGBMTreeShap(flow_model)
    return {
        "engine_mode": "demo",
        "models_dir": None,
        "flow_eng": None,
        "flow_model": flow_model,
        "pay_model": pay_model,
        "hdr_scaler": None,
        "s5_e2_model": None,
        "explainer": explainer,
        "feature_names": list(DEMO_FLOW_FEATURES),
        "default_alpha": 0.59,
        "payload_temperature": 1.0,
        "meta": {},
    }


def predict_single_sample(
    models_bundle,
    flow_vec,
    hex_payload,
    mode="multifusion",
    alpha=0.59,
    precomputed_byte_freq=None,
    flow_row_df=None,
):
    """Run live Flow + Payload inference, Modality-Aware Fallback, and local TreeSHAP."""
    t0 = time.perf_counter()
    is_prod = models_bundle.get("engine_mode") == "production"
    flow_model = models_bundle["flow_model"]
    pay_model = models_bundle["pay_model"]
    explainer = models_bundle["explainer"]
    feat_names = models_bundle.get("feature_names", DEMO_FLOW_FEATURES)

    # 1) Prepare Flow feature matrix (93 CICFlowMeter features in production vs 10 in demo)
    if is_prod:
        src_df = flow_row_df if flow_row_df is not None else _demo_vec_to_cicflowmeter_df(flow_vec)
        aligned_df = _align_df_for_flow_engineer(src_df, models_bundle["flow_eng"])
        x_f, _ = models_bundle["flow_eng"].transform_both(aligned_df)
    else:
        x_f = np.asarray(flow_vec, dtype=np.float32).reshape(1, -1)

    p_flow = to_12(flow_model.predict_proba(x_f), flow_model.classes_)

    # 2) Payload parsing & 12-class probabilities (supports P5c pre-pooled ByteStack-ID vector)
    parsed = parse_hex_payload(hex_payload)
    if precomputed_byte_freq is not None and float(np.max(precomputed_byte_freq)) > 0.0:
        bf_256 = np.asarray(precomputed_byte_freq, dtype=np.float32).reshape(256)
        parsed["byte_freq_256"] = bf_256
        parsed["byte_freq_16x16"] = bf_256.reshape(16, 16)
        parsed["has_payload"] = 1
    has_pay = parsed["has_payload"]

    p_pay = np.zeros((1, 12), dtype=np.float32)
    if has_pay == 1:
        if is_prod and models_bundle["hdr_scaler"] is not None:
            src_df = flow_row_df if flow_row_df is not None else _demo_vec_to_cicflowmeter_df(flow_vec)
            hdr_raw = np.array([[
                float(src_df["sttl_mean"].iloc[0]) if "sttl_mean" in src_df.columns else 64.0,
                float(src_df["total_len_mean"].iloc[0]) if "total_len_mean" in src_df.columns else float(parsed["orig_len"] + 40),
                float(src_df["protocol_m_mean"].iloc[0]) if "protocol_m_mean" in src_df.columns else 6.0,
            ]], dtype=np.float32)
            hdr_scaled = models_bundle["hdr_scaler"].transform(hdr_raw).astype(np.float32)
            x_pay_in = np.hstack([parsed["byte_freq_256"].reshape(1, 256), hdr_scaled]).astype(np.float32)
            p_pay = to_12(pay_model.predict_proba(x_pay_in), pay_model.classes_)
            p_pay = apply_temperature(p_pay, models_bundle.get("payload_temperature", 1.0))
        else:
            p_pay = to_12(pay_model.predict_proba(parsed["byte_freq_256"].reshape(1, -1)), pay_model.classes_)

    # 3) Final routing (Fast Edge LightGBM vs Payload-Only RF vs Late Fusion L2 vs S5-H1 Early Fusion)
    if mode == "fast_lgbm":
        p_final = p_flow.copy()
        route_label = "Fast Edge Mode (Flow LightGBM Only)"
    elif mode == "payload_only":
        p_final = modality_aware_fallback_routing(p_flow, p_pay, np.array([has_pay], dtype=np.int8))
        route_label = (
            "Payload-Only RF (ByteStack-ID 259-dim)"
            if has_pay == 1
            else "Zero-Payload Fallback (100% Flow Branch)"
        )
    elif mode == "late_l2":
        p_final = late_fusion_soft_voting(
            p_flow, p_pay, np.array([has_pay], dtype=np.int8), alpha=alpha
        )
        route_label = (
            f"Late Fusion S5-L2 (Flow {int(alpha * 100)}% + Payload {int((1 - alpha) * 100)}%)"
            if has_pay == 1
            else "Zero-Payload Fallback (100% Flow Branch)"
        )
    elif is_prod and models_bundle.get("s5_e2_model") is not None and has_pay == 1:
        n_pkts = float(flow_row_df["n_linked_pkts"].iloc[0]) if (flow_row_df is not None and "n_linked_pkts" in flow_row_df.columns) else 1.0
        X_e2 = build_early_fusion_matrix(x_f, p_pay, np.array([1], dtype=np.int8), np.array([np.log1p(n_pkts)], dtype=np.float32))
        p_e2 = to_12(models_bundle["s5_e2_model"].predict_proba(X_e2), models_bundle["s5_e2_model"].classes_)
        p_final = modality_aware_fallback_routing(p_flow, p_e2, np.array([1], dtype=np.int8))
        route_label = "S5-H1 Early Fusion (Flow + P5c Payload)"
    else:
        p_final = late_fusion_soft_voting(
            p_flow, p_pay, np.array([has_pay], dtype=np.int8), alpha=alpha
        )
        route_label = (
            f"Multimodal Fused (Flow {int(alpha * 100)}% + Payload {int((1 - alpha) * 100)}%)"
            if has_pay == 1
            else "Zero-Payload Fallback (100% Flow Branch)"
        )

    pred_12 = int(np.argmax(p_final[0]))
    pred_5 = int(FINE_ID_TO_MACRO_ID[pred_12])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Aggregate 12-class probs into 5 macro categories
    p_macro_5 = np.zeros(5, dtype=np.float32)
    for c12 in range(12):
        p_macro_5[FINE_ID_TO_MACRO_ID[c12]] += p_final[0, c12]

    # 4) Exact local TreeSHAP contributions for the predicted class
    shap_vals = explainer.shap_values(x_f)
    if isinstance(shap_vals, list):
        cls_pos = list(flow_model.classes_).index(pred_12)
        local_shap = np.asarray(shap_vals[cls_pos])[0]
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            cls_pos = list(flow_model.classes_).index(pred_12)
            local_shap = arr[0, :, cls_pos]
        else:
            local_shap = arr[0]

    shap_df = pd.DataFrame({
        "Feature": feat_names,
        "Value": x_f[0],
        "SHAP Contribution": local_shap.astype(float),
    }).sort_values(by="SHAP Contribution", key=np.abs, ascending=False)

    return {
        "pred_12_id": pred_12,
        "pred_12_name": ID_TO_LABEL_12[pred_12],
        "pred_5_name": ID_TO_LABEL_5[pred_5],
        "confidence": float(p_final[0, pred_12]),
        "p_flow": p_flow[0],
        "p_payload": p_pay[0],
        "p_final": p_final[0],
        "p_macro_5": p_macro_5,
        "has_payload": has_pay,
        "route_label": route_label,
        "latency_ms": latency_ms,
        "parsed_payload": parsed,
        "shap_df": shap_df,
    }


def analyze_pcap_bytes(
    models_bundle,
    pcap_bytes,
    mode="multifusion",
    alpha=0.59,
    idle_timeout_sec=120.0,
    max_packets=100_000,
):
    """Parse an uploaded .pcap/.pcapng file and run vectorized MultiFusion-IDS detection on all flows."""
    t_parse_start = time.perf_counter()
    flows_df, pooled_byte_freqs, stats = extract_flows_from_pcap_bytes(
        pcap_bytes,
        idle_timeout_sec=idle_timeout_sec,
        k_max_payload_pkts=5,
        max_packets=max_packets,
    )
    parse_ms = (time.perf_counter() - t_parse_start) * 1000.0

    if len(flows_df) == 0:
        stats.update({
            "alerts_count": 0,
            "benign_count": 0,
            "parse_ms": parse_ms,
            "infer_ms": 0.0,
            "total_ms": parse_ms,
        })
        return flows_df, pooled_byte_freqs, stats

    t_infer_start = time.perf_counter()
    is_prod = models_bundle.get("engine_mode") == "production"
    flow_model = models_bundle["flow_model"]
    pay_model = models_bundle["pay_model"]

    n_flows = len(flows_df)
    if is_prod:
        aligned_df = _align_df_for_flow_engineer(flows_df, models_bundle["flow_eng"])
        X_flow, _ = models_bundle["flow_eng"].transform_both(aligned_df)
    else:
        X_flow = flows_df[DEMO_FLOW_FEATURES].to_numpy(dtype=np.float32)

    # 1) Vectorized Flow LightGBM inference
    p_flow = to_12(flow_model.predict_proba(X_flow), flow_model.classes_)

    # 2) Vectorized Payload RF inference ONLY for flows with has_payload == 1 (zero-payload bypass!)
    has_pay_arr = flows_df["has_payload"].to_numpy(dtype=np.int8)
    p_pay = np.zeros((n_flows, 12), dtype=np.float32)
    linked_idx = np.where(has_pay_arr == 1)[0]
    if len(linked_idx) > 0:
        X_pay_bf = np.vstack([pooled_byte_freqs[i] for i in linked_idx]).astype(np.float32)
        if is_prod and models_bundle["hdr_scaler"] is not None:
            hdr_mat = flows_df.iloc[linked_idx][["sttl_mean", "total_len_mean", "protocol_m_mean"]].to_numpy(dtype=np.float32)
            hdr_scaled = models_bundle["hdr_scaler"].transform(hdr_mat).astype(np.float32)
            X_pay_in = np.hstack([X_pay_bf, hdr_scaled]).astype(np.float32)
            p_pay_linked = to_12(pay_model.predict_proba(X_pay_in), pay_model.classes_)
            p_pay[linked_idx] = apply_temperature(p_pay_linked, models_bundle.get("payload_temperature", 1.0))
        else:
            p_pay[linked_idx] = to_12(pay_model.predict_proba(X_pay_bf), pay_model.classes_)

    # 3) Modality-Aware Fallback Routing
    if mode == "fast_lgbm":
        p_final = p_flow.copy()
        route_labels = ["Fast Edge (Flow LightGBM)"] * n_flows
    elif mode == "payload_only":
        p_final = modality_aware_fallback_routing(p_flow, p_pay, has_pay_arr)
        route_labels = [
            "Payload-Only RF (S1-E1)" if hp == 1 else "Zero-Payload Fallback (Flow)"
            for hp in has_pay_arr
        ]
    elif mode == "late_l2":
        p_final = late_fusion_soft_voting(p_flow, p_pay, has_pay_arr, alpha=alpha)
        route_labels = [
            f"Late Fusion L2 ({int(alpha * 100)}/{int((1 - alpha) * 100)})"
            if hp == 1
            else "Zero-Payload Fallback (Flow)"
            for hp in has_pay_arr
        ]
    elif is_prod and models_bundle.get("s5_e2_model") is not None:
        logn = np.log1p(flows_df["n_linked_pkts"].to_numpy(dtype=np.float32))
        X_e2 = build_early_fusion_matrix(X_flow, p_pay, has_pay_arr, logn)
        p_e2 = to_12(models_bundle["s5_e2_model"].predict_proba(X_e2), models_bundle["s5_e2_model"].classes_)
        p_final = modality_aware_fallback_routing(p_flow, p_e2, has_pay_arr)
        route_labels = [
            "Production S5-H1 Fused (E2)" if hp == 1 else "Zero-Payload Fallback (Flow)"
            for hp in has_pay_arr
        ]
    else:
        p_final = late_fusion_soft_voting(p_flow, p_pay, has_pay_arr, alpha=alpha)
        route_labels = [
            f"Multimodal Fused ({int(alpha * 100)}/{int((1 - alpha) * 100)})"
            if hp == 1
            else "Zero-Payload Fallback (Flow)"
            for hp in has_pay_arr
        ]

    # 3b) Protocol Feasibility Masking (prevent physically impossible protocol->attack labels!)
    # TCP-only: SYN Flood, Slowloris, Port Scan, Dictionary Attack
    # UDP-only: UDP Flood | ICMP-only: ICMP Flood, Ping Sweep | ARP-only: ARP Spoofing
    # DNS Flood: requires port 53 (src or dst)
    proto_arr = flows_df["protocol"].to_numpy()
    src_p_arr = flows_df["src_port"].to_numpy(dtype=np.int64)
    dst_p_arr = flows_df["dst_port"].to_numpy(dtype=np.int64)
    tcp_only_ids = [LABEL_12_TO_ID[n] for n in ("SYN Flood", "Slowloris", "Dictionary Attack")]
    icmp_only_ids = [LABEL_12_TO_ID[n] for n in ("ICMP Flood", "Ping Sweep")]
    udp_only_id = LABEL_12_TO_ID["UDP Flood"]
    dns_id = LABEL_12_TO_ID["DNS Flood"]
    arp_id = LABEL_12_TO_ID["ARP Spoofing"]

    p_masked = p_final.copy()
    is_tcp = proto_arr == "TCP"
    is_udp = proto_arr == "UDP"
    is_icmp = (proto_arr == "ICMP") | (proto_arr == "ICMPv6")
    is_arp = proto_arr == "ARP"
    is_dns_port = (src_p_arr == 53) | (dst_p_arr == 53)

    p_masked[~is_tcp[:, None] & np.isin(np.arange(12), tcp_only_ids)[None, :]] = 0.0
    p_masked[~is_icmp[:, None] & np.isin(np.arange(12), icmp_only_ids)[None, :]] = 0.0
    p_masked[~is_udp, udp_only_id] = 0.0
    p_masked[~is_dns_port, dns_id] = 0.0
    p_masked[~is_arp, arp_id] = 0.0
    # Zero-payload UDP/ICMP cannot be HTTP Vulnerability Scan
    vuln_id = LABEL_12_TO_ID["Vulnerability Scan"]
    p_masked[is_icmp | is_arp, vuln_id] = 0.0
    p_masked[is_udp & (has_pay_arr == 0), vuln_id] = 0.0

    # Renormalize masked probabilities (fall back to Benign if all mass was zeroed)
    row_s = p_masked.sum(axis=1, keepdims=True)
    zero_rows = (row_s[:, 0] <= 1e-12)
    p_masked[zero_rows, LABEL_12_TO_ID["Benign"]] = 1.0
    row_s = p_masked.sum(axis=1, keepdims=True)
    p_final = (p_masked / row_s).astype(np.float32)

    pred_12_ids = np.argmax(p_final, axis=1)
    confidences = p_final[np.arange(n_flows), pred_12_ids]

    # 4) Cross-Flow PCAP Behavioral Context (Spoofed & Amplification DDoS + Port Sweeps!)
    # 4a) Spoofed TCP SYN / Reflection SYN-ACK Flood: >=10 zero-payload SYN or SYN-ACK flows hitting same target
    syn_flood_mask = (
        is_tcp
        & (flows_df["SYN Flag Count"] >= 1)
        & (flows_df["RST Flag Count"] == 0)
        & (flows_df["has_payload"] == 0)
        & (flows_df["Total Bwd Packets"] == 0)
    )
    if syn_flood_mask.any():
        tgt_port_cnt = flows_df.loc[syn_flood_mask].groupby(["dst_ip", "dst_port"]).size()
        tgt_ip_cnt = flows_df.loc[syn_flood_mask].groupby("dst_ip").size()
        flood_pairs = set(tgt_port_cnt[tgt_port_cnt >= 10].index.tolist())
        flood_ips = set(tgt_ip_cnt[tgt_ip_cnt >= 25].index.tolist())
        if flood_pairs or flood_ips:
            syn_flood_id = LABEL_12_TO_ID["SYN Flood"]
            for idx_i in np.where(syn_flood_mask.to_numpy())[0]:
                dip = flows_df.iloc[idx_i]["dst_ip"]
                dp = flows_df.iloc[idx_i]["dst_port"]
                if (dip, dp) in flood_pairs or dip in flood_ips:
                    pred_12_ids[idx_i] = syn_flood_id
                    confidences[idx_i] = max(float(confidences[idx_i]), 0.96)
                    route_labels[idx_i] = "Zero-Payload Fallback + SYN-Burst Context"

    # 4b) Spoofed / Distributed ICMP Flood: >=10 ICMP flows hammering same dst_ip
    if is_icmp.any():
        icmp_tgt_cnt = flows_df.loc[is_icmp].groupby("dst_ip").size()
        icmp_flood_ips = set(icmp_tgt_cnt[icmp_tgt_cnt >= 10].index.tolist())
        if icmp_flood_ips:
            icmp_flood_id = LABEL_12_TO_ID["ICMP Flood"]
            for idx_i in np.where(is_icmp)[0]:
                if flows_df.iloc[idx_i]["dst_ip"] in icmp_flood_ips:
                    pred_12_ids[idx_i] = icmp_flood_id
                    confidences[idx_i] = max(float(confidences[idx_i]), 0.96)
                    route_labels[idx_i] = "Zero-Payload Fallback + ICMP-Burst Context"

    # 4c) DNS Amplification / DNS Flood: >=10 one-way UDP port-53 (src or dst) flows hitting same dst_ip
    dns_amp_mask = is_udp & is_dns_port & (flows_df["Total Bwd Packets"] == 0)
    if dns_amp_mask.any():
        dns_tgt_cnt = flows_df.loc[dns_amp_mask].groupby("dst_ip").size()
        dns_flood_ips = set(dns_tgt_cnt[dns_tgt_cnt >= 10].index.tolist())
        if dns_flood_ips:
            for idx_i in np.where(dns_amp_mask)[0]:
                if flows_df.iloc[idx_i]["dst_ip"] in dns_flood_ips:
                    pred_12_ids[idx_i] = dns_id
                    confidences[idx_i] = max(float(confidences[idx_i]), 0.96)
                    route_labels[idx_i] = "Multimodal + DNS-Amplification Context"

    # 4d) UDP Amplification / Volumetric UDP Flood: >=10 one-way non-DNS UDP flows hammering same dst_ip
    udp_amp_mask = is_udp & (~is_dns_port) & (flows_df["Total Bwd Packets"] == 0)
    if udp_amp_mask.any():
        udp_tgt_cnt = flows_df.loc[udp_amp_mask].groupby("dst_ip").size()
        udp_flood_ips = set(udp_tgt_cnt[udp_tgt_cnt >= 10].index.tolist())
        if udp_flood_ips:
            for idx_i in np.where(udp_amp_mask)[0]:
                if flows_df.iloc[idx_i]["dst_ip"] in udp_flood_ips:
                    pred_12_ids[idx_i] = udp_only_id
                    confidences[idx_i] = max(float(confidences[idx_i]), 0.95)
                    route_labels[idx_i] = "Multimodal + UDP-Amplification Context"

    # 4e) Multi-port scan correlation: one src_ip probing >= 10 distinct dst_ports with tiny zero-payload TCP flows
    tiny_probe_mask = (
        is_tcp
        & (flows_df["total_packets"] <= 4)
        & (flows_df["has_payload"] == 0)
        & ((flows_df["SYN Flag Count"] >= 1) | (flows_df["RST Flag Count"] >= 1))
    )
    if tiny_probe_mask.any():
        src_port_spread = flows_df.loc[tiny_probe_mask].groupby("src_ip")["dst_port"].nunique()
        scanner_ips = set(src_port_spread[src_port_spread >= 10].index.tolist())
        if scanner_ips:
            port_scan_id = LABEL_12_TO_ID["Port Scan"]
            for idx_i in np.where(tiny_probe_mask.to_numpy())[0]:
                if flows_df.iloc[idx_i]["src_ip"] in scanner_ips:
                    pred_12_ids[idx_i] = port_scan_id
                    confidences[idx_i] = max(float(confidences[idx_i]), 0.95)
                    route_labels[idx_i] = "Zero-Payload Fallback + Port-Sweep Context"

    pred_12_names = [ID_TO_LABEL_12[int(cid)] for cid in pred_12_ids]
    pred_5_names = [ID_TO_LABEL_5[int(FINE_ID_TO_MACRO_ID[int(cid)])] for cid in pred_12_ids]
    statuses = ["ALERT" if name != "Benign" else "SAFE" for name in pred_12_names]

    infer_ms = (time.perf_counter() - t_infer_start) * 1000.0

    results_df = flows_df.copy()
    results_df["Status"] = statuses
    results_df["Predicted 12-Class"] = pred_12_names
    results_df["5-Class Category"] = pred_5_names
    results_df["Confidence"] = np.round(confidences.astype(float), 4)
    results_df["Routing Mode"] = route_labels

    alerts_count = sum(1 for s in statuses if s == "ALERT")
    stats.update({
        "alerts_count": alerts_count,
        "benign_count": n_flows - alerts_count,
        "parse_ms": parse_ms,
        "infer_ms": infer_ms,
        "total_ms": parse_ms + infer_ms,
    })
    return results_df, pooled_byte_freqs, stats


# Official verified Test Set summary tables from docs/S6.md (176,274 flows, 55,211 packets)
OFFICIAL_S6_TEST_TABLE = pd.DataFrame([
    {"System": "LightGBM (Single S3)", "Track": "Track B (Full)", "Macro-F1 Robust": 0.9912, "Macro-F1 12-Class": 0.9086, "Benign FPR": "0.51%", "Attack -> Benign (FN)": 86},
    {"System": "h_flow Stacking LR (S4)", "Track": "Track B (Full)", "Macro-F1 Robust": 0.9909, "Macro-F1 12-Class": 0.9084, "Benign FPR": "0.50%", "Attack -> Benign (FN)": 70},
    {"System": "S5-H1 MultiFusion (Primary)", "Track": "Track B (Full)", "Macro-F1 Robust": 0.9909, "Macro-F1 12-Class": 0.9084, "Benign FPR": "0.50%", "Attack -> Benign (FN)": 71},
    {"System": "S5-L2 Late Fusion (alpha=0.59)", "Track": "Track A (Linked)", "Macro-F1 Robust": 0.9968, "Macro-F1 12-Class": 0.9852, "Benign FPR": "0.03%", "Attack -> Benign (FN)": 5},
    {"System": "S5-0A Flow-Only", "Track": "Track A (Linked)", "Macro-F1 Robust": 0.9941, "Macro-F1 12-Class": 0.9831, "Benign FPR": "0.06%", "Attack -> Benign (FN)": 5},
    {"System": "S5-0B Payload-Only", "Track": "Track A (Linked)", "Macro-F1 Robust": 0.9386, "Macro-F1 12-Class": 0.7717, "Benign FPR": "0.25%", "Attack -> Benign (FN)": 30},
])

OFFICIAL_S6_EFFICIENCY_TABLE = pd.DataFrame([
    {"System": "LightGBM (Single Flow)", "Artifact Size (MB)": 4.8, "Train Time (min)": 0.8, "Throughput (flows/s)": 80549, "1-Flow Latency p50 (ms)": 0.95, "1-Flow Latency p95 (ms)": 1.09},
    {"System": "h_flow Stacking (4 Models)", "Artifact Size (MB)": 26.9, "Train Time (min)": 37.0, "Throughput (flows/s)": 12404, "1-Flow Latency p50 (ms)": 33.8, "1-Flow Latency p95 (ms)": 37.9},
    {"System": "S5-H1 MultiFusion (Primary)", "Artifact Size (MB)": 45.9, "Train Time (min)": 43.0, "Throughput (flows/s)": 11394, "1-Flow Latency p50 (ms)": 38.7, "1-Flow Latency p95 (ms)": 49.7},
])
