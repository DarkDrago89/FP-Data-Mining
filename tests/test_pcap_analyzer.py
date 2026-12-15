"""
test_pcap_analyzer.py — Automated Tests for Pure-Python PCAP / PCAPNG Analyzer & Streamlit Engine
=================================================================================================
Run with:
    pytest -v
"""

import ast
import json
import struct
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "app"
for p in (str(REPO_ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from demo_engine import DEMO_FLOW_FEATURES, analyze_pcap_bytes, build_demo_models, predict_single_sample
from src.pcap_analyzer import (
    DLT_EN10MB,
    _TCP_ACK,
    _TCP_SYN,
    _build_eth_ipv4_tcp,
    _build_eth_ipv4_udp,
    extract_flows_from_pcap_bytes,
    generate_sample_iot_pcap_bytes,
    pack_frames_to_pcap,
)


def _pack_pcapng_single_frame(ts_sec: float, frame: bytes, linktype: int = DLT_EN10MB) -> bytes:
    """Build a minimal valid little-endian .pcapng buffer (SHB + IDB + EPB)."""
    # Section Header Block (SHB): type=0x0A0D0D0A, len=28, BOM=0x1A2B3C4D, maj=1, min=0, sec_len=-1
    shb = struct.pack("<IIIHHqI", 0x0A0D0D0A, 28, 0x1A2B3C4D, 1, 0, -1, 28)
    # Interface Description Block (IDB): type=1, len=20, linktype, reserved=0, snaplen=65535
    idb = struct.pack("<IIHHII", 1, 20, linktype, 0, 65535, 20)
    # Enhanced Packet Block (EPB): type=6
    ts_us = int(round(ts_sec * 1_000_000))
    ts_high = (ts_us >> 32) & 0xFFFFFFFF
    ts_low = ts_us & 0xFFFFFFFF
    pad_len = (4 - (len(frame) % 4)) % 4
    body = struct.pack("<IIIII", 0, ts_high, ts_low, len(frame), len(frame)) + frame + (b"\x00" * pad_len)
    epb_len = 12 + len(body)
    epb = struct.pack("<II", 6, epb_len) + body + struct.pack("<I", epb_len)
    return shb + idb + epb


def test_sample_iot_pcap_extraction_and_p5c_pooling():
    pcap_bytes = generate_sample_iot_pcap_bytes()
    flows_df, pooled_bf, stats = extract_flows_from_pcap_bytes(pcap_bytes)

    assert stats["total_flows"] == 10
    assert stats["parsed_packets"] == stats["total_frames"]
    assert stats["skipped_frames"] == 0
    assert stats["linked_flows"] == 6  # Benign TLS, Slowloris, DNS, SSH Dict, Vuln Scan, UDP Flood
    assert stats["zero_payload_flows"] == 4  # SYN Flood, Port Scan, ICMP Flood, ARP Spoofing
    assert len(pooled_bf) == 10
    for col in DEMO_FLOW_FEATURES:
        assert col in flows_df.columns


def test_pcapng_and_vlan_tagged_frame_parsing():
    raw_eth = _build_eth_ipv4_udp("192.168.1.9", "8.8.8.8", 55000, 53, b"dnsquerypayload1234")
    # Insert an 802.1Q VLAN tag (TPID 0x8100, TCI 0x000A) right after MAC addresses
    vlan_eth = raw_eth[:12] + struct.pack("!HH", 0x8100, 10) + raw_eth[12:]
    pcapng_bytes = _pack_pcapng_single_frame(1700000123.5, vlan_eth)

    flows_df, pooled_bf, stats = extract_flows_from_pcap_bytes(pcapng_bytes)
    assert stats["total_flows"] == 1
    assert flows_df.loc[0, "src_ip"] == "192.168.1.9"
    assert flows_df.loc[0, "dst_ip"] == "8.8.8.8"
    assert flows_df.loc[0, "dst_port"] == 53
    assert flows_df.loc[0, "protocol"] == "UDP"
    assert flows_df.loc[0, "has_payload"] == 1
    assert float(pooled_bf[0].max()) == pytest.approx(1.0)


def test_big_endian_classic_pcap_and_idle_timeout_split():
    f1 = _build_eth_ipv4_tcp("10.1.1.1", "10.1.1.2", 12345, 80, _TCP_SYN, b"")
    f2 = _build_eth_ipv4_tcp("10.1.1.2", "10.1.1.1", 80, 12345, _TCP_ACK, b"HTTP/1.1 200 OK")
    # Build big-endian PCAP with 200s gap (> 120s idle timeout -> must split into 2 flows!)
    hdr = struct.pack(">IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, DLT_EN10MB)
    p1 = struct.pack(">IIII", 1700000000, 0, len(f1), len(f1)) + f1
    p2 = struct.pack(">IIII", 1700000200, 0, len(f2), len(f2)) + f2

    flows_df, _bf, stats = extract_flows_from_pcap_bytes(hdr + p1 + p2, idle_timeout_sec=120.0)
    assert stats["total_flows"] == 2
    assert flows_df["has_payload"].tolist() == [0, 1]


def test_invalid_pcap_raises_clear_value_error():
    with pytest.raises(ValueError):
        extract_flows_from_pcap_bytes(b"NOT_A_VALID_PCAP_FILE_HEADER")


def test_end_to_end_pcap_detection_and_fallback(tmp_path):
    # Pass empty tmp_path to explicitly verify the built-in local Demo Mode fallback
    bundle = build_demo_models(models_dir=tmp_path)
    assert bundle["engine_mode"] == "demo"
    pcap_bytes = generate_sample_iot_pcap_bytes()

    results_df, pooled_bf, stats = analyze_pcap_bytes(bundle, pcap_bytes, mode="multifusion", alpha=0.59)
    assert len(results_df) == 10
    assert stats["alerts_count"] >= 8  # 9 attacks + 1 benign in the built-in sample capture
    assert stats["zero_payload_flows"] == 4

    # Verify Zero-Payload Fallback applied cleanly on all zero-payload rows
    zp_rows = results_df[results_df["has_payload"] == 0]
    assert all("Fallback" in r for r in zp_rows["Routing Mode"].tolist())

    # Verify key attacks are accurately recognized from real PCAP features + P5c payload
    detected_set = set(results_df["Predicted 12-Class"].tolist())
    for expected in ("Benign", "Slowloris", "DNS Flood", "SYN Flood", "ICMP Flood", "Port Scan"):
        assert expected in detected_set, f"Expected {expected} in {detected_set}"

    # Verify deep-dive single-flow SHAP inspection works with precomputed P5c ByteStack-ID vector
    row0 = results_df.iloc[0]
    res0 = predict_single_sample(
        bundle,
        flow_vec=[float(row0[c]) for c in DEMO_FLOW_FEATURES],
        hex_payload=row0["hex_payload"],
        precomputed_byte_freq=pooled_bf[0],
    )
    assert res0["pred_12_name"] == row0["Predicted 12-Class"]
    assert len(res0["shap_df"]) == len(DEMO_FLOW_FEATURES)


def test_production_bundle_autoload_and_pcap_inference(tmp_path):
    """Verify Streamlit engine auto-loads Kaggle-exported models from models/ and runs S5-H1 on PCAP."""
    from src.fusion import build_early_fusion_matrix
    from src.pipeline_common import FlowFeatureEngineer

    pcap_bytes = generate_sample_iot_pcap_bytes()
    flows_df, pooled_bf, _ = extract_flows_from_pcap_bytes(pcap_bytes)

    # Fit a real FlowFeatureEngineer + LightGBM + 259-dim RF + S5-E2 bundle on synthetic labels
    flow_eng = FlowFeatureEngineer(include_connection_type=False, dst_port_mode="domain", top_k_ports=5)
    train_df = flows_df.copy()
    flow_eng.fit(train_df)
    X_tree, _ = flow_eng.transform_both(train_df)
    y_dummy = np.arange(len(train_df), dtype=np.int64) % 4

    lgbm = LGBMClassifier(n_estimators=10, num_leaves=7, min_child_samples=2, random_state=42, verbose=-1)
    lgbm.fit(X_tree, y_dummy)

    hdr_scaler = StandardScaler().fit(train_df[["sttl_mean", "total_len_mean", "protocol_m_mean"]].to_numpy(dtype=np.float32))
    X_pay = np.hstack([np.vstack(pooled_bf), hdr_scaler.transform(train_df[["sttl_mean", "total_len_mean", "protocol_m_mean"]].to_numpy(dtype=np.float32))])
    rf_pay = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_pay, y_dummy)

    p_pay_dummy = np.zeros((len(train_df), 12), dtype=np.float32)
    X_e2 = build_early_fusion_matrix(X_tree, p_pay_dummy, train_df["has_payload"].to_numpy(), np.log1p(train_df["n_linked_pkts"].to_numpy()))
    s5_e2 = LGBMClassifier(n_estimators=10, num_leaves=7, min_child_samples=2, random_state=42, verbose=-1).fit(X_e2, y_dummy)

    joblib.dump(flow_eng, tmp_path / "flow_engineer.joblib")
    joblib.dump(lgbm, tmp_path / "lgbm_flow.joblib")
    joblib.dump(rf_pay, tmp_path / "rf_payload.joblib")
    joblib.dump(hdr_scaler, tmp_path / "header_scaler.joblib")
    joblib.dump(s5_e2, tmp_path / "s5_e2_early.joblib")
    (tmp_path / "bundle_meta.json").write_text(json.dumps({"best_alpha_l2": 0.59, "payload_temperature": 0.7}), encoding="utf-8")

    prod_bundle = build_demo_models(models_dir=tmp_path)
    assert prod_bundle["engine_mode"] == "production"
    assert len(prod_bundle["feature_names"]) == X_tree.shape[1]

    res_df, bfs, stats = analyze_pcap_bytes(prod_bundle, pcap_bytes, mode="multifusion")
    assert len(res_df) == 10
    assert any("Production S5-H1" in r for r in res_df["Routing Mode"].tolist())
    assert any("Zero-Payload Fallback" in r for r in res_df["Routing Mode"].tolist())

    # Single-flow drill-down with full CICFlowMeter row + SHAP
    res_single = predict_single_sample(
        prod_bundle,
        flow_vec=[float(res_df.iloc[1][c]) for c in DEMO_FLOW_FEATURES],
        hex_payload=res_df.iloc[1]["hex_payload"],
        precomputed_byte_freq=bfs[1],
        flow_row_df=res_df.iloc[[1]],
    )
    assert len(res_single["shap_df"]) == X_tree.shape[1]


def test_spoofed_syn_flood_and_multi_port_scan_pcap_context(tmp_path):
    """Verify spoofed 1-pkt/IP SYN floods classify as SYN Flood (DoS) and multi-port sweeps as Port Scan (Recon)."""
    t0 = 1700001000.0
    # 1) Spoofed SYN flood (30 unique spoofed src_ips -> same dst 192.168.1.20:80, 1 SYN pkt each)
    syn_frames = [
        (t0 + i * 0.001, _build_eth_ipv4_tcp(f"10.10.0.{i + 1}", "192.168.1.20", 40000 + i, 80, _TCP_SYN, b"", 20))
        for i in range(30)
    ]
    # 2) Vertical Port Scan (1 attacker src_ip -> 15 different dst_ports on 192.168.1.30)
    scan_frames = [
        (t0 + 2.0 + i * 0.005, _build_eth_ipv4_tcp("10.99.99.99", "192.168.1.30", 50000 + i, 20 + i * 10, _TCP_SYN, b"", 20))
        for i in range(15)
    ]
    pcap_bytes = pack_frames_to_pcap(syn_frames + scan_frames)

    # Works in BOTH clean demo mode AND production mode!
    bundle = build_demo_models(models_dir=tmp_path)
    res_df, _, _ = analyze_pcap_bytes(bundle, pcap_bytes, mode="multifusion")

    syn_rows = res_df[res_df["dst_ip"] == "192.168.1.20"]
    scan_rows = res_df[res_df["src_ip"] == "10.99.99.99"]
    assert len(syn_rows) == 30
    assert (syn_rows["Predicted 12-Class"] == "SYN Flood").all()
    assert (syn_rows["5-Class Category"] == "DoS").all()
    assert len(scan_rows) == 15
    assert (scan_rows["Predicted 12-Class"] == "Port Scan").all()
    assert (scan_rows["5-Class Category"] == "Recon").all()


def test_end_to_end_kaggle_notebook_valid_python_syntax():
    """Verify every code cell in notebooks/00_end_to_end_kaggle.ipynb parses cleanly."""
    nb_path = REPO_ROOT / "notebooks" / "00_end_to_end_kaggle.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"00_end_to_end_kaggle_cell_{idx}")
