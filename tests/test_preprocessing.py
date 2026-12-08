"""10 automated preprocessing, cross-modal alignment, and zero-leakage contract tests."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch

from src.config import FORBIDDEN_FLOW_COLUMNS
from src.evaluate import (
    analyze_cross_granularity_errors,
    analyze_multimodal_error_rescue,
    compute_classification_metrics,
)
from src.flow_cleaner import clean_flows, normalize_protocol_value, parse_aci_flow_timestamps
from src.flow_features import apply_s2_imbalance_strategy, FlowFeaturePreprocessor
from src.fusion import (
    IntermediateGatedFusionNet,
    late_fusion_soft_voting,
    modality_aware_fallback_routing,
    MultimodalStackingClassifier,
)
from src.label_taxonomy import LABEL_12_TO_ID
from src.linker import build_canonical_5tuple_series, link_packets_to_flows
from src.models_payload import (
    ByteStackConcatCNN,
    ByteStackIntegratedStacking,
    Payload1DCNN,
    Payload2DCNN,
)
from src.payload_cleaner import clean_payload_dataframe
from src.payload_transforms import aggregate_packets_to_flows, build_payload_representation
from src.splitter import create_unified_splits, save_preprocessed_artifacts


def test_01_column_and_protocol_sanitization(
    synthetic_raw_modalities: Tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify P1.1 & P1' strip hidden spaces in column names and '.0' protocol suffixes."""
    raw_flows, _ = synthetic_raw_modalities
    clean_df, _ = clean_flows(raw_flows)

    assert all(c == c.strip() for c in clean_df.columns)
    assert "Flow Duration" in clean_df.columns
    assert "Label" in clean_df.columns
    assert normalize_protocol_value("6.0") == 6
    assert normalize_protocol_value("17.0") == 17
    assert normalize_protocol_value("TCP") == 6
    assert normalize_protocol_value("icmp") == 1


def test_02_timestamp_disambiguation_edt_to_utc() -> None:
    """Verify P1.2 resolves mixed dd/mm and mm/dd in Oct 30-Nov 3 2023 EDT (UTC-4) in float64."""
    ts_samples = pd.Series(
        [
            "30/10/2023 10:00:00 AM",  # Oct 30 10:00 EDT -> 14:00 UTC
            "10/30/2023 10:00:00 AM",  # Same moment in mm/dd format
            "01/11/2023 09:00:00 AM",  # Nov 1 09:00 EDT (must NOT become Jan 11!)
            "11/01/2023 09:00:00 AM",  # Same moment in mm/dd format
            "2023-01-11 09:00:00",     # Kaggle v7 swapped ISO yyyy-dd-mm -> Nov 1 09:00 EDT
            "03/11/2023 23:30:00.250000",  # Sub-second precision check
        ]
    )
    epochs = parse_aci_flow_timestamps(ts_samples)
    assert epochs.dtype == np.float64
    assert not epochs.isna().any()

    expected_oct30 = pd.Timestamp("2023-10-30 14:00:00", tz="UTC").timestamp()
    expected_nov01 = pd.Timestamp("2023-11-01 13:00:00", tz="UTC").timestamp()
    np.testing.assert_allclose(epochs.iloc[0], expected_oct30, rtol=0, atol=1e-6)
    np.testing.assert_allclose(epochs.iloc[1], expected_oct30, rtol=0, atol=1e-6)
    np.testing.assert_allclose(epochs.iloc[2], expected_nov01, rtol=0, atol=1e-6)
    np.testing.assert_allclose(epochs.iloc[3], expected_nov01, rtol=0, atol=1e-6)
    np.testing.assert_allclose(epochs.iloc[4], expected_nov01, rtol=0, atol=1e-6)
    # Sub-second microsecond precision preserved in float64
    assert abs((epochs.iloc[5] - np.floor(epochs.iloc[5])) - 0.25) < 1e-5


def test_03_inf_handling_constant_drop_and_deferred_imputation(
    synthetic_raw_modalities: Tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify P1.3-P1.5 replace ±Inf/negative overflow with NaN without pre-split imputation."""
    raw_flows, _ = synthetic_raw_modalities
    clean_df, report = clean_flows(raw_flows, conflict_policy="drop")

    assert "Bwd URG Flags" in report["dropped_constant_columns"]
    assert "Bwd URG Flags" not in clean_df.columns
    assert report["n_inf_replaced_with_nan"] > 0
    assert report["n_negative_overflow_replaced_with_nan"] >= 1
    assert report["n_exact_duplicates_dropped"] >= 1
    assert report["n_conflicting_label_rows_detected"] == 2

    # NaN must still exist prior to split (deferred to P5a!)
    assert clean_df["Flow Bytes/s"].isna().sum() > 0
    assert not np.isinf(clean_df["Flow Bytes/s"].to_numpy()).any()
    # Legitimate -1 sentinel on FWD Init Win Bytes must NOT be wiped as negative overflow
    assert (clean_df["FWD Init Win Bytes"] == -1).any()
    assert clean_df["is_zero_duration"].sum() > 0


def test_04_payload_full_histogram_before_truncation() -> None:
    """Verify P1' computes ByteStack-ID 256-bin histogram on FULL MTU bytes BEFORE 1024B cut."""
    # First 1024 bytes are all 0x01; bytes 1024..1399 (376 bytes) are all 0xFE (254)
    # Plus test odd hex nibble trimming, empty drop, invalid hex drop, and exact dedup
    full_bytes = bytes([0x01] * 1024 + [0xFE] * 376)
    df_raw = pd.DataFrame(
        [
            {
                "srcip": "192.168.1.10",
                "sport": "51234.0",
                "dstip": "192.168.1.1",
                "dsport": "53.0",
                "protocol_m": "17.0",
                "sttl": 64,
                "total_len": 1428,
                "payload": full_bytes.hex(),
                "stime": 1698674405.5,
                "label": "DNS Flood",
            },
            # Exact duplicate of row 0
            {
                "srcip": "192.168.1.10",
                "sport": "51234",
                "dstip": "192.168.1.1",
                "dsport": "53",
                "protocol_m": "udp",
                "sttl": 64,
                "total_len": 1428,
                "payload": full_bytes.hex(),
                "stime": 1698674405.5,
                "label": "DNS Flood",
            },
            # Odd hex length ('abcd9' -> trimmed to 'abcd')
            {
                "srcip": "192.168.1.11",
                "sport": "50000",
                "dstip": "192.168.1.1",
                "dsport": "80",
                "protocol_m": "6.0",
                "sttl": 64,
                "total_len": 60,
                "payload": "abcd9",
                "stime": 1698674406.0,
                "label": "Slowloris",
            },
            # Corrupt non-hex payload -> dropped
            {
                "srcip": "192.168.1.12",
                "sport": "50001",
                "dstip": "192.168.1.1",
                "dsport": "80",
                "protocol_m": "6",
                "sttl": 64,
                "total_len": 60,
                "payload": "zzzz_not_hex",
                "stime": 1698674407.0,
                "label": "Benign",
            },
        ]
    )

    meta, raw1024, freq256, rep = clean_payload_dataframe(df_raw, chunksize=2)
    assert len(meta) == 2
    assert rep["n_exact_duplicates_dropped"] == 1
    assert rep["n_odd_nibble_trimmed"] == 1
    assert rep["n_invalid_hex_dropped"] == 1

    dns_row = int(meta.index[meta["label_12"] == "DNS Flood"][0])
    assert meta.loc[dns_row, "payload_orig_len"] == 1400
    # raw1024 only has the first 1024 bytes (all 0x01, zero 0xFE)
    assert raw1024.shape == (2, 1024)
    assert raw1024.dtype == np.uint8
    assert np.all(raw1024[dns_row] == 0x01)
    # Yet freq256 MUST reflect the 376 occurrences of 0xFE beyond byte 1024! (376 / 1024 = 0.3671875)
    np.testing.assert_allclose(freq256[dns_row, 0x01], 1.0, atol=1e-6)
    np.testing.assert_allclose(freq256[dns_row, 0xFE], 376.0 / 1024.0, atol=1e-6)


def test_05_bidirectional_canonical_5tuple() -> None:
    """Verify P3.1 maps forward TCP/UDP, backward TCP/UDP, and portless ICMP identically."""
    keys = build_canonical_5tuple_series(
        ip_a=pd.Series(["192.168.1.50", "192.168.1.10", "10.0.0.5", "10.0.0.1"]),
        port_a=pd.Series([54321, 80, 1234, 0]),
        ip_b=pd.Series(["192.168.1.10", "192.168.1.50", "10.0.0.1", "10.0.0.5"]),
        port_b=pd.Series([80, 54321, 9999, 8]),
        proto=pd.Series(["6.0", "TCP", "ICMP", "1.0"]),
    )
    assert keys.iloc[0] == keys.iloc[1]
    assert keys.iloc[2] == keys.iloc[3]


def test_06_temporal_linker_label_blind_and_tiebreak() -> None:
    """Verify P3.2 links packets strictly by 5-tuple + window (ignoring labels) & tie-breaks."""
    flows = pd.DataFrame(
        [
            # Long Slowloris flow [100.0, 200.0]
            {
                "flow_uid": 0,
                "Src IP": "192.168.1.50",
                "Src Port": 50000,
                "Dst IP": "192.168.1.10",
                "Dst Port": 80,
                "Protocol": 6,
                "t_start_utc": 100.0,
                "t_end_utc": 200.0,
                "label_12": "Slowloris",
            },
            # Shorter overlapping flow on same 5-tuple [120.0, 121.0]
            {
                "flow_uid": 1,
                "Src IP": "192.168.1.50",
                "Src Port": 50000,
                "Dst IP": "192.168.1.10",
                "Dst Port": 80,
                "Protocol": 6,
                "t_start_utc": 120.0,
                "t_end_utc": 121.0,
                "label_12": "Slowloris",
            },
        ]
    )
    pkts = pd.DataFrame(
        [
            # At t=150.0 -> only flow_uid 0 strictly contains 150.0 (tests prefix_max_end walkback!)
            {
                "pkt_uid": 0,
                "srcip": "192.168.1.10",
                "sport": 80,
                "dstip": "192.168.1.50",
                "dsport": 50000,
                "protocol_m": 6,
                "stime": 150.0,
                "label_12": "Benign",  # Intentionally different label to prove label-blind matching!
            },
            # At t=120.2 -> both contain it, flow_uid 1 has smaller |120.2 - 120.0| = 0.2 < 20.2
            {
                "pkt_uid": 1,
                "srcip": "192.168.1.50",
                "sport": 50000,
                "dstip": "192.168.1.10",
                "dsport": 80,
                "protocol_m": 6,
                "stime": 120.2,
                "label_12": "Slowloris",
            },
            # At t=500.0 -> outside window -> unlinked (-1)
            {
                "pkt_uid": 2,
                "srcip": "192.168.1.50",
                "sport": 50000,
                "dstip": "192.168.1.10",
                "dsport": 80,
                "protocol_m": 6,
                "stime": 500.0,
                "label_12": "Slowloris",
            },
        ]
    )

    f_linked, p_linked, rep = link_packets_to_flows(flows, pkts, delta_sec=1.0)
    assert p_linked.loc[0, "flow_uid"] == 0
    assert p_linked.loc[1, "flow_uid"] == 1
    assert p_linked.loc[2, "flow_uid"] == -1
    assert f_linked["has_payload"].tolist() == [1, 1]
    assert rep["cross_modal_label_agreement_rate"] == 0.5


def test_07_unified_split_zero_session_leakage(
    synthetic_raw_modalities: Tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Verify P4 & P6 guarantee 0% flow_uid overlap, 100% inheritance, and 0% unlinked session leak."""
    raw_flows, raw_payload = synthetic_raw_modalities
    clean_f, r_f = clean_flows(raw_flows)
    clean_p, raw1024, freq256, r_p = clean_payload_dataframe(raw_payload)
    linked_f, linked_p, r_l = link_packets_to_flows(clean_f, clean_p)
    split_f, split_p, splits_df, r_s = create_unified_splits(linked_f, linked_p)

    # Disjoint flow_uids across splits
    tr_uids = set(splits_df.loc[splits_df["split"] == "train", "flow_uid"])
    va_uids = set(splits_df.loc[splits_df["split"] == "val", "flow_uid"])
    te_uids = set(splits_df.loc[splits_df["split"] == "test", "flow_uid"])
    assert tr_uids.isdisjoint(va_uids)
    assert tr_uids.isdisjoint(te_uids)
    assert va_uids.isdisjoint(te_uids)

    # 100% of linked packets inherit parent flow's split
    flow_split_lookup = splits_df.set_index("flow_uid")["split"].to_dict()
    linked_pkts = split_p.loc[split_p["flow_uid"] >= 0]
    assert len(linked_pkts) > 0
    for f_uid, p_sp in zip(linked_pkts["flow_uid"], linked_pkts["split"]):
        assert p_sp == flow_split_lookup[int(f_uid)]

    # Unlinked packets in the same 60s pseudo-session never appear in >1 split
    unlinked_pkts = split_p.loc[split_p["flow_uid"] == -1]
    assert len(unlinked_pkts) > 0
    splits_per_sess = unlinked_pkts.groupby("pseudo_session_id")["split"].nunique()
    assert int(splits_per_sess.max()) == 1

    # Verify P6 artifact saving writes all expected files cleanly
    written = save_preprocessed_artifacts(
        output_dir=tmp_path / "artifacts",
        flows_df=split_f,
        payload_meta_df=split_p,
        payload_raw1024=raw1024,
        payload_bytefreq=freq256,
        splits_df=splits_df,
        preprocess_report={"p1": r_f, "p1_payload": r_p, "p3": r_l, "p4": r_s},
    )
    assert (tmp_path / "artifacts" / "splits.parquet").exists()
    assert (tmp_path / "artifacts" / "label_map.json").exists()
    assert len(written) == 15


def test_08_extreme_minority_allocation_and_smote_guard(
    synthetic_raw_modalities: Tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify P2.2 places n=5 ARP Spoofing across 3 train / 1 val / 1 test & guards SMOTE."""
    raw_flows, raw_payload = synthetic_raw_modalities
    clean_f, _ = clean_flows(raw_flows)
    clean_p, _, _, _ = clean_payload_dataframe(raw_payload)
    linked_f, linked_p, _ = link_packets_to_flows(clean_f, clean_p)
    split_f, _, _, _ = create_unified_splits(linked_f, linked_p)

    arp_id = LABEL_12_TO_ID["ARP Spoofing"]
    arp_splits = split_f.loc[split_f["y_12"] == arp_id, "split"].value_counts().to_dict()
    assert arp_splits == {"train": 3, "val": 1, "test": 1}

    # Verify SMOTE (I2) and Hybrid (I3) succeed with n_train = 3 (and even a singleton n_train = 1!)
    train_f = split_f.loc[split_f["split"] == "train"]
    prep = FlowFeaturePreprocessor(scale_mode="scaled")
    X_tr = prep.fit_transform(train_f)
    y_tr = train_f["y_12"].to_numpy()

    X_res, y_res, w_res = apply_s2_imbalance_strategy(
        X_tr, y_tr, strategy="I2", minority_floor=12
    )
    assert (y_res == arp_id).sum() >= 12
    assert len(X_res) == len(y_res) == len(w_res)

    # Inject a synthetic singleton class to test n_train == 1 guard
    X_plus1 = np.vstack([X_tr, X_tr[:1]])
    y_plus1 = np.concatenate([y_tr, np.array([99], dtype=np.int64)])
    X_h, y_h, _ = apply_s2_imbalance_strategy(
        X_plus1, y_plus1, strategy="I3", majority_cap=15, minority_floor=10
    )
    assert (y_h == 99).sum() == 1
    assert len(X_h) == len(y_h)


def test_09_train_only_fit_and_forbidden_columns_dropped(
    synthetic_raw_modalities: Tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify P5a drops identity/shortcut columns and fits stats strictly on Train."""
    raw_flows, raw_payload = synthetic_raw_modalities
    clean_f, _ = clean_flows(raw_flows)
    clean_p, _, _, _ = clean_payload_dataframe(raw_payload)
    linked_f, linked_p, _ = link_packets_to_flows(clean_f, clean_p)
    split_f, _, _, _ = create_unified_splits(linked_f, linked_p)

    tr = split_f.loc[split_f["split"] == "train"].copy()
    va = split_f.loc[split_f["split"] == "val"].copy()

    prep_a = FlowFeaturePreprocessor(scale_mode="scaled", include_connection_type=False)
    X_tr_a = prep_a.fit_transform(tr)
    feat_names = list(prep_a.get_feature_names_out())

    for col in FORBIDDEN_FLOW_COLUMNS:
        assert col not in feat_names
    assert not any("conn_type" in n for n in feat_names)
    assert not np.isnan(X_tr_a).any()

    # Corrupt validation split massively and prove Train-fitted parameters never see Val!
    va_corrupted = va.copy()
    va_corrupted["Flow Duration"] = 1e15
    prep_b = FlowFeaturePreprocessor(scale_mode="scaled", include_connection_type=False)
    prep_b.fit(tr)
    _ = prep_b.transform(va_corrupted)

    assert prep_a.medians_ == prep_b.medians_
    np.testing.assert_array_equal(prep_a.scaler_.mean_, prep_b.scaler_.mean_)
    np.testing.assert_array_equal(prep_a.scaler_.scale_, prep_b.scaler_.scale_)


def test_10_top_k_packet_pooling_models_and_fallback_routing(
    synthetic_raw_modalities: Tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify P5b-P5c top-K=5 pooling, PyTorch S1/S4/S5 models, and Zero-Payload Fallback."""
    raw_flows, raw_payload = synthetic_raw_modalities
    clean_f, _ = clean_flows(raw_flows)
    clean_p, raw1024, freq256, _ = clean_payload_dataframe(raw_payload)
    linked_f, linked_p, _ = link_packets_to_flows(clean_f, clean_p)

    # Test 4 S1 tensor shapes
    t_pref = build_payload_representation(raw1024[:8], mode="prefix", length_n=32)
    t_1d = build_payload_representation(raw1024[:8], mode="seq1d", length_n=256)
    t_2d = build_payload_representation(raw1024[:8], mode="spatial2d", length_n=256)
    t_bf = build_payload_representation(raw1024[:8], freq256[:8], mode="bytefreq2d")
    assert t_pref.shape == (8, 32)
    assert t_1d.shape == (8, 1, 256)
    assert t_2d.shape == (8, 1, 16, 16)
    assert t_bf.shape == (8, 1, 16, 16)

    # Test PyTorch forward + embedding extraction for 1D-CNN, 2D-CNN, ByteStack-ID & Stacking
    m1d = Payload1DCNN(num_classes=12, embed_dim=32)
    m2d = Payload2DCNN(num_classes=12, embed_dim=32)
    mbs = ByteStackConcatCNN(num_classes=12)
    assert m1d(torch.from_numpy(t_1d)).shape == (8, 12)
    assert m2d(torch.from_numpy(t_2d)).shape == (8, 12)
    assert mbs.extract_embeddings(torch.from_numpy(t_bf)).shape == (8, 16)

    ova_bases = [ByteStackConcatCNN(num_classes=1) for _ in range(4)]
    stacked = ByteStackIntegratedStacking(ova_bases, num_classes=12)
    stacked.train()
    assert all(not p.requires_grad for b in stacked.base_learners for p in b.parameters())
    assert stacked(torch.from_numpy(t_bf)).shape == (8, 12)

    # Test P5c chronological top-K=5 packet pooling & zero-payload handling
    with torch.no_grad():
        all_bf = torch.from_numpy(build_payload_representation(raw1024, freq256, mode="bytefreq2d"))
        pkt_embeds = mbs.extract_embeddings(all_bf).numpy()
        pkt_probs = torch.softmax(mbs(all_bf), dim=-1).numpy()

    flow_embeds, has_pay, log_npkts = aggregate_packets_to_flows(
        linked_f, linked_p, pkt_embeds, k_max=5, pooling="mean"
    )
    flow_pay_probs, _, _ = aggregate_packets_to_flows(
        linked_f, linked_p, pkt_probs, k_max=5, pooling="mean"
    )
    zero_mask = has_pay == 0
    assert zero_mask.any() and (~zero_mask).any()
    assert np.all(flow_embeds[zero_mask] == 0.0)
    assert np.all(log_npkts[zero_mask] == 0.0)

    # Test S5 Intermediate Gated Fusion & Modality-Aware Fallback Routing
    n_flows = len(linked_f)
    rng = np.random.RandomState(7)
    dummy_flow_probs = rng.dirichlet(np.ones(12), size=n_flows).astype(np.float32)
    final_probs = late_fusion_soft_voting(dummy_flow_probs, flow_pay_probs, has_pay, alpha=0.6)
    # Zero-payload flows MUST strictly equal dummy_flow_probs!
    np.testing.assert_allclose(final_probs[zero_mask], dummy_flow_probs[zero_mask], atol=1e-6)
    np.testing.assert_allclose(final_probs.sum(axis=1), 1.0, atol=1e-5)

    # Multimodal Stacking & Intermediate NN smoke checks
    mm_stack = MultimodalStackingClassifier(enforce_zero_payload_fallback=True)
    mm_stack.fit(dummy_flow_probs, flow_pay_probs, has_pay, log_npkts, linked_f["y_12"].to_numpy())
    stack_probs = mm_stack.predict_proba_multimodal(
        dummy_flow_probs, flow_pay_probs, has_pay, log_npkts
    )
    np.testing.assert_allclose(stack_probs[zero_mask], dummy_flow_probs[zero_mask], atol=1e-6)

    inter_net = IntermediateGatedFusionNet(flow_in_dim=10, payload_in_dim=16, num_classes=12)
    logits = inter_net(
        torch.randn(n_flows, 10),
        torch.from_numpy(flow_embeds),
        torch.from_numpy(has_pay),
        torch.from_numpy(log_npkts),
    )
    assert logits.shape == (n_flows, 12)

    # Evaluate S5 error rescue & S6 cross-granularity metrics
    y_true = linked_f["y_12"].to_numpy()
    y_pred = np.argmax(final_probs, axis=1)
    metrics = compute_classification_metrics(y_true, y_pred, y_prob=final_probs)
    gran = analyze_cross_granularity_errors(y_true, y_pred)
    rescue = analyze_multimodal_error_rescue(
        y_true,
        np.argmax(dummy_flow_probs, axis=1),
        np.argmax(flow_pay_probs, axis=1),
        y_pred,
        has_pay,
    )
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert (
        gran["intra_category_errors"]
        + gran["critical_false_negatives_attack_to_benign"]
        + gran["critical_false_positives_benign_to_attack"]
        + gran["inter_attack_category_errors"]
        == gran["total_12class_errors"]
    )
    assert rescue["n_linked_evaluated"] == int((has_pay == 1).sum())
