"""
splitter.py — Stages P0, P4, & P6: Dev Sampling, Unified Split, & Saving Files
==============================================================================
Key Anti-Leakage Rule (Stage P4):
  We split ONLY ONCE at the Flow level (70% train / 15% val / 15% test).
  - Every linked packet automatically inherits its parent flow's split.
  - Unlinked packets are grouped by (5-tuple + 60-second window) so packets from
    the same session never end up in both Train and Test.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    BYTESTACK_D1_FRAC_OF_TRAIN,
    OOF_N_SPLITS,
    RANDOM_STATE,
    TEST_RATIO,
    TRAIN_RATIO,
    UNLINKED_SESSION_BUCKET_SEC,
    VAL_RATIO,
)
from src.label_taxonomy import audit_minority_policy, save_label_map


# ---------------------------------------------------------------------------
# Helper 1: Split labels 70/15/15 safely (handles super-rare classes like n=5)
# ---------------------------------------------------------------------------
def _split_70_15_15(y_labels, random_state=RANDOM_STATE):
    """Assign each row to 'train', 'val', 'test', or 'excluded'."""
    rng = np.random.RandomState(random_state)
    split_names = np.full(len(y_labels), "", dtype=object)
    normal_class_positions = []

    for cls_id in np.unique(y_labels):
        positions = np.where(y_labels == cls_id)[0]
        n = len(positions)

        if n < 3:
            # Fewer than 3 samples cannot exist in train, val, AND test
            split_names[positions] = "excluded"
        elif n < 10:
            # P2.2 Rule: put 1 in val, 1 in test, and the rest in train (e.g. 5 -> 3/1/1)
            shuffled = rng.permutation(positions)
            split_names[shuffled[0]] = "val"
            split_names[shuffled[1]] = "test"
            split_names[shuffled[2:]] = "train"
        else:
            normal_class_positions.append(positions)

    # Standard stratified 70/15/15 split for all normal classes (n >= 10)
    if normal_class_positions:
        std_pos = np.concatenate(normal_class_positions)
        holdout_ratio = VAL_RATIO + TEST_RATIO
        train_pos, holdout_pos = train_test_split(
            std_pos,
            test_size=holdout_ratio,
            stratify=y_labels[std_pos],
            random_state=random_state,
        )
        val_pos, test_pos = train_test_split(
            holdout_pos,
            test_size=(TEST_RATIO / holdout_ratio),
            stratify=y_labels[holdout_pos],
            random_state=random_state + 1,
        )
        split_names[train_pos] = "train"
        split_names[val_pos] = "val"
        split_names[test_pos] = "test"

    return split_names


# ---------------------------------------------------------------------------
# Helper 2: Create Train-only subsplits for Stacking (5-Fold OOF & D1/D2)
# ---------------------------------------------------------------------------
def _assign_train_stacking_subsplits(y_labels, split_names, random_state=RANDOM_STATE):
    """Inside 'train' rows only, assign:
    - `oof_fold` (0..4) for Flow Out-of-Fold Stacking (S4)
    - `bytestack_subsplit` ('D1' or 'D2') for ByteStack-ID Integrated Stacking (S4)
    """
    oof_fold = np.full(len(y_labels), -1, dtype=np.int8)
    bytestack_sub = np.full(len(y_labels), "", dtype=object)

    train_pos = np.where(split_names == "train")[0]
    if len(train_pos) == 0:
        return oof_fold, bytestack_sub

    rng = np.random.RandomState(random_state + 17)
    y_train = y_labels[train_pos]

    # 1) 5-Fold OOF assignment
    regular_oof_pos = []
    for cls_id in np.unique(y_train):
        cls_pos = train_pos[y_train == cls_id]
        if len(cls_pos) >= OOF_N_SPLITS:
            regular_oof_pos.append(cls_pos)
        else:
            # Tiny class: spread round-robin across folds 0, 1, 2...
            for idx_k, pos in enumerate(rng.permutation(cls_pos)):
                oof_fold[pos] = np.int8(idx_k % OOF_N_SPLITS)

    if regular_oof_pos:
        reg_pos = np.concatenate(regular_oof_pos)
        skf = StratifiedKFold(n_splits=OOF_N_SPLITS, shuffle=True, random_state=random_state)
        for fold_num, (_, val_idx) in enumerate(skf.split(np.zeros(len(reg_pos)), y_labels[reg_pos])):
            oof_fold[reg_pos[val_idx]] = np.int8(fold_num)

    # 2) ByteStack-ID D1 (~50% total) vs D2 (~20% total) assignment
    regular_d_pos = []
    for cls_id in np.unique(y_train):
        cls_pos = train_pos[y_train == cls_id]
        if len(cls_pos) >= 4:
            regular_d_pos.append(cls_pos)
        elif len(cls_pos) == 1:
            bytestack_sub[cls_pos[0]] = "D1"
        else:
            shuffled = rng.permutation(cls_pos)
            bytestack_sub[shuffled[0]] = "D2"
            bytestack_sub[shuffled[1:]] = "D1"

    if regular_d_pos:
        reg_pos = np.concatenate(regular_d_pos)
        d1_pos, d2_pos = train_test_split(
            reg_pos,
            test_size=(1.0 - BYTESTACK_D1_FRAC_OF_TRAIN),
            stratify=y_labels[reg_pos],
            random_state=random_state + 23,
        )
        bytestack_sub[d1_pos] = "D1"
        bytestack_sub[d2_pos] = "D2"

    return oof_fold, bytestack_sub


# ---------------------------------------------------------------------------
# Stage P4 Main Function: create_unified_splits
# ---------------------------------------------------------------------------
def create_unified_splits(
    flows_df,
    payload_meta_df,
    random_state=RANDOM_STATE,
    unlinked_bucket_sec=UNLINKED_SESSION_BUCKET_SEC,
):
    """Create the single shared 70/15/15 split for both Flows and Packets."""
    flows = flows_df.copy()
    pkts = payload_meta_df.copy()

    # Step 1: Split flows at the flow_uid level
    y_flow = flows["y_12"].to_numpy(dtype=np.int8)
    flow_splits = _split_70_15_15(y_flow, random_state=random_state)
    oof_fold, flow_d_sub = _assign_train_stacking_subsplits(y_flow, flow_splits, random_state=random_state)

    flows["split"] = flow_splits
    flows["oof_fold"] = oof_fold
    flows["bytestack_subsplit"] = flow_d_sub

    splits_df = flows[["flow_uid", "split", "y_12", "y_5", "oof_fold", "bytestack_subsplit"]].copy()

    # Step 2: Linked packets inherit their parent flow's split
    pkt_splits = np.full(len(pkts), "", dtype=object)
    pkt_d_sub = np.full(len(pkts), "", dtype=object)
    pseudo_sessions = np.full(len(pkts), "", dtype=object)

    is_linked = pkts["flow_uid"].to_numpy() >= 0
    if is_linked.any():
        split_lookup = splits_df.set_index("flow_uid")["split"]
        d_lookup = splits_df.set_index("flow_uid")["bytestack_subsplit"]
        pkt_splits[is_linked] = pkts.loc[is_linked, "flow_uid"].map(split_lookup).to_numpy()
        pkt_d_sub[is_linked] = pkts.loc[is_linked, "flow_uid"].map(d_lookup).to_numpy()

    # Step 3: Unlinked packets are split by 60-second pseudo-session group
    is_unlinked = ~is_linked
    if is_unlinked.any():
        unlinked_pos = np.where(is_unlinked)[0]
        keys = pkts.iloc[unlinked_pos]["key_canon_str"].astype(str).tolist()
        buckets = np.floor(pkts.iloc[unlinked_pos]["stime"].to_numpy(dtype=np.float64) / unlinked_bucket_sec).astype(int)
        session_ids = [f"{k}::{b}" for k, b in zip(keys, buckets)]
        pseudo_sessions[unlinked_pos] = session_ids

        # Each pseudo-session gets its most common label, then we split sessions as whole units
        sess_df = pd.DataFrame({
            "session": session_ids,
            "y_12": pkts.iloc[unlinked_pos]["y_12"].to_numpy(dtype=np.int8),
        })
        unique_sessions = (
            sess_df.groupby("session", sort=True)["y_12"]
            .agg(lambda s: int(s.value_counts().index[0]))
            .reset_index()
        )
        sess_y = unique_sessions["y_12"].to_numpy(dtype=np.int8)
        sess_splits = _split_70_15_15(sess_y, random_state=random_state + 99)
        _, sess_d = _assign_train_stacking_subsplits(sess_y, sess_splits, random_state=random_state + 99)

        sess_to_split = dict(zip(unique_sessions["session"], sess_splits))
        sess_to_d = dict(zip(unique_sessions["session"], sess_d))

        pkt_splits[unlinked_pos] = [sess_to_split[s] for s in session_ids]
        pkt_d_sub[unlinked_pos] = [sess_to_d[s] for s in session_ids]

    pkts["split"] = pkt_splits
    pkts["bytestack_subsplit"] = pkt_d_sub
    pkts["pseudo_session_id"] = pseudo_sessions

    split_report = {
        "minority_policy_flow": audit_minority_policy(flows["y_12"]),
        "flow_counts_by_split": {str(k): int(v) for k, v in flows["split"].value_counts().to_dict().items()},
        "packet_counts_by_split": {str(k): int(v) for k, v in pkts["split"].value_counts().to_dict().items()},
        "flow_class_dist_by_split": {
            sp: {str(cls): int(cnt) for cls, cnt in grp["label_12"].value_counts().to_dict().items()}
            for sp, grp in flows.groupby("split")
        },
    }
    return flows, pkts, splits_df, split_report


# ---------------------------------------------------------------------------
# Stage P0: Coordinated Time-Sliced Development Sample
# ---------------------------------------------------------------------------
def create_coordinated_dev_sample(
    flows_df,
    payload_df,
    window_sec=180.0,
    buffer_sec=5.0,
    rare_threshold=500,
    output_dir=None,
):
    """Grab short time windows from every class in BOTH Flow and Payload so linking works locally."""
    if "t_start_utc" not in flows_df.columns:
        raise KeyError("Run clean_flows() first so flows_df has 't_start_utc'.")

    label_col = "label_12" if "label_12" in flows_df.columns else "Label"
    keep_flow_mask = np.zeros(len(flows_df), dtype=bool)
    time_windows = []

    for _, grp in flows_df.groupby(label_col):
        if len(grp) <= rare_threshold:
            keep_flow_mask[grp.index] = True
            for ts, te in zip(grp["t_start_utc"], grp["t_end_utc"]):
                time_windows.append((float(ts) - buffer_sec, float(te) + buffer_sec))
        else:
            # Pick a window centered on the median timestamp of this attack
            median_t = float(grp["t_start_utc"].median())
            w_start = median_t - window_sec / 2.0
            w_end = median_t + window_sec / 2.0
            in_window = (flows_df["t_start_utc"] >= w_start) & (flows_df["t_start_utc"] <= w_end)
            keep_flow_mask |= in_window.to_numpy()
            time_windows.append((w_start - buffer_sec, w_end + buffer_sec))

    dev_flows = flows_df.loc[keep_flow_mask].copy().reset_index(drop=True)

    # Merge overlapping time windows, then keep packets inside any window
    time_windows.sort()
    merged_windows = []
    for start, end in time_windows:
        if not merged_windows or start > merged_windows[-1][1]:
            merged_windows.append([start, end])
        else:
            merged_windows[-1][1] = max(merged_windows[-1][1], end)

    stimes = pd.to_numeric(payload_df["stime"], errors="coerce").to_numpy(dtype=np.float64)
    keep_pkt_mask = np.zeros(len(payload_df), dtype=bool)
    for w_start, w_end in merged_windows:
        keep_pkt_mask |= (stimes >= w_start) & (stimes <= w_end)

    dev_payload = payload_df.loc[keep_pkt_mask].copy().reset_index(drop=True)
    if "payload" in dev_payload.columns:
        dev_payload["payload"] = dev_payload["payload"].astype(str).str.slice(0, 2048)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        dev_flows.to_parquet(out_path / "dev_flows.parquet", index=False)
        dev_payload.to_parquet(out_path / "dev_payload.parquet", index=False)

    return dev_flows, dev_payload


# ---------------------------------------------------------------------------
# Stage P6: Save All Preprocessed Artifacts to Disk
# ---------------------------------------------------------------------------
def save_preprocessed_artifacts(
    output_dir,
    flows_df,
    payload_meta_df,
    payload_raw1024,
    payload_bytefreq,
    splits_df,
    preprocess_report,
    drop_raw_identity_from_parquet=True,
):
    """Save split-partitioned Parquet, NumPy arrays, label_map.json, and preprocess_report.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}

    # Save shared split table, label map, and JSON audit report
    splits_path = out_dir / "splits.parquet"
    splits_df.to_parquet(splits_path, index=False)
    written["splits"] = splits_path

    label_map_path = out_dir / "label_map.json"
    save_label_map(label_map_path)
    written["label_map"] = label_map_path

    report_path = out_dir / "preprocess_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(preprocess_report, f, indent=2, ensure_ascii=False)
    written["preprocess_report"] = report_path

    # Remove raw IP/Timestamp columns before saving model-ready Parquets
    flows_clean = flows_df.copy()
    if drop_raw_identity_from_parquet:
        id_cols = [c for c in ("Flow ID", "Src IP", "Dst IP", "Src Port", "Timestamp", "key_canon_str") if c in flows_clean.columns]
        flows_clean = flows_clean.drop(columns=id_cols)

    pkts_clean = payload_meta_df.drop(
        columns=[c for c in ("srcip", "sport", "dstip", "dsport", "key_canon_str") if c in payload_meta_df.columns]
    )

    # Save train, val, and test partitions separately
    for sp in ("train", "val", "test"):
        f_mask = (flows_clean["split"] == sp).to_numpy()
        f_path = out_dir / f"flows_{sp}.parquet"
        flows_clean.loc[f_mask].reset_index(drop=True).to_parquet(f_path, index=False)
        written[f"flows_{sp}"] = f_path

        p_mask = (payload_meta_df["split"] == sp).to_numpy()
        p_meta_path = out_dir / f"payload_meta_{sp}.parquet"
        pkts_clean.loc[p_mask].reset_index(drop=True).to_parquet(p_meta_path, index=False)
        written[f"payload_meta_{sp}"] = p_meta_path

        raw_path = out_dir / f"payload_raw1024_{sp}.npy"
        np.save(raw_path, payload_raw1024[p_mask])
        written[f"payload_raw1024_{sp}"] = raw_path

        freq_path = out_dir / f"payload_bytefreq_{sp}.npy"
        np.save(freq_path, payload_bytefreq[p_mask])
        written[f"payload_bytefreq_{sp}"] = freq_path

    return written
