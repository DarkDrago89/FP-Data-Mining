"""
payload_transforms.py — Stages P5b & P5c: Payload Images, Benign Cap, & Flow Pooling
====================================================================================
Turns cleaned payload arrays into the 4 input formats tested in Scenario S1:
  1. 'prefix'     -> flat vector of first 32 or 64 bytes (for RF / simple models)
  2. 'seq1d'      -> 1D sequence (1, N) for 1D-CNN
  3. 'spatial2d'  -> 2D grayscale image (1, 16x16 / 28x28 / 32x32) for 2D-CNN
  4. 'bytefreq2d' -> ByteStack-ID 16x16 byte-frequency grayscale image
Also pools up to K=5 packets per flow into 1 flow-level vector for Scenario S5.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import (
    DEFAULT_BENIGN_PAYLOAD_TRAIN_CAP,
    K_MAX_PKTS_PER_FLOW,
    PAYLOAD_2D_SHAPES,
    RANDOM_STATE,
)
from src.label_taxonomy import FINE_CLASSES_12


def build_payload_representation(
    raw_bytes_1024,
    byte_freq_256=None,
    mode="bytefreq2d",
    length_n=256,
    channels_first=True,
):
    """Convert raw payload bytes or byte histograms into normalized float32 model inputs."""
    mode = mode.lower()

    if mode == "prefix":
        # Shape: (num_packets, N), values scaled from 0..255 -> 0.0..1.0
        return raw_bytes_1024[:, :length_n].astype(np.float32) / 255.0

    if mode == "seq1d":
        # Shape for PyTorch Conv1d: (num_packets, 1, N)
        seq = raw_bytes_1024[:, :length_n].astype(np.float32) / 255.0
        return seq[:, np.newaxis, :] if channels_first else seq[:, :, np.newaxis]

    if mode == "spatial2d":
        # Reshape N raw bytes into a square grayscale image: 256->16x16, 784->28x28, 1024->32x32
        if length_n not in PAYLOAD_2D_SHAPES:
            raise ValueError(f"spatial2d needs length_n in {list(PAYLOAD_2D_SHAPES)}, got {length_n}")
        height, width = PAYLOAD_2D_SHAPES[length_n]
        img = (raw_bytes_1024[:, :length_n].astype(np.float32) / 255.0).reshape(-1, height, width)
        return img[:, np.newaxis, :, :] if channels_first else img[:, :, :, np.newaxis]

    if mode == "bytefreq2d":
        # Reshape full-packet 256-bin histogram into a 16x16 grayscale image (ByteStack-ID)
        if byte_freq_256 is None:
            raise ValueError("byte_freq_256 is required when mode='bytefreq2d'.")
        img = byte_freq_256.astype(np.float32).reshape(-1, 16, 16)
        return img[:, np.newaxis, :, :] if channels_first else img[:, :, :, np.newaxis]

    raise ValueError(f"Unknown mode {mode!r}. Choose 'prefix', 'seq1d', 'spatial2d', or 'bytefreq2d'.")


def extract_optional_header_features(payload_meta_df, scaler=None, fit=False):
    """Extract and scale [sttl, total_len, protocol_m] for Scenario S1-E1 header ablation."""
    cols = ["sttl", "total_len", "protocol_m"]
    matrix = payload_meta_df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

    if fit:
        scaler = StandardScaler()
        return scaler.fit_transform(matrix).astype(np.float32), scaler

    if scaler is None:
        raise ValueError("Pass the Train-fitted scaler when fit=False.")
    return scaler.transform(matrix).astype(np.float32), scaler


def cap_benign_payload_train_indices(
    meta_train_df,
    benign_class_id=0,
    max_benign=DEFAULT_BENIGN_PAYLOAD_TRAIN_CAP,
    random_state=RANDOM_STATE,
):
    """Keep 100% of attack packets in Train, and cap Benign packets to `max_benign`.

    Why round-robin by flow/session?
      Instead of taking 50,000 packets from just 5 huge Benign video streams, we take
      1 packet from each Benign session first, then a 2nd, etc., preserving diversity!
    """
    y = meta_train_df["y_12"].to_numpy()
    attack_positions = np.where(y != benign_class_id)[0]
    benign_positions = np.where(y == benign_class_id)[0]

    if len(benign_positions) <= max_benign:
        return np.arange(len(meta_train_df), dtype=np.int64)

    rng = np.random.RandomState(random_state)
    benign_df = meta_train_df.iloc[benign_positions].copy()
    benign_df["_row_pos"] = benign_positions

    # Identify which flow or unlinked pseudo-session each Benign packet belongs to
    unlinked_sess = benign_df["pseudo_session_id"].astype(str) if "pseudo_session_id" in benign_df.columns else ""
    benign_df["_session_key"] = np.where(
        benign_df["flow_uid"] >= 0,
        "flow_" + benign_df["flow_uid"].astype(str),
        "unlinked_" + unlinked_sess,
    )

    # Shuffle, rank packets inside each session (0, 1, 2...), and pick lowest ranks first
    benign_df = benign_df.iloc[rng.permutation(len(benign_df))]
    benign_df["_rank_in_session"] = benign_df.groupby("_session_key").cumcount()
    benign_df = benign_df.sort_values("_rank_in_session", kind="mergesort")

    chosen_benign = benign_df["_row_pos"].to_numpy(dtype=np.int64)[:max_benign]
    return np.sort(np.concatenate([attack_positions, chosen_benign]))


def compute_payload_class_weights(y_train, num_classes=len(FINE_CLASSES_12), smooth_power=0.5):
    """Compute smoothed inverse-frequency weights for PyTorch CrossEntropyLoss."""
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float32)

    if present.any():
        raw_w = counts.sum() / (present.sum() * counts[present])
        smoothed = np.power(raw_w, smooth_power)
        smoothed = smoothed / smoothed.mean()  # Keep average weight around 1.0
        weights[present] = smoothed.astype(np.float32)

    return weights


def aggregate_packets_to_flows(
    flows_df,
    payload_meta_df,
    pkt_vectors,
    k_max=K_MAX_PKTS_PER_FLOW,
    pooling="mean",
    benign_class_id=0,
):
    """Stage P5c: Combine up to `k_max` packets per flow into 1 vector per flow.

    Returns:
      - flow_vectors: (N_flows, D) array (exact zeros when a flow has no payload)
      - has_payload:  (N_flows,) 1 if flow has >= 1 packet, else 0
      - log_n_pkts:   (N_flows,) log(1 + number of linked packets)
    """
    if len(payload_meta_df) != len(pkt_vectors):
        raise ValueError("payload_meta_df and pkt_vectors must have the same length.")
    if pooling not in {"mean", "max_attack_conf"}:
        raise ValueError("pooling must be 'mean' or 'max_attack_conf'.")

    n_flows = len(flows_df)
    vec_dim = pkt_vectors.shape[1]
    flow_vectors = np.zeros((n_flows, vec_dim), dtype=np.float32)
    pkt_counts = np.zeros(n_flows, dtype=np.int32)

    # Map each flow_uid to its row index in flows_df
    uid_to_row = {int(uid): row_i for row_i, uid in enumerate(flows_df["flow_uid"].tolist())}

    # Keep only packets that belong to a flow in this split
    linked_mask = payload_meta_df["flow_uid"].isin(uid_to_row)
    if linked_mask.any():
        linked_df = payload_meta_df.loc[linked_mask, ["flow_uid", "stime", "pkt_uid"]].copy()
        linked_df["_pkt_idx"] = np.where(linked_mask)[0]
        linked_df = linked_df.sort_values(by=["flow_uid", "stime", "pkt_uid"], kind="mergesort")

        for flow_uid, grp in linked_df.groupby("flow_uid", sort=False):
            row_i = uid_to_row[int(flow_uid)]
            pkt_counts[row_i] = len(grp)

            # Take the first k_max chronological packets of this flow
            top_k_indices = grp["_pkt_idx"].to_numpy(dtype=np.int64)[:k_max]
            vecs = pkt_vectors[top_k_indices]

            if pooling == "mean":
                flow_vectors[row_i] = vecs.mean(axis=0).astype(np.float32)
            else:
                # Pick the single packet with highest attack probability (1 - P_Benign)
                attack_scores = 1.0 - vecs[:, benign_class_id]
                best_idx = int(np.argmax(attack_scores))
                flow_vectors[row_i] = vecs[best_idx].astype(np.float32)

    has_payload = (pkt_counts > 0).astype(np.int8)
    log_n_pkts = np.log1p(pkt_counts.astype(np.float32))
    return flow_vectors, has_payload, log_n_pkts
