"""
payload_cleaner.py — Stage P1': Streaming Cleaner for Packet Payload CSV
========================================================================
Because ACI-IoT-2023-Payload.csv is 5.5 GB, we read it in chunks of 100,000 rows.
For every valid packet we compute TWO arrays in one pass:
  1. `byte_freq_256`: histogram of byte values 0..255 computed on the FULL packet
     (BEFORE cutting to 1024 bytes!) -> used by ByteStack-ID 16x16 images.
  2. `raw_bytes_1024`: first 1024 bytes (zero-padded) -> used by Prefix, 1D-CNN, 2D-CNN.
"""

import hashlib
import re

import numpy as np
import pandas as pd

from src.config import MAX_RAW_PAYLOAD_BYTES, PAYLOAD_CHUNK_SIZE
from src.flow_cleaner import normalize_protocol_value
from src.label_taxonomy import (
    FINE_ID_TO_MACRO_ID,
    ID_TO_LABEL_5,
    LABEL_12_TO_ID,
    canonicalize_label_12,
)

PAYLOAD_REQUIRED_COLS = (
    "srcip", "sport", "dstip", "dsport", "protocol_m",
    "sttl", "total_len", "payload", "stime", "label",
)

# Regex checking that a string only contains valid hex digits (0-9, a-f, A-F)
_VALID_HEX_PATTERN = re.compile(r"^[0-9a-fA-F]+$")


def _make_canonical_key(src_ip, src_port, dst_ip, dst_port, proto_num):
    """Sort (IP, port) pairs so forward and backward packets produce the SAME key."""
    if proto_num == 1 or src_port < 0 or dst_port < 0:
        src_port, dst_port = 0, 0  # ICMP has no TCP/UDP port numbers

    endpoint_a = (src_ip, src_port)
    endpoint_b = (dst_ip, dst_port)
    if endpoint_a <= endpoint_b:
        return f"{endpoint_a[0]}:{endpoint_a[1]}<->{endpoint_b[0]}:{endpoint_b[1]}|{proto_num}"
    return f"{endpoint_b[0]}:{endpoint_b[1]}<->{endpoint_a[0]}:{endpoint_a[1]}|{proto_num}"


def _clean_port(val):
    """Turn '80.0' or NaN into a clean non-negative integer port."""
    if pd.isna(val):
        return 0
    text = str(val).strip()
    if text.endswith(".0"):
        text = text[:-2]
    try:
        return max(int(round(float(text))), 0)
    except ValueError:
        return 0


def _process_payload_chunks(chunks, max_bytes=MAX_RAW_PAYLOAD_BYTES):
    """Clean payload chunks one by one and return (meta_df, raw_bytes_1024, byte_freq_256, report)."""
    meta_rows = []
    all_raw_chunks = []
    all_freq_chunks = []
    seen_packets = set()  # Tracks unique packets across chunks to drop exact duplicates

    # Counters for preprocess_report.json
    n_raw_total = 0
    n_empty_dropped = 0
    n_invalid_hex_dropped = 0
    n_odd_hex_trimmed = 0
    n_dups_dropped = 0

    for chunk in chunks:
        chunk = chunk.copy()
        chunk.columns = [str(c).strip().lower() for c in chunk.columns]

        missing_cols = [c for c in PAYLOAD_REQUIRED_COLS if c not in chunk.columns]
        if missing_cols:
            raise KeyError(f"Payload CSV is missing columns: {missing_cols}")

        n_raw_total += len(chunk)
        chunk_raw_list = []
        chunk_freq_list = []

        # Iterate cleanly over each packet row in this chunk
        for row in chunk.itertuples(index=False):
            payload_val = row.payload
            stime_val = pd.to_numeric(row.stime, errors="coerce")

            # Skip rows with missing payload or missing timestamp
            if pd.isna(payload_val) or pd.isna(stime_val):
                n_empty_dropped += 1
                continue
            stime_val = float(stime_val)

            # Clean hex string (strip spaces and optional '0x')
            hex_str = str(payload_val).strip()
            if hex_str.lower().startswith("0x"):
                hex_str = hex_str[2:]
            hex_str = re.sub(r"\s+", "", hex_str)

            if not hex_str:
                n_empty_dropped += 1
                continue

            # Hex needs 2 characters per byte; if odd length, trim 1 corrupt trailing character
            if len(hex_str) % 2 == 1:
                hex_str = hex_str[:-1]
                n_odd_hex_trimmed += 1
                if not hex_str:
                    n_empty_dropped += 1
                    continue

            if not _VALID_HEX_PATTERN.match(hex_str):
                n_invalid_hex_dropped += 1
                continue

            # Convert hex string -> 1D array of byte integers (0..255)
            packet_bytes = np.frombuffer(bytes.fromhex(hex_str), dtype=np.uint8)
            orig_len = len(packet_bytes)
            if orig_len == 0:
                n_empty_dropped += 1
                continue

            # Clean header fields and map labels
            src_ip = str(row.srcip).strip()
            dst_ip = str(row.dstip).strip()
            src_port = _clean_port(row.sport)
            dst_port = _clean_port(row.dsport)
            proto_num = normalize_protocol_value(row.protocol_m)
            sttl = int(pd.to_numeric(row.sttl, errors="coerce") or 0)
            total_len = int(pd.to_numeric(row.total_len, errors="coerce") or 0)

            lbl_12 = canonicalize_label_12(row.label)
            y_12 = LABEL_12_TO_ID[lbl_12]
            y_5 = FINE_ID_TO_MACRO_ID[y_12]
            lbl_5 = ID_TO_LABEL_5[y_5]

            # Deduplicate across chunks using (canonical 5-tuple, timestamp, payload hash, label)
            canon_key = _make_canonical_key(src_ip, src_port, dst_ip, dst_port, proto_num)
            payload_hash = hashlib.blake2b(packet_bytes.tobytes(), digest_size=8).digest()
            dedup_id = (canon_key, stime_val, payload_hash, y_12)
            if dedup_id in seen_packets:
                n_dups_dropped += 1
                continue
            seen_packets.add(dedup_id)

            # 1) ByteStack-ID histogram on FULL packet (BEFORE cutting to 1024 bytes!)
            byte_counts = np.bincount(packet_bytes, minlength=256)
            byte_freq_norm = (byte_counts / float(byte_counts.max())).astype(np.float32)

            # 2) First 1024 bytes (zero-padded if packet is shorter than 1024 bytes)
            raw_1024 = np.zeros(max_bytes, dtype=np.uint8)
            copy_len = min(orig_len, max_bytes)
            raw_1024[:copy_len] = packet_bytes[:copy_len]

            chunk_raw_list.append(raw_1024)
            chunk_freq_list.append(byte_freq_norm)
            meta_rows.append({
                "srcip": src_ip,
                "sport": np.int32(src_port),
                "dstip": dst_ip,
                "dsport": np.int32(dst_port),
                "protocol_m": np.int16(proto_num),
                "sttl": np.int16(sttl),
                "total_len": np.int32(total_len),
                "payload_orig_len": np.int32(orig_len),
                "stime": np.float64(stime_val),
                "label_12": lbl_12,
                "y_12": np.int8(y_12),
                "label_5": lbl_5,
                "y_5": np.int8(y_5),
                "key_canon_str": canon_key,
            })

        if chunk_raw_list:
            all_raw_chunks.append(np.vstack(chunk_raw_list))
            all_freq_chunks.append(np.vstack(chunk_freq_list))

    # Combine all chunks and sort chronologically
    if meta_rows:
        meta_df = pd.DataFrame(meta_rows)
        raw_arr = np.vstack(all_raw_chunks)
        freq_arr = np.vstack(all_freq_chunks)

        # Sort by timestamp then canonical key so pkt_uid is deterministic
        meta_df["_orig_idx"] = np.arange(len(meta_df))
        meta_df = meta_df.sort_values(by=["stime", "key_canon_str"], kind="mergesort")
        sorted_order = meta_df["_orig_idx"].to_numpy()

        meta_df = meta_df.drop(columns=["_orig_idx"]).reset_index(drop=True)
        raw_arr = raw_arr[sorted_order]
        freq_arr = freq_arr[sorted_order]
        meta_df.insert(0, "pkt_uid", np.arange(len(meta_df), dtype=np.int32))
        meta_df["stime"] = meta_df["stime"].astype(np.float64)
    else:
        meta_df = pd.DataFrame(columns=[
            "pkt_uid", "srcip", "sport", "dstip", "dsport", "protocol_m",
            "sttl", "total_len", "payload_orig_len", "stime",
            "label_12", "y_12", "label_5", "y_5", "key_canon_str",
        ])
        raw_arr = np.zeros((0, max_bytes), dtype=np.uint8)
        freq_arr = np.zeros((0, 256), dtype=np.float32)

    report = {
        "n_raw_rows": int(n_raw_total),
        "n_clean_rows": int(len(meta_df)),
        "n_empty_or_nan_dropped": n_empty_dropped,
        "n_invalid_hex_dropped": n_invalid_hex_dropped,
        "n_odd_nibble_trimmed": n_odd_hex_trimmed,
        "n_exact_duplicates_dropped": n_dups_dropped,
        "class_distribution_12": {k: int(v) for k, v in meta_df["label_12"].value_counts().to_dict().items()},
    }
    return meta_df, raw_arr, freq_arr, report


def clean_payload_dataframe(raw_df, max_bytes=MAX_RAW_PAYLOAD_BYTES, chunksize=PAYLOAD_CHUNK_SIZE):
    """Clean an in-memory Payload DataFrame (for dev samples and unit tests)."""
    if len(raw_df) == 0:
        return _process_payload_chunks([raw_df], max_bytes=max_bytes)

    chunks = [raw_df.iloc[i : i + chunksize] for i in range(0, len(raw_df), chunksize)]
    return _process_payload_chunks(chunks, max_bytes=max_bytes)


def clean_payload_csv_streaming(csv_path, chunksize=PAYLOAD_CHUNK_SIZE, max_bytes=MAX_RAW_PAYLOAD_BYTES):
    """Stream and clean the 5.5 GB ACI-IoT-2023-Payload.csv file without running out of RAM."""
    chunk_reader = pd.read_csv(
        csv_path,
        chunksize=chunksize,
        dtype={
            "srcip": "string",
            "sport": "object",
            "dstip": "string",
            "dsport": "object",
            "protocol_m": "object",
            "payload": "object",
            "label": "string",
        },
        low_memory=False,
    )
    return _process_payload_chunks(chunk_reader, max_bytes=max_bytes)
