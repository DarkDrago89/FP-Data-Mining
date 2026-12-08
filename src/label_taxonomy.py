"""
label_taxonomy.py — Stage P2: Standardizing Attack Labels
=========================================================
Converts messy raw label text (like '  ARP Poisoning ' or 'port_scan') into:
  - 12 fine-grained classes (`y_12`: 0..11)
  - 5 macro categories (`y_5`: 0..4)
Also provides safety helpers for super-rare classes like ARP Spoofing.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# 12 fine-grained classes (index = class ID)
FINE_CLASSES_12 = (
    "Benign",              # 0
    "Ping Sweep",          # 1
    "Port Scan",           # 2
    "OS Scan",             # 3
    "Vulnerability Scan",  # 4
    "ICMP Flood",          # 5
    "Slowloris",           # 6
    "SYN Flood",           # 7
    "UDP Flood",           # 8
    "DNS Flood",           # 9
    "Dictionary Attack",   # 10
    "ARP Spoofing",        # 11
)

# 5 broad macro categories (index = category ID)
MACRO_CATEGORIES_5 = (
    "Benign",       # 0
    "Recon",        # 1
    "DoS",          # 2
    "Brute Force",  # 3
    "Spoofing",     # 4
)

# Quick lookup dictionaries (name <-> ID)
LABEL_12_TO_ID = {name: i for i, name in enumerate(FINE_CLASSES_12)}
ID_TO_LABEL_12 = {i: name for i, name in enumerate(FINE_CLASSES_12)}

LABEL_5_TO_ID = {name: i for i, name in enumerate(MACRO_CATEGORIES_5)}
ID_TO_LABEL_5 = {i: name for i, name in enumerate(MACRO_CATEGORIES_5)}

# Which 5-class macro category each of the 12 attacks belongs to
FINE_TO_MACRO_NAME = {
    "Benign": "Benign",
    "Ping Sweep": "Recon",
    "Port Scan": "Recon",
    "OS Scan": "Recon",
    "Vulnerability Scan": "Recon",
    "ICMP Flood": "DoS",
    "Slowloris": "DoS",
    "SYN Flood": "DoS",
    "UDP Flood": "DoS",
    "DNS Flood": "DoS",
    "Dictionary Attack": "Brute Force",
    "ARP Spoofing": "Spoofing",
}

FINE_ID_TO_MACRO_ID = {
    LABEL_12_TO_ID[fine]: LABEL_5_TO_ID[macro]
    for fine, macro in FINE_TO_MACRO_NAME.items()
}

# Common spelling variations seen in ACI-IoT-2023 CSV files
RAW_LABEL_ALIASES = {
    "benign": "Benign",
    "normal": "Benign",
    "benign traffic": "Benign",
    "ping sweep": "Ping Sweep",
    "pingsweep": "Ping Sweep",
    "icmp ping sweep": "Ping Sweep",
    "port scan": "Port Scan",
    "portscan": "Port Scan",
    "nmap port scan": "Port Scan",
    "os scan": "OS Scan",
    "osscan": "OS Scan",
    "os fingerprinting": "OS Scan",
    "vulnerability scan": "Vulnerability Scan",
    "vuln scan": "Vulnerability Scan",
    "nse scan": "Vulnerability Scan",
    "icmp flood": "ICMP Flood",
    "icmpflood": "ICMP Flood",
    "dos icmp flood": "ICMP Flood",
    "slowloris": "Slowloris",
    "dos slowloris": "Slowloris",
    "http slowloris": "Slowloris",
    "syn flood": "SYN Flood",
    "synflood": "SYN Flood",
    "dos syn flood": "SYN Flood",
    "tcp syn flood": "SYN Flood",
    "udp flood": "UDP Flood",
    "udpflood": "UDP Flood",
    "dos udp flood": "UDP Flood",
    "dns flood": "DNS Flood",
    "dnsflood": "DNS Flood",
    "dos dns flood": "DNS Flood",
    "dictionary attack": "Dictionary Attack",
    "dictionary brute force": "Dictionary Attack",
    "brute force": "Dictionary Attack",
    "hydra brute force": "Dictionary Attack",
    "arp spoofing": "ARP Spoofing",
    "arp poisoning": "ARP Spoofing",
    "arpspoofing": "ARP Spoofing",
    "mitm arp spoofing": "ARP Spoofing",
}


def _clean_text(raw_label):
    """Lowercase text and turn underscores/hyphens/extra spaces into single spaces."""
    if pd.isna(raw_label):
        return ""
    text = str(raw_label).strip().lower()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def canonicalize_label_12(raw_label):
    """Convert one raw label string into its official 12-class name."""
    cleaned = _clean_text(raw_label)
    if cleaned not in RAW_LABEL_ALIASES:
        raise ValueError(
            f"Unknown label {raw_label!r}. Add it to RAW_LABEL_ALIASES in src/label_taxonomy.py."
        )
    return RAW_LABEL_ALIASES[cleaned]


def map_dual_labels(raw_series):
    """Map an entire pandas Series of raw labels into 4 clean columns: label_12, y_12, label_5, y_5."""
    if raw_series.isna().any():
        raise ValueError(f"Found {int(raw_series.isna().sum())} missing (NaN) labels.")

    # Map unique values first (much faster than looping over 1.2 million rows)
    unique_to_clean = {}
    for val in raw_series.unique():
        unique_to_clean[val] = canonicalize_label_12(val)

    label_12 = raw_series.map(unique_to_clean)
    y_12 = label_12.map(LABEL_12_TO_ID).astype(np.int8)
    label_5 = label_12.map(FINE_TO_MACRO_NAME)
    y_5 = label_5.map(LABEL_5_TO_ID).astype(np.int8)

    return pd.DataFrame(
        {"label_12": label_12, "y_12": y_12, "label_5": label_5, "y_5": y_5},
        index=raw_series.index,
    )


def fine_ids_to_macro_ids(y_12):
    """Convert an array of 12-class IDs (0..11) into 5-class macro IDs (0..4)."""
    y_arr = np.asarray(y_12, dtype=np.int64)
    lookup_table = np.array([FINE_ID_TO_MACRO_ID[i] for i in range(len(FINE_CLASSES_12))], dtype=np.int8)
    return lookup_table[y_arr]


def audit_minority_policy(y_12):
    """Check how many rows each class has and assign the safe splitting policy (P2.2)."""
    counts = pd.Series(y_12).value_counts().to_dict()
    summary = {}
    for cls_id, cls_name in ID_TO_LABEL_12.items():
        n = int(counts.get(cls_id, 0))
        if n >= 10:
            policy = "standard_stratified"
        elif n >= 3:
            policy = "deterministic_min_1_per_split"
        elif n >= 1:
            policy = "exclude_below_3_samples"
        else:
            policy = "absent_in_modality"
        summary[cls_name] = {"class_id": cls_id, "count": n, "policy": policy}
    return summary


def safe_smote_k_neighbors(n_class_train, default_k=5):
    """Pick a safe k_neighbors for SMOTE so tiny classes do not crash."""
    if n_class_train < 2:
        return None  # Cannot run SMOTE on 1 sample
    return min(default_k, n_class_train - 1)


def build_label_map_payload():
    """Create a JSON-friendly dictionary describing all label mappings."""
    return {
        "fine_classes_12": {str(i): name for i, name in ID_TO_LABEL_12.items()},
        "label_12_to_id": LABEL_12_TO_ID,
        "macro_categories_5": {str(i): name for i, name in ID_TO_LABEL_5.items()},
        "label_5_to_id": LABEL_5_TO_ID,
        "fine_to_macro_name": FINE_TO_MACRO_NAME,
        "fine_id_to_macro_id": {str(k): v for k, v in FINE_ID_TO_MACRO_ID.items()},
        "raw_aliases": RAW_LABEL_ALIASES,
    }


def save_label_map(path):
    """Save label_map.json to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(build_label_map_payload(), f, indent=2, ensure_ascii=False)


def load_label_map(path):
    """Read label_map.json from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
