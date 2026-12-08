"""
config.py (Project Settings & Folder Paths)
===========================================
This file holds all shared settings (random seed, split ratios, column lists,
and folder paths) in ONE place so every team member uses the exact same rules.
"""

import os
from dataclasses import dataclass
from pathlib import Path

# 1. Reproducibility & Train / Validation / Test Split Ratios
RANDOM_STATE = 42  # Fixed seed so everyone gets the exact same split

TRAIN_RATIO = 0.70  # 70% for training models
VAL_RATIO = 0.15    # 15% for tuning & choosing the best model
TEST_RATIO = 0.15   # 15% LOCKED until final evaluation (Scenario S6)

# Inside the 70% Train set, we also prepare sub-splits for Stacking (Scenario S4):
OOF_N_SPLITS = 5                     # 5-fold cross-validation for Flow stacking
BYTESTACK_D1_FRAC_OF_TRAIN = 50 / 70 # ~50% of total data (D1) for base CNNs, ~20% (D2) for meta-learner

# 2. ACI-IoT-2023 Dataset Recording Details
# The dataset was recorded Oct 30 - Nov 3, 2023 at West Point, NY (EDT = UTC-4).
RECORDING_TZ = "America/New_York"
VALID_START_LOCAL = "2023-10-29 00:00:00"
VALID_END_LOCAL = "2023-11-05 00:00:00"

# CICFlowMeter stores Flow Duration in microseconds (1 second = 1,000,000 us)
FLOW_DURATION_TO_SEC = 1_000_000.0

# Time tolerance when matching packets to flows (Stage P3)
LINK_DELTA_SEC = 1.0
# Group unlinked packets into 60-second windows so same-session packets stay in one split (Stage P4)
UNLINKED_SESSION_BUCKET_SEC = 60.0

# 3. Payload Settings (Stages P1', P5b, P5c)
PAYLOAD_CHUNK_SIZE = 100_000          # Read 100k rows at a time to keep RAM low
MAX_RAW_PAYLOAD_BYTES = 1024          # Save first 1024 bytes of each packet
PAYLOAD_LENGTH_PRESETS = (32, 64, 256, 784, 1024)
PAYLOAD_2D_SHAPES = {
    256: (16, 16),
    784: (28, 28),
    1024: (32, 32),
}
BYTESTACK_IMAGE_SHAPE = (16, 16)
K_MAX_PKTS_PER_FLOW = 5                     # Max packets aggregated per flow in S5
DEFAULT_BENIGN_PAYLOAD_TRAIN_CAP = 50_000

# 4. Anti-Leakage Column Lists
# NEVER use these columns as model features!
# Why? All attacks came from 1 attacker laptop, so models would just memorize IPs/timestamps.
FORBIDDEN_FLOW_COLUMNS = frozenset({
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Src Port",
    "Timestamp",
})

# Excluded by default because wired/wireless can act as a lab shortcut (audited in EDA & S2)
DEFAULT_EXCLUDED_SHORTCUT_COLUMNS = frozenset({"Connection Type"})

# Helper/target columns created during preprocessing (not input features X)
INTERNAL_BOOKKEEPING_COLUMNS = frozenset({
    "flow_uid", "pkt_uid", "Label", "label", "label_12", "label_5",
    "y_12", "y_5", "t_start_utc", "t_end_utc", "stime", "split",
    "oof_fold", "bytestack_subsplit", "has_payload", "n_linked_pkts",
    "is_ambiguous_label", "key_canon_str",
})

# Compact 6 IPFIX flow features from Kiflay et al. (2024) for Scenario S2-F1
IPFIX_COMPACT_6_FEATURES = (
    "Flow Duration",
    "Total Fwd Packet",
    "Total Bwd packets",
    "Total Length of Fwd Packet",
    "Total Length of Bwd Packet",
    "Flow Bytes/s",
)

# Standard internet protocol numbers (IANA)
PROTOCOL_NAME_TO_NUM = {
    "icmp": 1,
    "igmp": 2,
    "tcp": 6,
    "udp": 17,
    "ipv6": 41,
    "gre": 47,
    "esp": 50,
    "icmpv6": 58,
    "ospf": 89,
    "sctp": 132,
}

# Raw CSV filenames on Kaggle
RAW_FLOW_FILENAME = "ACI-IoT-2023.csv"
RAW_PAYLOAD_FILENAME = "ACI-IoT-2023-Payload.csv"


# 5. Automatic Folder Detection (Laptop vs Kaggle)
def is_kaggle_env():
    """Return True if this code is running inside a Kaggle Notebook."""
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/input").exists()


@dataclass(frozen=True)
class ProjectPaths:
    """Stores all folder paths used by the project."""
    root_dir: Path
    raw_dir: Path
    dev_dir: Path
    artifacts_dir: Path
    results_dir: Path
    models_dir: Path

    @property
    def raw_flow_csv(self):
        return self.raw_dir / RAW_FLOW_FILENAME

    @property
    def raw_payload_csv(self):
        return self.raw_dir / RAW_PAYLOAD_FILENAME


def resolve_paths(root_dir=None, raw_dir=None, artifacts_dir=None):
    """Automatically find the right folders whether running on your laptop or Kaggle."""
    repo_root = root_dir or Path(__file__).resolve().parent.parent

    if is_kaggle_env():
        kaggle_input = Path("/kaggle/input")
        kaggle_working = Path("/kaggle/working")

        # Auto-find the raw CSV folder inside /kaggle/input
        if raw_dir is None and kaggle_input.exists():
            found_raw = list(kaggle_input.rglob(RAW_FLOW_FILENAME))
            raw_dir = found_raw[0].parent if found_raw else kaggle_input

        # Auto-find the preprocessed artifacts folder if already mounted in /kaggle/input
        if artifacts_dir is None:
            found_prep = list(kaggle_input.rglob("splits.parquet")) if kaggle_input.exists() else []
            artifacts_dir = found_prep[0].parent if found_prep else (kaggle_working / "artifacts")

        return ProjectPaths(
            root_dir=repo_root,
            raw_dir=raw_dir or kaggle_input,
            dev_dir=kaggle_working / "dev_sample",
            artifacts_dir=artifacts_dir,
            results_dir=kaggle_working / "results",
            models_dir=kaggle_working / "models",
        )

    # Local laptop paths
    return ProjectPaths(
        root_dir=repo_root,
        raw_dir=raw_dir or (repo_root / "data" / "raw"),
        dev_dir=repo_root / "data" / "dev",
        artifacts_dir=artifacts_dir or (repo_root / "artifacts"),
        results_dir=repo_root / "results",
        models_dir=repo_root / "models",
    )
