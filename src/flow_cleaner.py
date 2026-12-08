"""
flow_cleaner.py — Stage P1: Cleaning the Flow CSV (ACI-IoT-2023.csv)
====================================================================
Each step is written as a clear, separate helper function:
  1. Strip hidden spaces in column headers and text cells
  2. Fix mixed dd/mm vs mm/dd timestamps and convert EDT -> UTC seconds
  3. Replace +Inf / -Inf and negative overflows with NaN (NO imputation yet!)
  4. Drop useless constant (zero-variance) columns
  5. Remove exact duplicate rows and handle conflicting labels
  6. Sort rows deterministically, assign flow_uid, and downcast to float32
"""

import re

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_EXCLUDED_SHORTCUT_COLUMNS,
    FLOW_DURATION_TO_SEC,
    FORBIDDEN_FLOW_COLUMNS,
    INTERNAL_BOOKKEEPING_COLUMNS,
    PROTOCOL_NAME_TO_NUM,
    RECORDING_TZ,
    VALID_END_LOCAL,
    VALID_START_LOCAL,
)
from src.label_taxonomy import map_dual_labels


# ---------------------------------------------------------------------------
# Protocol Normalization Helper (also reused by payload_cleaner.py & linker.py)
# ---------------------------------------------------------------------------
def normalize_protocol_value(val):
    """Turn '6.0', 'TCP', or 6 into integer 6 (TCP); returns -1 if unknown."""
    if pd.isna(val):
        return -1

    text = str(val).strip().lower()
    if not text:
        return -1

    # Remove trailing '.0' caused by pandas float conversion
    if text.endswith(".0"):
        text = text[:-2]

    # Check known protocol names like 'tcp', 'udp', 'icmp'
    if text in PROTOCOL_NAME_TO_NUM:
        return PROTOCOL_NAME_TO_NUM[text]

    # Otherwise try parsing as an integer
    try:
        return int(round(float(text)))
    except ValueError:
        return -1


def normalize_protocol_series(series):
    """Apply normalize_protocol_value to an entire pandas Series."""
    mapping = {val: normalize_protocol_value(val) for val in series.unique()}
    return series.map(mapping).fillna(-1).astype(np.int16)


# ---------------------------------------------------------------------------
# Step P1.2: Timestamp Disambiguation (EDT -> UTC Unix Epoch Seconds)
# ---------------------------------------------------------------------------
_CANDIDATE_DATE_FORMATS = (
    # Day-first formats (dd/mm/yyyy)
    "%d/%m/%Y %I:%M:%S %p",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %I:%M:%S.%f %p",
    "%d/%m/%Y %H:%M:%S.%f",
    "%d-%m-%Y %I:%M:%S %p",
    "%d-%m-%Y %H:%M:%S",
    # Month-first formats (mm/dd/yyyy)
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %I:%M:%S.%f %p",
    "%m/%d/%Y %H:%M:%S.%f",
    "%m-%d-%Y %I:%M:%S %p",
    "%m-%d-%Y %H:%M:%S",
    # Standard ISO formats (yyyy-mm-dd)
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    # Swapped ISO formats (yyyy-dd-mm) — in ACI-IoT-2023 v7, Nov 1-3 appear as
    # '2023-01-11', '2023-02-11', '2023-03-11' due to upstream dd/mm -> mm/dd serialization
    "%Y-%d-%m %H:%M:%S",
    "%Y-%d-%m %H:%M:%S.%f",
)


def parse_aci_flow_timestamps(
    ts_series,
    tz_name=RECORDING_TZ,
    valid_start_local=VALID_START_LOCAL,
    valid_end_local=VALID_END_LOCAL,
):
    """Parse mixed dd/mm and mm/dd EDT timestamps into float64 UTC epoch seconds.

    Why this works:
      The dataset was recorded Oct 30 - Nov 3, 2023.
      If a date like '01/11/2023' is parsed with the wrong order, it becomes
      Jan 11, 2023 — which is OUTSIDE [Oct 29, Nov 5]. So checking the valid
      recording window automatically picks the 100% right date format!
    """
    valid_start = pd.Timestamp(valid_start_local, tz=tz_name)
    valid_end = pd.Timestamp(valid_end_local, tz=tz_name)

    cleaned_text = ts_series.astype(str).str.strip()
    unique_strings = pd.Index(cleaned_text.unique())

    # Store the matched timestamp for each unique string
    parsed_result = pd.Series(pd.NaT, index=unique_strings, dtype=f"datetime64[ns, {tz_name}]")
    remaining = unique_strings

    # Try each candidate date format on the still-unparsed strings
    for fmt in _CANDIDATE_DATE_FORMATS:
        if len(remaining) == 0:
            break

        naive_dates = pd.to_datetime(remaining, format=fmt, errors="coerce")
        valid_mask = naive_dates.notna()
        if not valid_mask.any():
            continue

        matched_keys = remaining[valid_mask]
        localized = (
            pd.Series(naive_dates[valid_mask], index=matched_keys)
            .dt.tz_localize(tz_name, ambiguous="NaT", nonexistent="shift_forward")
            .dt.as_unit("ns")
        )
        # Keep only dates that fall inside the real Oct 29 - Nov 5 recording window
        in_window = (localized >= valid_start) & (localized <= valid_end)
        accepted = localized[in_window]
        if len(accepted) > 0:
            parsed_result.loc[accepted.index] = accepted
            remaining = parsed_result.index[parsed_result.isna()]

    if parsed_result.isna().any():
        bad_samples = list(parsed_result.index[parsed_result.isna()][:5])
        raise ValueError(
            f"Could not parse {int(parsed_result.isna().sum())} timestamps inside "
            f"[{valid_start_local}, {valid_end_local}]. Examples: {bad_samples}"
        )

    # Convert America/New_York (EDT, UTC-4) -> UTC -> float64 seconds since 1970
    utc_nanoseconds = parsed_result.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64")
    epoch_lookup = (utc_nanoseconds.astype(np.float64) / 1e9).to_dict()
    return cleaned_text.map(epoch_lookup).astype(np.float64)


# ---------------------------------------------------------------------------
# Step P1.3 Helper: Identify columns that physically cannot be negative
# ---------------------------------------------------------------------------
def _should_be_non_negative(col_name):
    """Return True for timers/lengths/counts where negative values mean a CICFlowMeter bug."""
    lower = col_name.lower()
    # Note: CICFlowMeter legitimately puts -1 in 'Init Win Bytes' when there are 0 backward packets
    if "init win" in lower or "win_byts" in lower:
        return False

    non_negative_words = (
        "duration", "total fwd", "total bwd", "total length", "packet length",
        "flow bytes/s", "flow packets/s", "packets/s", "iat", "header length",
        "flag count", "flags", "average packet size", "segment size",
        "bulk", "subflow", "active", "idle", "act data pkts",
    )
    return any(word in lower for word in non_negative_words)


# ---------------------------------------------------------------------------
# Main Stage P1 Function: clean_flows
# ---------------------------------------------------------------------------
def clean_flows(raw_df, conflict_policy="drop"):
    """Clean raw ACI-IoT-2023.csv flows (Steps P1.1 to P1.6 + P2 labels).

    IMPORTANT: Missing values (NaN) are NOT imputed here!
    We impute NaNs ONLY AFTER splitting into train/val/test (Stage P5a) to prevent leakage.
    """
    if conflict_policy not in {"drop", "flag"}:
        raise ValueError("conflict_policy must be 'drop' or 'flag'.")

    df = raw_df.copy()
    n_raw = len(df)

    # --- Step P1.1: Strip extra spaces from column headers and text columns ---
    df.columns = [re.sub(r"\s+", " ", str(c).strip()) for c in df.columns]
    for text_col in ("Label", "Connection Type", "Src IP", "Dst IP", "Flow ID"):
        if text_col in df.columns:
            df[text_col] = df[text_col].astype(str).str.strip()

    for required_col in ("Label", "Timestamp", "Flow Duration"):
        if required_col not in df.columns:
            raise KeyError(f"Missing required column '{required_col}' in Flow CSV.")

    # --- Step P2: Map raw labels to 12 fine classes & 5 macro categories ---
    labels_df = map_dual_labels(df["Label"])
    df["label_12"] = labels_df["label_12"]
    df["y_12"] = labels_df["y_12"]
    df["label_5"] = labels_df["label_5"]
    df["y_5"] = labels_df["y_5"]

    # Clean Protocol and Port numbers
    if "Protocol" in df.columns:
        df["Protocol"] = normalize_protocol_series(df["Protocol"])
    for port_col in ("Src Port", "Dst Port"):
        if port_col in df.columns:
            df[port_col] = pd.to_numeric(df[port_col], errors="coerce").fillna(0).round().astype(np.int32)

    # --- Step P1.2: Parse EDT timestamps -> float64 UTC epoch start & end ---
    df["t_start_utc"] = parse_aci_flow_timestamps(df["Timestamp"])
    flow_dur_us = pd.to_numeric(df["Flow Duration"], errors="coerce")
    df["is_zero_duration"] = (flow_dur_us == 0).astype(np.int8)

    # t_end = t_start + duration_in_seconds (keep float64 so microsecond precision is not lost!)
    duration_sec = np.maximum(flow_dur_us.fillna(0.0).to_numpy(dtype=np.float64), 0.0) / FLOW_DURATION_TO_SEC
    df["t_end_utc"] = (df["t_start_utc"] + duration_sec).astype(np.float64)

    # Find all numerical statistical columns (skip metadata & targets)
    skip_cols = (
        set(FORBIDDEN_FLOW_COLUMNS)
        | set(DEFAULT_EXCLUDED_SHORTCUT_COLUMNS)
        | set(INTERNAL_BOOKKEEPING_COLUMNS)
        | {"Protocol", "Dst Port", "is_zero_duration"}
    )
    stat_cols = [c for c in df.columns if c not in skip_cols]

    # --- Step P1.3: Replace +Inf / -Inf and illegal negative overflows with NaN ---
    n_inf_replaced = 0
    n_neg_replaced = 0
    for col in stat_cols:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)

        # Replace +Inf and -Inf with NaN
        inf_mask = np.isinf(values)
        n_inf_replaced += int(inf_mask.sum())
        values[inf_mask] = np.nan

        # Replace negative overflow bugs in non-negative columns with NaN
        if _should_be_non_negative(col):
            neg_mask = (~np.isnan(values)) & (values < 0.0)
            n_neg_replaced += int(neg_mask.sum())
            values[neg_mask] = np.nan

        df[col] = values

    # --- Step P1.4: Drop constant columns (columns with only 1 unique value) ---
    dropped_constant_cols = [col for col in stat_cols if df[col].nunique(dropna=True) <= 1]
    if dropped_constant_cols:
        df = df.drop(columns=dropped_constant_cols)
        stat_cols = [c for c in stat_cols if c not in dropped_constant_cols]

    # --- Step P1.5: Remove exact duplicate rows & handle conflicting labels ---
    feature_cols_for_dedup = [c for c in (["Protocol", "Dst Port"] + stat_cols) if c in df.columns]

    # Exact duplicates: same features AND same label -> keep first copy
    is_dup = df.duplicated(subset=feature_cols_for_dedup + ["y_12"], keep="first")
    dropped_dups_by_class = df.loc[is_dup, "label_12"].value_counts().to_dict()
    df = df.loc[~is_dup].copy()
    n_dups_dropped = int(is_dup.sum())

    # Conflicting labels: identical features but DIFFERENT labels (label noise)
    n_conflicting = 0
    conflict_pairs = {}
    if feature_cols_for_dedup:
        # Temporarily fill NaN with a dummy number just so we can group identical feature rows
        group_key = pd.util.hash_pandas_object(df[feature_cols_for_dedup].fillna(-999999999.125), index=False)
        labels_per_group = df.groupby(group_key)["y_12"].transform("nunique")
        is_conflict = labels_per_group > 1
        n_conflicting = int(is_conflict.sum())

        if n_conflicting > 0:
            conflict_rows = df.loc[is_conflict, ["label_12"]].assign(gid=group_key[is_conflict])
            for _, grp in conflict_rows.groupby("gid"):
                pair = " <-> ".join(sorted(grp["label_12"].unique()))
                conflict_pairs[pair] = conflict_pairs.get(pair, 0) + len(grp)

        if conflict_policy == "drop" and n_conflicting > 0:
            df = df.loc[~is_conflict].copy()
            df["is_ambiguous_label"] = np.int8(0)
        else:
            df["is_ambiguous_label"] = is_conflict.astype(np.int8)
    else:
        df["is_ambiguous_label"] = np.int8(0)

    # --- Step P1.6: Sort deterministically, assign flow_uid, downcast to float32 ---
    sort_cols = [c for c in ("t_start_utc", "Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol") if c in df.columns]
    df = df.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)
    df["flow_uid"] = np.arange(len(df), dtype=np.int32)

    for col in stat_cols:
        df[col] = df[col].astype(np.float32)

    # Build a clean summary dictionary for preprocess_report.json
    report = {
        "n_raw_rows": int(n_raw),
        "n_clean_rows": int(len(df)),
        "n_inf_replaced_with_nan": n_inf_replaced,
        "n_negative_overflow_replaced_with_nan": n_neg_replaced,
        "n_zero_duration_flows": int(df["is_zero_duration"].sum()),
        "dropped_constant_columns": dropped_constant_cols,
        "n_exact_duplicates_dropped": n_dups_dropped,
        "exact_duplicates_dropped_by_class": {k: int(v) for k, v in dropped_dups_by_class.items()},
        "n_conflicting_label_rows_detected": n_conflicting,
        "conflict_policy_applied": conflict_policy,
        "conflicting_label_pairs": conflict_pairs,
        "active_statistical_feature_count": len(stat_cols),
        "class_distribution_12": {k: int(v) for k, v in df["label_12"].value_counts().to_dict().items()},
    }
    return df, report
