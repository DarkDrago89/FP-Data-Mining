"""
flow_features.py — Stage P5a & Scenario S2: Flow Feature Engineering
====================================================================
Prepares the tabular Flow features AFTER splitting into train/val/test.
Anti-Leakage Rule:
  Call `.fit(flows_train)` ONLY on the training set!
  Then call `.transform(flows_val)` and `.transform(flows_test)`.
"""

import numpy as np
import pandas as pd
from imblearn.over_sampling import BorderlineSMOTE, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    DEFAULT_EXCLUDED_SHORTCUT_COLUMNS,
    FORBIDDEN_FLOW_COLUMNS,
    INTERNAL_BOOKKEEPING_COLUMNS,
    IPFIX_COMPACT_6_FEATURES,
    RANDOM_STATE,
)
from src.label_taxonomy import safe_smote_k_neighbors


def signed_log1p(values):
    """Shrink huge skewed numbers safely: sign(x) * ln(1 + |x|). Works on 0 and negatives too."""
    return np.sign(values) * np.log1p(np.abs(values))


class FlowFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Turns a cleaned Flow DataFrame into a ready-to-train NumPy feature matrix.

    Two modes:
      - scale_mode='tree'   -> For Decision Tree, Random Forest, XGBoost, LightGBM (no scaling needed).
      - scale_mode='scaled' -> For Logistic Regression, KNN, MLP, PCA (adds signed_log1p + StandardScaler).
    """

    def __init__(
        self,
        scale_mode="tree",
        top_k_ports=15,
        skew_threshold=2.0,
        include_dst_port=True,
        include_connection_type=False,
    ):
        self.scale_mode = scale_mode
        self.top_k_ports = top_k_ports
        self.skew_threshold = skew_threshold
        self.include_dst_port = include_dst_port
        self.include_connection_type = include_connection_type

    def _get_numeric_feature_columns(self, df):
        """Return statistical numeric columns while skipping IPs, IDs, targets, and shortcuts."""
        skip = (
            set(FORBIDDEN_FLOW_COLUMNS)
            | set(INTERNAL_BOOKKEEPING_COLUMNS)
            | {"Protocol", "Dst Port", "is_zero_duration", "Connection Type"}
        )
        if not self.include_connection_type:
            skip |= set(DEFAULT_EXCLUDED_SHORTCUT_COLUMNS)
        return [col for col in df.columns if col not in skip]

    def fit(self, X, y=None):
        """Learn medians, top ports, skewness, and scaling stats strictly from TRAIN data."""
        if self.scale_mode not in {"tree", "scaled"}:
            raise ValueError("scale_mode must be 'tree' or 'scaled'.")

        self.numeric_cols_ = self._get_numeric_feature_columns(X)
        self.has_protocol_ = "Protocol" in X.columns
        self.has_dst_port_ = self.include_dst_port and ("Dst Port" in X.columns)
        self.has_zero_dur_flag_ = "is_zero_duration" in X.columns
        self.has_conn_type_ = self.include_connection_type and ("Connection Type" in X.columns)

        # Step 1: Learn Train median & check which numeric columns are heavily skewed
        self.medians_ = {}
        self.skewed_cols_ = set()
        imputed_train = np.zeros((len(X), len(self.numeric_cols_)), dtype=np.float64)

        for i, col in enumerate(self.numeric_cols_):
            col_series = pd.to_numeric(X[col], errors="coerce")
            med = float(col_series.median()) if col_series.notna().any() else 0.0
            self.medians_[col] = med

            filled = col_series.fillna(med).to_numpy(dtype=np.float64)
            imputed_train[:, i] = filled

            if len(filled) > 2 and np.std(filled) > 0:
                skew_val = float(pd.Series(filled).skew())
                if np.isfinite(skew_val) and abs(skew_val) > self.skew_threshold:
                    self.skewed_cols_.add(col)

        # Step 2: Learn the top-K most frequent Dst Ports in Train
        if self.has_dst_port_ and self.top_k_ports > 0:
            ports = pd.to_numeric(X["Dst Port"], errors="coerce").fillna(-1).astype(int)
            self.top_ports_ = [int(p) for p in ports.value_counts().head(self.top_k_ports).index]
        else:
            self.top_ports_ = []

        # Step 3 (Optional S2-Ablation only): Connection Type categories
        if self.has_conn_type_:
            self.conn_categories_ = sorted(X["Connection Type"].astype(str).str.strip().str.lower().unique())
        else:
            self.conn_categories_ = []

        # Step 4: If scale_mode == 'scaled', fit StandardScaler on log-transformed Train columns
        if self.scale_mode == "scaled" and len(self.numeric_cols_) > 0:
            for i, col in enumerate(self.numeric_cols_):
                if col in self.skewed_cols_:
                    imputed_train[:, i] = signed_log1p(imputed_train[:, i])
            self.scaler_ = StandardScaler()
            self.scaler_.fit(imputed_train)
        else:
            self.scaler_ = None

        self.feature_names_out_ = self._list_output_names()
        return self

    def _list_output_names(self):
        names = list(self.numeric_cols_)
        if self.has_zero_dur_flag_:
            names.append("is_zero_duration")
        if self.has_protocol_:
            names.extend(["proto_tcp", "proto_udp", "proto_icmp", "proto_other"])
        if self.has_dst_port_:
            names.extend(["port_well_known", "port_registered", "port_ephemeral"])
            for p in self.top_ports_:
                names.append(f"port_top_{p}")
            if self.top_ports_:
                names.append("port_top_other")
        if self.has_conn_type_:
            for cat in self.conn_categories_:
                names.append(f"conn_type_{cat}")
        return names

    def transform(self, X):
        """Apply the Train-fitted medians, one-hot encoders, and scaler to any split."""
        feature_blocks = []

        # 1) Numeric statistical features
        if self.numeric_cols_:
            num_matrix = np.zeros((len(X), len(self.numeric_cols_)), dtype=np.float64)
            for i, col in enumerate(self.numeric_cols_):
                vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
                vals[np.isinf(vals)] = np.nan
                vals[np.isnan(vals)] = self.medians_[col]
                if self.scale_mode == "scaled" and col in self.skewed_cols_:
                    vals = signed_log1p(vals)
                num_matrix[:, i] = vals

            if self.scale_mode == "scaled" and self.scaler_ is not None:
                num_matrix = self.scaler_.transform(num_matrix)
            feature_blocks.append(num_matrix.astype(np.float32))

        # 2) Zero-duration indicator flag
        if self.has_zero_dur_flag_:
            flag = pd.to_numeric(X["is_zero_duration"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
            feature_blocks.append(flag.reshape(-1, 1))

        # 3) Protocol One-Hot (TCP=6, UDP=17, ICMP=1, Other)
        if self.has_protocol_:
            proto = pd.to_numeric(X["Protocol"], errors="coerce").fillna(-1).to_numpy(dtype=int)
            feature_blocks.append(np.column_stack([
                (proto == 6).astype(np.float32),
                (proto == 17).astype(np.float32),
                (proto == 1).astype(np.float32),
                (~np.isin(proto, [6, 17, 1])).astype(np.float32),
            ]))

        # 4) Dst Port domain encoding (IANA ranges + Top-K train ports)
        if self.has_dst_port_:
            port = pd.to_numeric(X["Dst Port"], errors="coerce").fillna(-1).to_numpy(dtype=int)
            port_cols = [
                ((port >= 0) & (port <= 1023)).astype(np.float32),        # Well-known
                ((port >= 1024) & (port <= 49151)).astype(np.float32),    # Registered
                (port >= 49152).astype(np.float32),                       # Ephemeral
            ]
            if self.top_ports_:
                for tp in self.top_ports_:
                    port_cols.append((port == tp).astype(np.float32))
                port_cols.append((~np.isin(port, self.top_ports_)).astype(np.float32))
            feature_blocks.append(np.column_stack(port_cols))

        # 5) Optional Connection Type (only when running S2-Ablation)
        if self.has_conn_type_:
            ct = X["Connection Type"].astype(str).str.strip().str.lower().to_numpy()
            if self.conn_categories_:
                feature_blocks.append(np.column_stack([(ct == c).astype(np.float32) for c in self.conn_categories_]))

        if not feature_blocks:
            return np.zeros((len(X), 0), dtype=np.float32)
        return np.hstack(feature_blocks).astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


class ColumnNameSubsetSelector(BaseEstimator, TransformerMixin):
    """Picks a fixed list of column names (used for S2-F1: Kiflay's 6 IPFIX features)."""

    def __init__(self, feature_names_all, target_names):
        self.feature_names_all = feature_names_all
        self.target_names = target_names

    def fit(self, X, y=None):
        name_to_idx = {name: i for i, name in enumerate(self.feature_names_all)}
        self.selected_indices_ = [name_to_idx[t] for t in self.target_names if t in name_to_idx]
        if not self.selected_indices_:
            raise ValueError(f"None of {self.target_names} were found in feature_names_all.")
        return self

    def transform(self, X):
        return X[:, self.selected_indices_]


def build_s2_feature_selector(variant, feature_names_all, k=25, random_state=RANDOM_STATE):
    """Return the Scenario S2 Factor-A feature selector: F0 (all), F1 (IPFIX-6), F2 (MI), F3 (Tree), F4 (PCA)."""
    code = variant.upper()
    k_safe = min(k, max(1, len(feature_names_all)))

    if code == "F0":
        return None
    if code == "F1":
        return ColumnNameSubsetSelector(feature_names_all, IPFIX_COMPACT_6_FEATURES)
    if code == "F2":
        return SelectKBest(lambda x, y: mutual_info_classif(x, y, random_state=random_state), k=k_safe)
    if code == "F3":
        tree_model = ExtraTreesClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=random_state)
        return SelectFromModel(tree_model, max_features=k_safe, threshold=-np.inf)
    if code == "F4":
        return PCA(n_components=0.95, svd_solver="full", random_state=random_state)

    raise ValueError(f"Unknown variant {variant!r}. Choose from F0, F1, F2, F3, F4.")


def apply_s2_imbalance_strategy(
    X_train,
    y_train,
    strategy="I0",
    majority_cap=100_000,
    minority_floor=5_000,
    use_borderline=False,
    random_state=RANDOM_STATE,
):
    """Apply Scenario S2 Factor-B imbalance handling ONLY on the Train split.

    Strategies:
      - I0: None (keep natural distribution)
      - I1: Balanced class/sample weights (no resampling)
      - I2: SMOTE / Borderline-SMOTE (safely skips 1-sample classes)
      - I3: Hybrid (undersample huge majorities + SMOTE small minorities)
    """
    code = strategy.upper()
    y_arr = np.asarray(y_train, dtype=np.int64)

    if code == "I0":
        return X_train, y_arr, np.ones(len(y_arr), dtype=np.float32)

    if code == "I1":
        weights = compute_sample_weight(class_weight="balanced", y=y_arr).astype(np.float32)
        return X_train, y_arr, weights

    if code not in {"I2", "I3"}:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose from I0, I1, I2, I3.")

    X_work, y_work = X_train, y_arr

    # For Hybrid I3: first cap huge majority classes with RandomUnderSampler
    if code == "I3":
        classes, counts = np.unique(y_work, return_counts=True)
        under_plan = {int(c): int(majority_cap) for c, cnt in zip(classes, counts) if cnt > majority_cap}
        if under_plan:
            rus = RandomUnderSampler(sampling_strategy=under_plan, random_state=random_state)
            X_work, y_work = rus.fit_resample(X_work, y_work)

    # Set aside any class with only 1 sample (SMOTE needs >= 2 samples to form neighbors)
    classes, counts = np.unique(y_work, return_counts=True)
    tiny_classes = classes[counts < 2]
    is_tiny = np.isin(y_work, tiny_classes)

    X_tiny, y_tiny = X_work[is_tiny], y_work[is_tiny]
    X_normal, y_normal = X_work[~is_tiny], y_work[~is_tiny]

    # Run SMOTE on all classes with >= 2 samples
    norm_classes, norm_counts = np.unique(y_normal, return_counts=True)
    if len(norm_classes) >= 2:
        k_safe = safe_smote_k_neighbors(int(norm_counts.min()), default_k=5)
        target_floor = min(minority_floor, int(norm_counts.max()))
        over_plan = {int(c): int(target_floor) for c, cnt in zip(norm_classes, norm_counts) if cnt < target_floor}

        if k_safe is not None and over_plan:
            smote_class = BorderlineSMOTE if (use_borderline and k_safe >= 2) else SMOTE
            smote = smote_class(sampling_strategy=over_plan, k_neighbors=k_safe, random_state=random_state)
            X_normal, y_normal = smote.fit_resample(X_normal, y_normal)

    # Put back any 1-sample classes untouched
    if len(y_tiny) > 0:
        X_out = np.vstack([X_normal, X_tiny]).astype(np.float32)
        y_out = np.concatenate([y_normal, y_tiny])
    else:
        X_out = X_normal.astype(np.float32)
        y_out = y_normal

    weights_out = compute_sample_weight(class_weight="balanced", y=y_out).astype(np.float32)
    return X_out, y_out, weights_out
