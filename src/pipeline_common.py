"""
pipeline_common.py — Utilitas bersama S3, S4, dan S5
===================================================
Isi modul ini diangkat dari notebook S3 (05_s3_single_models) agar S4 & S5 memakai
transformasi, resampling, dan protokol pelatihan yang IDENTIK dengan S2/S3:

  - FlowFeatureEngineer  : P5a dari S2 (X_tree & X_scaled), fit di train saja
  - apply_imbalance_strategy : I0/I1/I2/I3 dari S2 (Safe SMOTE aman untuk kelas 1–5 sampel)
  - to_12, macro_f1_robust   : kontrak probabilitas 12 kolom + metrik utama S3–S5
  - TabularMLP, PayloadDNN, train_torch, torch_predict_proba : model & loop PyTorch S3
"""

import time

import numpy as np
import pandas as pd
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # deploy inferensi tanpa PyTorch (mis. Streamlit Cloud): kelas torch tetap terdefinisi, tak bisa dipakai
    import types

    torch = None
    nn = types.SimpleNamespace(Module=object)
    DataLoader = TensorDataset = None
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE
from src.label_taxonomy import FINE_CLASSES_12

NUM_CLASSES = len(FINE_CLASSES_12)

# Parameter resampling pemenang S2 (docs/S2.md, Cell 2)
SMOTE_TARGET_CAP = 30_000
HYBRID_RUS_CAP = 45_000
HYBRID_SMOTE_CAP = 15_000

# Kelas dengan < 10 sampel di evaluasi tidak ikut Macro-F1 robust (ARP Spoofing hanya 1 di val)
MIN_SUPPORT = 10

# Kolom bantu dari 02_preprocessing yang BUKAN fitur model
HELPER_COLUMNS = ["oof_fold", "bytestack_subsplit", "pseudo_session_id"]


# ----------------------------------------------------------------------------- sampling
def strat_idx(y, n, min_per_class=1, cap_per_class=None, seed=RANDOM_STATE):
    """Indeks subsampel bertingkat (aman untuk kelas berisi 1 sampel; tanpa groupby.apply)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    frac = min(1.0, n / len(y))
    parts = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        k = max(min(len(idx), min_per_class), int(round(len(idx) * frac)))
        if cap_per_class is not None:
            k = min(k, cap_per_class)
        parts.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(parts))


# ----------------------------------------------------------------------------- flow features
def resolve_column_name(columns, candidates):
    norm_map = {c.lower().replace(" ", "").replace("_", ""): c for c in columns}
    for cand in candidates:
        key = cand.lower().replace(" ", "").replace("_", "")
        if key in norm_map:
            return norm_map[key]
    return None


def signed_log1p(arr):
    return np.sign(arr) * np.log1p(np.abs(arr))


class FlowFeatureEngineer(BaseEstimator, TransformerMixin):
    """P5a dari S2: X_tree (tanpa skala) & X_scaled (signed_log1p + StandardScaler), fit di train."""

    NON_FEATURE_EXACT = {
        "flow id", "src ip", "dst ip", "src port", "timestamp",
        "label", "label_12", "label_5", "y_12", "y_5",
        "flow_uid", "split", "has_payload", "n_linked_pkts",
        "t_start_utc", "t_end_utc", "is_ambiguous_label", "pseudo_session_id",
        "oof_fold", "bytestack_subsplit",
    }

    IDLE_TIMESTAMP_BUG_COLS = {"idle mean", "idle std", "idle max", "idle min"}

    def __init__(
        self,
        include_connection_type=False,
        dst_port_mode="domain",
        top_k_ports=15,
        skew_threshold=2.0,
        drop_idle_timestamp_bug=False,
    ):
        self.include_connection_type = include_connection_type
        self.dst_port_mode = dst_port_mode
        self.top_k_ports = top_k_ports
        self.skew_threshold = skew_threshold
        self.drop_idle_timestamp_bug = drop_idle_timestamp_bug

    def _normalize_protocol(self, s):
        vals = s.astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
        mapping = {"6": "tcp", "tcp": "tcp", "17": "udp", "udp": "udp", "1": "icmp", "icmp": "icmp"}
        return vals.map(lambda v: mapping.get(v, "other"))

    def _extract_feature_frame(self, df, is_fit):
        cols = df.columns.tolist()
        proto_col = resolve_column_name(cols, ["Protocol"])
        dstport_col = resolve_column_name(cols, ["Dst Port", "dsport"])
        conn_col = resolve_column_name(cols, ["Connection Type", "Connection_Type"])
        if is_fit:
            skip = {c for c in cols if c.strip().lower() in self.NON_FEATURE_EXACT}
            if getattr(self, "drop_idle_timestamp_bug", False):
                skip |= {c for c in cols if c.strip().lower() in self.IDLE_TIMESTAMP_BUG_COLS}
            skip |= {c for c in [proto_col, dstport_col, conn_col] if c is not None}
            self.base_numeric_cols_ = [c for c in cols if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
            self.proto_col_, self.dstport_col_, self.conn_col_ = proto_col, dstport_col, conn_col
            if self.dstport_col_ is not None and self.dst_port_mode == "domain":
                ports = pd.to_numeric(df[self.dstport_col_], errors="coerce").fillna(-1).astype(np.int64)
                self.top_ports_ = ports.value_counts().head(self.top_k_ports).index.tolist()
            else:
                self.top_ports_ = []
        parts = [df[self.base_numeric_cols_].astype(np.float32).reset_index(drop=True)]
        if self.proto_col_ is not None:
            p = self._normalize_protocol(df[self.proto_col_])
            parts.append(pd.DataFrame({f"proto_{k}": (p == k).astype(np.float32).to_numpy()
                                       for k in ["tcp", "udp", "icmp", "other"]}))
        if self.dstport_col_ is not None and self.dst_port_mode == "domain":
            ports = pd.to_numeric(df[self.dstport_col_], errors="coerce").fillna(-1).astype(np.int64)
            dp = {"dstport_iana_well_known": ((ports >= 0) & (ports <= 1023)).astype(np.float32).to_numpy(),
                  "dstport_iana_registered": ((ports >= 1024) & (ports <= 49151)).astype(np.float32).to_numpy(),
                  "dstport_iana_ephemeral": (ports >= 49152).astype(np.float32).to_numpy()}
            for pt in self.top_ports_:
                dp[f"dstport_top_{pt}"] = (ports == pt).astype(np.float32).to_numpy()
            dp["dstport_other"] = (~ports.isin(set(self.top_ports_))).astype(np.float32).to_numpy()
            parts.append(pd.DataFrame(dp))
        out = pd.concat(parts, axis=1)
        out.replace([np.inf, -np.inf], np.nan, inplace=True)
        return out

    def fit(self, df_tr, y=None):
        feat = self._extract_feature_frame(df_tr, is_fit=True)
        nunique = feat.nunique(dropna=True)
        self.feature_names_ = nunique[nunique > 1].index.tolist()
        feat = feat[self.feature_names_]
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(feat.to_numpy(dtype=np.float32))
        self.skewed_mask_ = np.zeros(len(self.feature_names_), dtype=bool)
        s = pd.DataFrame(X_imp, columns=self.feature_names_)
        for j, col in enumerate(self.feature_names_):
            if s[col].nunique() > 2 and abs(float(s[col].skew())) > self.skew_threshold:
                self.skewed_mask_[j] = True
        X_log = X_imp.copy()
        X_log[:, self.skewed_mask_] = signed_log1p(X_log[:, self.skewed_mask_])
        self.scaler_ = StandardScaler().fit(X_log)
        return self

    def transform_both(self, df):
        feat = self._extract_feature_frame(df, is_fit=False)[self.feature_names_]
        X_tree = self.imputer_.transform(feat.to_numpy(dtype=np.float32)).astype(np.float32)
        X_log = X_tree.copy()
        X_log[:, self.skewed_mask_] = signed_log1p(X_log[:, self.skewed_mask_])
        return X_tree, self.scaler_.transform(X_log).astype(np.float32)


def select_s2_features(feature_names, s2_cfg):
    """Indeks kolom sesuai set fitur pemenang S2 (F0 semua | F1–F3 subset nama). F4 (PCA) -> None."""
    level = s2_cfg["best_feature_level"]
    if level.startswith("F0"):
        return list(range(len(feature_names)))
    if level.startswith(("F1", "F2", "F3")):
        return [feature_names.index(c) for c in s2_cfg["selected_feature_names"] if c in feature_names]
    return None


# ----------------------------------------------------------------------------- imbalance
def safe_smote_oversample(X, y, target_cap, seed=RANDOM_STATE):
    """SMOTE yang tidak gagal pada kelas sangat kecil (1 sampel -> duplikasi, 2–5 -> k kecil)."""
    vc = pd.Series(y).value_counts()
    Xc, yc = X, y
    tiny = {int(c): min(target_cap, 6) for c, n in vc.items() if n == 1 and n < target_cap}
    if tiny:
        Xc, yc = RandomOverSampler(sampling_strategy=tiny, random_state=seed).fit_resample(Xc, yc)
        vc = pd.Series(yc).value_counts()
    for c, n in [(int(c), int(n)) for c, n in vc.items() if 2 <= n <= 5 and n < target_cap]:
        Xc, yc = SMOTE(sampling_strategy={c: target_cap}, k_neighbors=n - 1, random_state=seed).fit_resample(Xc, yc)
    vc = pd.Series(yc).value_counts()
    std = {int(c): target_cap for c, n in vc.items() if n >= 6 and n < target_cap}
    if std:
        Xc, yc = SMOTE(sampling_strategy=std, k_neighbors=5, random_state=seed).fit_resample(Xc, yc)
    return Xc.astype(np.float32), yc.astype(np.int64)


def apply_imbalance_strategy(X, y, strategy, seed=RANDOM_STATE):
    """I0 tanpa | I1 class weight (data tetap) | I2 Safe SMOTE | I3 RUS + Safe SMOTE."""
    if strategy in ("I0", "I1"):
        return X, y
    if strategy == "I2":
        return safe_smote_oversample(X, y, SMOTE_TARGET_CAP, seed)
    if strategy == "I3":
        vc = pd.Series(y).value_counts()
        rus = {int(c): HYBRID_RUS_CAP for c, n in vc.items() if n > HYBRID_RUS_CAP}
        Xr, yr = (RandomUnderSampler(sampling_strategy=rus, random_state=seed).fit_resample(X, y) if rus else (X, y))
        return safe_smote_oversample(Xr, yr, HYBRID_SMOTE_CAP, seed)
    raise ValueError(strategy)


# ----------------------------------------------------------------------------- probabilitas & metrik
def to_12(proba, classes, n_classes=NUM_CLASSES):
    """Pastikan probabilitas selalu 12 kolom berurutan FINE_CLASSES_12 (kontrak S1–S5)."""
    out = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
    for j, c in enumerate(classes):
        out[:, int(c)] = proba[:, j]
    return out


def normalize_rows(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, None)
    s = p.sum(axis=1, keepdims=True)
    return (p / np.where(s > 0, s, 1.0)).astype(np.float32)


def macro_f1_robust(y_true, y_pred, min_support=MIN_SUPPORT):
    """Rata-rata F1 hanya pada kelas yang punya >= min_support sampel di y_true."""
    y_true = np.asarray(y_true)
    labels, counts = np.unique(y_true, return_counts=True)
    keep = labels[counts >= min_support]
    if len(keep) == 0:
        return float("nan")
    return float(f1_score(y_true, y_pred, labels=keep, average="macro", zero_division=0))


def brier_multiclass(y_true, proba, n_classes=NUM_CLASSES):
    onehot = np.eye(n_classes, dtype=np.float32)[np.asarray(y_true, dtype=np.int64)]
    return float(np.mean(np.sum((np.asarray(proba, dtype=np.float32) - onehot) ** 2, axis=1)))


def fit_temperature(proba, y_true, grid=np.linspace(0.3, 3.0, 55)):
    """Temperature scaling pada log-probabilitas: cari T yang meminimalkan log-loss."""
    logp = np.log(np.clip(np.asarray(proba, dtype=np.float64), 1e-9, 1.0))
    y = np.asarray(y_true, dtype=np.int64)
    best_t, best_ll = 1.0, np.inf
    for t in grid:
        z = logp / t
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        ll = -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))
        if ll < best_ll:
            best_t, best_ll = float(t), float(ll)
    return best_t


def apply_temperature(proba, t):
    z = np.log(np.clip(np.asarray(proba, dtype=np.float64), 1e-9, 1.0)) / t
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


# ----------------------------------------------------------------------------- PyTorch
class TabularMLP(nn.Module):
    """Arsitektur MLP flow S2/S3."""

    def __init__(self, in_dim, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(64, num_classes))

    def forward(self, x):
        return self.net(x)


class PayloadDNN(nn.Module):
    """DNN 3-layer payload S3 (acuan Table II Payload-Byte)."""

    def __init__(self, in_dim, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.net(x)


def torch_predict_proba(model, X, device, batch=8192, extra=None):
    """Softmax batched. `extra` = fitur header (dipakai model payload use_headers=True)."""
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(device)
            if extra is not None:
                hb = torch.from_numpy(np.ascontiguousarray(extra[i:i + batch])).to(device)
                logits = model(xb, headers=hb)
            else:
                logits = model(xb)
            outs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(outs).astype(np.float32)


def train_torch(model, X_tr, y_tr, device, epochs, batch, lr, X_va=None, y_va=None, class_weight=None,
                hdr_tr=None, hdr_va=None, patience=3, weight_decay=0.0, verbose=True):
    """Loop pelatihan S3. Bila X_va diberikan: early stopping pada Macro-F1 val; bila tidak: epoch tetap."""
    torch.manual_seed(RANDOM_STATE)
    model = model.to(device)
    crit = nn.CrossEntropyLoss(weight=None if class_weight is None else
                               torch.tensor(class_weight, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    tensors = [torch.from_numpy(np.ascontiguousarray(X_tr))]
    if hdr_tr is not None:
        tensors.append(torch.from_numpy(np.ascontiguousarray(hdr_tr)))
    tensors.append(torch.from_numpy(np.asarray(y_tr, dtype=np.int64)))
    dl = DataLoader(TensorDataset(*tensors), batch_size=batch, shuffle=True)
    best_f1, best_state, stale, ep = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for b in dl:
            opt.zero_grad()
            if hdr_tr is not None:
                loss = crit(model(b[0].to(device), headers=b[1].to(device)), b[2].to(device))
            else:
                loss = crit(model(b[0].to(device)), b[1].to(device))
            loss.backward()
            opt.step()
        if X_va is None:
            continue
        pred = torch_predict_proba(model, X_va, device, extra=hdr_va).argmax(1)
        f1 = float(f1_score(y_va, pred, average="macro", zero_division=0))
        if verbose:
            print(f"    epoch {ep}: val Macro-F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_state, stale = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, time.perf_counter() - t0, ep
