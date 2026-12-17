"""
fusion.py — Scenario S5: Combining Flow + Payload & Zero-Payload Fallback
=========================================================================
Implements all 3 multimodal fusion strategies:
  1. Late Fusion (Soft Voting & Multimodal Stacking) + Modality-Aware Fallback
  2. Early Fusion (concatenating Flow features + Payload features + has_payload)
  3. Intermediate Fusion (Dual-Branch Neural Network with Gated Attention)
"""

import numpy as np
try:
    import torch
    import torch.nn as nn
except ImportError:  # deploy inferensi tanpa PyTorch (mis. Streamlit Cloud): kelas torch tetap terdefinisi, tak bisa dipakai
    import types

    torch = None
    nn = types.SimpleNamespace(Module=object)
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.config import RANDOM_STATE


def modality_aware_fallback_routing(flow_probs, fused_probs_when_linked, has_payload):
    """Use fused Flow+Payload predictions ONLY when a flow actually has payload!

    If has_payload == 0 (like SYN Flood or Port Scan), fall back 100% to Flow probabilities.
    """
    if flow_probs.shape != fused_probs_when_linked.shape:
        raise ValueError("flow_probs and fused_probs_when_linked must have the same shape.")

    has_pay_mask = (np.asarray(has_payload) > 0).reshape(-1, 1)
    final_probs = np.where(has_pay_mask, fused_probs_when_linked, flow_probs).astype(np.float32)

    # Make sure every row sums cleanly to 1.0
    row_sums = final_probs.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    return (final_probs / row_sums).astype(np.float32)


def late_fusion_soft_voting(flow_probs, payload_probs, has_payload, alpha=0.5):
    """Blend Flow and Payload probabilities: alpha * P_flow + (1 - alpha) * P_payload."""
    alpha_val = np.asarray(alpha, dtype=np.float32)
    blended = alpha_val * flow_probs + (1.0 - alpha_val) * payload_probs
    return modality_aware_fallback_routing(flow_probs, blended, has_payload)


def tune_late_fusion_alpha(
    flow_probs_val,
    payload_probs_val,
    has_payload_val,
    y_val,
    grid_steps=101,
    linked_only_objective=True,
):
    """Try alpha from 0.00 to 1.00 on the Validation Set to find the best Macro-F1 blend."""
    is_linked = np.asarray(has_payload_val) > 0
    if linked_only_objective and is_linked.any():
        fp = flow_probs_val[is_linked]
        pp = payload_probs_val[is_linked]
        hp = np.ones(int(is_linked.sum()), dtype=np.int8)
        yt = y_val[is_linked]
    else:
        fp, pp, hp, yt = flow_probs_val, payload_probs_val, has_payload_val, y_val

    best_alpha = 0.5
    best_f1 = -1.0
    for alpha_cand in np.linspace(0.0, 1.0, grid_steps):
        probs = late_fusion_soft_voting(fp, pp, hp, alpha=float(alpha_cand))
        preds = np.argmax(probs, axis=1)
        score = float(f1_score(yt, preds, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_alpha = float(alpha_cand)

    return best_alpha, best_f1


def build_early_fusion_matrix(X_flow, payload_flow_features, has_payload, log_n_linked_pkts):
    """Join [Flow features | Payload features | has_payload | log(1 + n_pkts)] side-by-side."""
    hp_col = np.asarray(has_payload, dtype=np.float32).reshape(-1, 1)
    log_n_col = np.asarray(log_n_linked_pkts, dtype=np.float32).reshape(-1, 1)

    # Zero out payload columns whenever has_payload == 0
    masked_payload = payload_flow_features.astype(np.float32) * hp_col
    return np.hstack([X_flow.astype(np.float32), masked_payload, hp_col, log_n_col]).astype(np.float32)


class MultimodalStackingClassifier(BaseEstimator, ClassifierMixin):
    """Scenario S5-L3: Meta-learner trained on [P_flow, P_payload, has_payload, log_n_pkts]."""

    def __init__(self, meta_estimator=None, enforce_zero_payload_fallback=True, c_reg=1.0):
        self.meta_estimator = meta_estimator
        self.enforce_zero_payload_fallback = enforce_zero_payload_fallback
        self.c_reg = c_reg

    @staticmethod
    def _build_meta_input(flow_probs, payload_probs, has_payload, log_n_linked_pkts):
        hp_col = np.asarray(has_payload, dtype=np.float32).reshape(-1, 1)
        log_n_col = np.asarray(log_n_linked_pkts, dtype=np.float32).reshape(-1, 1)
        masked_pay_probs = payload_probs.astype(np.float32) * hp_col
        return np.hstack([flow_probs.astype(np.float32), masked_pay_probs, hp_col, log_n_col])

    def fit(self, flow_probs_oof, payload_probs_oof, has_payload_oof, log_n_linked_pkts_oof, y_train):
        """Train the meta-learner using Out-of-Fold probabilities (never in-sample predictions!)."""
        X_meta = self._build_meta_input(
            flow_probs_oof, payload_probs_oof, has_payload_oof, log_n_linked_pkts_oof
        )
        if self.meta_estimator is None:
            self.meta_model_ = LogisticRegression(
                C=self.c_reg, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            )
        else:
            self.meta_model_ = self.meta_estimator

        self.meta_model_.fit(X_meta, y_train)
        self.n_classes_ = flow_probs_oof.shape[1]
        return self

    def predict_proba_multimodal(self, flow_probs, payload_probs, has_payload, log_n_linked_pkts):
        X_meta = self._build_meta_input(flow_probs, payload_probs, has_payload, log_n_linked_pkts)
        raw_probs = self.meta_model_.predict_proba(X_meta)

        # Align columns to all 12 classes even if a rare class wasn't seen during fit
        full_probs = np.zeros((len(flow_probs), self.n_classes_), dtype=np.float32)
        for col_i, cls_id in enumerate(self.meta_model_.classes_):
            full_probs[:, int(cls_id)] = raw_probs[:, col_i]

        if self.enforce_zero_payload_fallback:
            return modality_aware_fallback_routing(flow_probs, full_probs, has_payload)
        return full_probs


class IntermediateGatedFusionNet(nn.Module):
    """Scenario S5-I1: Dual-Branch Neural Network combining Flow + Payload with a learned gate.

    During training, randomly drops payload on 20% of linked flows (`modality_dropout_p=0.20`)
    so the network stays strong even when a flow has zero payload.
    """

    def __init__(
        self,
        flow_in_dim,
        payload_in_dim,
        num_classes=12,
        hidden_dim=64,
        modality_dropout_p=0.20,
        dropout=0.2,
    ):
        super().__init__()
        self.modality_dropout_p = modality_dropout_p

        self.flow_branch = nn.Sequential(
            nn.Linear(flow_in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.payload_branch = nn.Sequential(
            nn.Linear(payload_in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        # Gate decides how much weight (0..1) to give Flow vs Payload for each sample
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x_flow, x_payload, has_payload, log_n_pkts):
        hp = has_payload.float().view(-1, 1)
        log_n = log_n_pkts.float().view(-1, 1)

        # Modality dropout during training only
        if self.training and self.modality_dropout_p > 0.0:
            keep_mask = (torch.rand_like(hp) >= self.modality_dropout_p).float()
            hp = hp * keep_mask
            log_n = log_n * keep_mask

        flow_vec = self.flow_branch(x_flow)
        payload_vec = self.payload_branch(x_payload) * hp

        gate_input = torch.cat([flow_vec, payload_vec, hp, log_n], dim=1)
        gate_weight = self.gate(gate_input)

        blended = gate_weight * flow_vec + (1.0 - gate_weight) * payload_vec
        final_vec = torch.cat([flow_vec, blended, hp, log_n], dim=1)
        return self.classifier(final_vec)
