"""
evaluate.py — Shared Evaluation Metrics for Scenarios S1 – S6
=============================================================
Every team member calls `compute_classification_metrics()` so all results across
S1–S6 use the exact same formulas:
  - Primary Metric: Macro F1-Score (treats rare attacks equally with Benign)
  - Diagnostics:    Per-Class Precision/Recall/F1, Benign FPR, ROC-AUC, PR-AUC, Confusion Matrix
  - Extras:         Model diversity (S3->S4), Error rescue (S5), 12-vs-5 breakdown (S6), Latency
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.label_taxonomy import FINE_CLASSES_12, MACRO_CATEGORIES_5, fine_ids_to_macro_ids


def compute_classification_metrics(
    y_true,
    y_pred,
    y_prob=None,
    class_names=FINE_CLASSES_12,
    benign_class_id=0,
):
    """Calculate all standard metrics and return them in one clean dictionary."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n_classes = len(class_names)
    all_ids = np.arange(n_classes)
    present_ids = np.unique(y_true)

    # 1) Core F1 and Accuracy scores
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    macro_f1_all = float(f1_score(y_true, y_pred, labels=all_ids, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=present_ids, average="weighted", zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))

    # 2) Per-class Precision, Recall, F1, and Support
    prec, rec, f1_each, support = precision_recall_fscore_support(
        y_true, y_pred, labels=all_ids, zero_division=0
    )
    per_class = {}
    for i, name in enumerate(class_names):
        per_class[str(name)] = {
            "precision": round(float(prec[i]), 6),
            "recall": round(float(rec[i]), 6),
            "f1": round(float(f1_each[i]), 6),
            "support": int(support[i]),
        }

    # 3) Benign False Positive Rate (how often normal traffic triggers a false alarm)
    is_benign = y_true == benign_class_id
    if is_benign.any():
        benign_fpr = float((y_pred[is_benign] != benign_class_id).mean())
    else:
        benign_fpr = 0.0

    # 4) Confusion matrix (raw counts & row-normalized percentages)
    cm_raw = confusion_matrix(y_true, y_pred, labels=all_ids)
    row_totals = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_totals > 0, cm_raw / np.maximum(row_totals, 1), 0.0)

    # 5) Probability-based metrics (ROC-AUC, PR-AUC, Brier Score, Log-Loss)
    roc_auc, pr_auc, brier, logloss = None, None, None, None
    if y_prob is not None and len(y_true) > 0:
        probs = np.asarray(y_prob, dtype=np.float64)
        y_onehot = label_binarize(y_true, classes=all_ids)
        if y_onehot.shape[1] == 1 and n_classes == 2:
            y_onehot = np.hstack([1 - y_onehot, y_onehot])

        # Only score classes that have at least 1 positive and 1 negative example
        valid_cols = [c for c in range(n_classes) if 0 < y_onehot[:, c].sum() < len(y_true)]
        if valid_cols:
            try:
                roc_auc = float(roc_auc_score(y_onehot[:, valid_cols], probs[:, valid_cols], average="macro"))
            except ValueError:
                roc_auc = None
            try:
                pr_auc = float(average_precision_score(y_onehot[:, valid_cols], probs[:, valid_cols], average="macro"))
            except ValueError:
                pr_auc = None

        brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))
        try:
            probs_safe = np.clip(probs, 1e-15, 1.0)
            probs_safe = probs_safe / probs_safe.sum(axis=1, keepdims=True)
            logloss = float(log_loss(y_true, probs_safe, labels=all_ids))
        except ValueError:
            logloss = None

    return {
        "macro_f1": round(macro_f1, 6),
        "macro_f1_all_nominal_classes": round(macro_f1_all, 6),
        "weighted_f1": round(weighted_f1, 6),
        "accuracy": round(accuracy, 6),
        "benign_fpr": round(benign_fpr, 6),
        "roc_auc_ovr": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc_macro": round(pr_auc, 6) if pr_auc is not None else None,
        "brier_score": round(brier, 6) if brier is not None else None,
        "log_loss": round(logloss, 6) if logloss is not None else None,
        "n_samples": int(len(y_true)),
        "n_present_classes": int(len(present_ids)),
        "per_class": per_class,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 6).tolist(),
    }


def compute_prediction_diversity_matrix(predictions_by_model):
    """Compare how often pairs of models disagree (helps pick diverse base models for S4)."""
    names = list(predictions_by_model.keys())
    m = len(names)
    disagree = np.zeros((m, m), dtype=np.float64)
    kappa = np.ones((m, m), dtype=np.float64)

    for i in range(m):
        pred_i = np.asarray(predictions_by_model[names[i]])
        for j in range(i + 1, m):
            pred_j = np.asarray(predictions_by_model[names[j]])
            disagree[i, j] = disagree[j, i] = round(float(np.mean(pred_i != pred_j)), 6)
            kappa[i, j] = kappa[j, i] = round(float(cohen_kappa_score(pred_i, pred_j)), 6)

    return pd.DataFrame(disagree, index=names, columns=names), pd.DataFrame(kappa, index=names, columns=names)


def analyze_cross_granularity_errors(y_true_12, y_pred_12, benign_macro_id=0):
    """Scenario S6-A: Separate minor subtype mistakes (Port Scan vs OS Scan) from critical FN/FP."""
    yt12 = np.asarray(y_true_12, dtype=np.int64)
    yp12 = np.asarray(y_pred_12, dtype=np.int64)
    yt5 = fine_ids_to_macro_ids(yt12)
    yp5 = fine_ids_to_macro_ids(yp12)

    wrong_12 = yt12 != yp12
    intra_cat = int((wrong_12 & (yt5 == yp5)).sum())
    crit_fn = int(((yt5 != benign_macro_id) & (yp5 == benign_macro_id)).sum())
    crit_fp = int(((yt5 == benign_macro_id) & (yp5 != benign_macro_id)).sum())
    inter_attack = int(((yt5 != yp5) & (yt5 != benign_macro_id) & (yp5 != benign_macro_id)).sum())

    metrics_5 = compute_classification_metrics(
        yt5, yp5, class_names=MACRO_CATEGORIES_5, benign_class_id=benign_macro_id
    )
    return {
        "total_samples": int(len(yt12)),
        "total_12class_errors": int(wrong_12.sum()),
        "intra_category_errors": intra_cat,
        "critical_false_negatives_attack_to_benign": crit_fn,
        "critical_false_positives_benign_to_attack": crit_fp,
        "inter_attack_category_errors": inter_attack,
        "posthoc_5class_macro_f1": metrics_5["macro_f1"],
        "posthoc_5class_metrics": metrics_5,
    }


def analyze_multimodal_error_rescue(y_true, flow_pred, payload_pred, fused_pred, has_payload):
    """Scenario S5: Count how many errors from Flow alone were fixed by adding Payload."""
    linked = np.asarray(has_payload) > 0
    yt = np.asarray(y_true)[linked]
    pf = np.asarray(flow_pred)[linked]
    pp = np.asarray(payload_pred)[linked]
    pm = np.asarray(fused_pred)[linked]

    flow_wrong = pf != yt
    pay_wrong = pp != yt
    fused_right = pm == yt

    return {
        "n_linked_evaluated": int(linked.sum()),
        "rescued_flow_errors_by_fusion": int((flow_wrong & fused_right).sum()),
        "rescued_payload_errors_by_fusion": int((pay_wrong & fused_right).sum()),
        "rescued_when_both_unimodal_wrong": int((flow_wrong & pay_wrong & fused_right).sum()),
        "regressed_when_both_unimodal_right": int(((~flow_wrong) & (~pay_wrong) & (~fused_right)).sum()),
    }


def profile_inference_latency(predict_fn, sample_batch, n_samples_in_batch, warmup_runs=2, timed_runs=10):
    """Measure average & p95 prediction speed (milliseconds per 1,000 samples & samples/sec)."""
    for _ in range(warmup_runs):
        predict_fn(sample_batch)

    times_ms = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        predict_fn(sample_batch)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    scale_1k = 1000.0 / max(1, n_samples_in_batch)

    return {
        "batch_size": int(n_samples_in_batch),
        "mean_ms_per_1000_samples": round(mean_ms * scale_1k, 4),
        "p95_ms_per_1000_samples": round(p95_ms * scale_1k, 4),
        "mean_ms_per_sample": round(mean_ms / max(1, n_samples_in_batch), 6),
        "throughput_samples_per_sec": round((n_samples_in_batch * 1000.0) / max(mean_ms, 1e-9), 2),
    }


def save_metrics_report(metrics, path):
    """Save a metrics dictionary as a formatted JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
