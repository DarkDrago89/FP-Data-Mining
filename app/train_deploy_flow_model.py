"""
train_deploy_flow_model.py — LightGBM flow khusus deploy (tanpa kolom Idle bertimestamp)
=======================================================================================
Temuan saat deploy: di ACI-IoT-2023 kolom `Idle Mean/Std/Max/Min` berisi timestamp epoch (µs, ~1,6989e15),
bukan durasi idle. Model S3/S6 memakai `Idle Max` sebagai fitur teratas, artinya model ikut mempelajari
*waktu perekaman* tiap serangan. Untuk PCAP baru (waktu berbeda) fitur ini di luar distribusi sehingga
hampir semua flow jatuh ke Benign. Model deploy ini dilatih ulang dengan resep S3/S4 yang sama
(FlowFeatureEngineer P5a, S2 I2, LightGBM 128 pohon) tetapi `drop_idle_timestamp_bug=True`.

Hanya train + validation yang dipakai (test set tidak disentuh).

    python app/train_deploy_flow_model.py --artifacts ../FP/artifacts
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))

from src.config import RANDOM_STATE  # noqa: E402
from src.pipeline_common import (  # noqa: E402
    HELPER_COLUMNS,
    NUM_CLASSES,
    FlowFeatureEngineer,
    apply_imbalance_strategy,
    macro_f1_robust,
    to_12,
)


def fit_eval(df_train, df_val, drop_idle, n_estimators, imbalance):
    y_tr = df_train["y_12"].to_numpy(dtype=np.int64)
    y_va = df_val["y_12"].to_numpy(dtype=np.int64)
    fe = FlowFeatureEngineer(
        include_connection_type=False, dst_port_mode="domain", top_k_ports=15, drop_idle_timestamp_bug=drop_idle
    ).fit(df_train)
    X_tr, _ = fe.transform_both(df_train)
    X_va, _ = fe.transform_both(df_val)
    Xi, yi = apply_imbalance_strategy(X_tr, y_tr, imbalance)
    t0 = time.perf_counter()
    m = LGBMClassifier(
        objective="multiclass", num_class=NUM_CLASSES, n_estimators=n_estimators, learning_rate=0.05,
        num_leaves=63, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    ).fit(Xi, yi)
    pred = to_12(m.predict_proba(X_va), m.classes_).argmax(1)
    res = {
        "drop_idle_timestamp_bug": drop_idle,
        "n_features": len(fe.feature_names_),
        "val_macro_f1_robust": round(float(macro_f1_robust(y_va, pred)), 6),
        "val_macro_f1": round(float(f1_score(y_va, pred, average="macro")), 6),
        "fit_seconds": round(time.perf_counter() - t0, 1),
    }
    return fe, m, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True, help="folder output 02_preprocessing (flows_train/val.parquet)")
    ap.add_argument("--out", default=str(APP_DIR / "model_bundle"))
    ap.add_argument("--n-estimators", type=int, default=128)   # best_iteration S3 LightGBM
    ap.add_argument("--imbalance", default="I2")                # pemenang S2 (lokal)
    ap.add_argument("--compare", action="store_true", help="latih juga versi dengan kolom Idle sebagai pembanding")
    args = ap.parse_args()

    art, out = Path(args.artifacts), Path(args.out)
    df_train = pd.read_parquet(art / "flows_train.parquet")
    df_val = pd.read_parquet(art / "flows_val.parquet")
    for d in (df_train, df_val):
        d.drop(columns=[c for c in HELPER_COLUMNS if c in d.columns], inplace=True)

    report = {}
    if args.compare:
        _, _, report["with_idle"] = fit_eval(df_train, df_val, False, args.n_estimators, args.imbalance)
        print("dengan Idle   :", report["with_idle"])
    fe, model, report["deploy_no_idle"] = fit_eval(df_train, df_val, True, args.n_estimators, args.imbalance)
    print("tanpa Idle    :", report["deploy_no_idle"])

    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(fe, out / "flow_engineer.joblib", compress=3)
    joblib.dump(model, out / "lgbm_flow.joblib", compress=3)

    meta_path = out / "bundle_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["flow_model"] = (
        f"LightGBM deploy ({args.n_estimators} pohon, S2 {args.imbalance}, tanpa Idle Mean/Std/Max/Min bertimestamp)"
    )
    meta["flow_validation"] = report
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("tersimpan ->", out)


if __name__ == "__main__":
    main()
