"""
export_model_bundle.py — Kemas model hasil pipeline lokal (S1/S3/S4) untuk deploy Streamlit
===========================================================================================
Menyalin artefak yang dibutuhkan `demo_engine.try_load_production_models()` ke
`app/model_bundle/` (di-commit ke repo agar Streamlit Community Cloud bisa memuatnya).

    python app/export_model_bundle.py --src ../FP   # folder repo yang berisi results/ & models/

Isi bundle:
  flow_engineer.joblib  <- results/s4/models/flow_feature_engineer.joblib (P5a S2, 93 fitur)
  lgbm_flow.joblib      <- results/s4/models/flow_LightGBM.joblib          (S3 best single flow)
  rf_payload.joblib     <- results/s4/models/payload_RandomForest.joblib   (ByteStack 256 + 3 header)
  header_scaler.joblib  <- models/s1_header_scaler.joblib                  ([sttl, total_len, protocol_m])
  bundle_meta.json      <- alpha L2 dari S5 + temperatur payload dari S4
"""

import argparse
import json
import sys
from pathlib import Path

import joblib

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))  # agar unpickle FlowFeatureEngineer (src.pipeline_common) berhasil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(APP_DIR.parent), help="root repo yang memiliki results/ dan models/")
    ap.add_argument("--out", default=str(APP_DIR / "model_bundle"))
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mapping = {
        "flow_engineer.joblib": src / "results/s4/models/flow_feature_engineer.joblib",
        "lgbm_flow.joblib": src / "results/s4/models/flow_LightGBM.joblib",
        "rf_payload.joblib": src / "results/s4/models/payload_RandomForest.joblib",
        "header_scaler.joblib": src / "models/s1_header_scaler.joblib",
    }
    for name, path in mapping.items():
        obj = joblib.load(path)
        # compress=3: RF 200 pohon ~25 MB -> beberapa MB, tetap di bawah batas file GitHub (100 MB)
        joblib.dump(obj, out / name, compress=3)
        print(f"{name:22s} <- {path}  ({(out / name).stat().st_size / 1e6:.2f} MB)")

    s4 = json.loads((src / "results/s4/s4_best_config.json").read_text(encoding="utf-8"))
    s5 = json.loads((src / "results/s5/s5_best_config.json").read_text(encoding="utf-8"))
    meta = {
        "source": "pipeline lokal Kelompok 8 (notebooks 03-08), split train 70% ACI-IoT-2023",
        "flow_model": "S3 LightGBM (Macro-F1 robust test 0,9912 — docs/S6.md)",
        "payload_model": "S3/S4 RandomForest ByteStack-ID 256 + 3 header",
        "best_alpha_l2": float(s5["alpha_deploy_L2"]),
        "payload_temperature": float(s4["h_payload"].get("temperature", 1.0)),
        "k_max_packets": int(s5.get("k_max_packets", 5)),
    }
    (out / "bundle_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("bundle_meta.json", meta)


if __name__ == "__main__":
    main()
