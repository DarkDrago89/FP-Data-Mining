"""
s3_selection.py — Memilih base model Flow dari hasil S3 untuk ensemble S4
=========================================================================
Membaca keluaran notebook 05_s3_single_models (leaderboard + matriks kappa) dan
menentukan 3–4 model yang (a) cukup akurat dan (b) cukup BERAGAM agar voting /
stacking di S4 benar-benar saling melengkapi.

Pakai:
    .venv\\Scripts\\python.exe -m src.s3_selection results/s3
"""

import json
import sys
from pathlib import Path

import pandas as pd

# Keluarga algoritma berbasis pohon keputusan. Pada S3 keempatnya nyaris kembar
# (kappa ~0,999, error overlap 0,41–0,76), sehingga dibatasi agar ensemble tidak homogen.
TREE_FAMILIES = {"Single tree", "Bagging tree", "Gradient boosting"}


def select_diverse_base_models(
    leaderboard: pd.DataFrame,
    kappa: pd.DataFrame,
    k_max: int = 4,
    k_min: int = 3,
    f1_gap_max: float = 0.06,
    max_tree_models: int = 2,
) -> list:
    """Kembalikan daftar nama model (kolom `model` di leaderboard) untuk S4.

    leaderboard : satu baris per model. Kolom: model, family, macro_f1, benign_fpr, dan bila ada
                  macro_f1_robust (Macro-F1 tanpa kelas dengan < 10 sampel di validation).
    kappa       : DataFrame persegi (index & kolom = nama model), Cohen's kappa antar-prediksi.
    """
    # Metrik utama: Macro-F1 robust bila tersedia. ARP Spoofing hanya 1 sampel di validation,
    # sehingga Macro-F1 12 kelas berayun ~0,08 hanya karena satu prediksi.
    metric = "macro_f1_robust" if "macro_f1_robust" in leaderboard.columns else "macro_f1"
    lb = leaderboard.sort_values(metric, ascending=False).reset_index(drop=True)
    best = lb.iloc[0]
    k_min = min(k_min, len(lb))

    # 1) Syarat kelayakan: dekat dengan model terbaik dan tidak sering alarm palsu.
    #    S4 WAJIB multi-base-model (ketentuan FP): bila kandidat < k_min, ambang dilonggarkan bertahap.
    fpr_max = max(0.02, 2.0 * float(best["benign_fpr"]))
    for gap in (f1_gap_max, 0.10, 0.20, 1.0):
        eligible = lb[(best[metric] - lb[metric] <= gap) & (lb["benign_fpr"] <= fpr_max)]
        if len(eligible) >= k_min:
            break
    if len(eligible) < k_min:
        eligible = lb.head(k_min)

    # 2) Greedy keragaman: tambahkan kandidat dengan kappa MAKSIMUM ke model terpilih paling kecil.
    #    Keluarga baru didahulukan; seri -> metrik lebih tinggi. Maks. `max_tree_models` model pohon.
    chosen, families = [best["model"]], {best["family"]}
    n_tree = int(best["family"] in TREE_FAMILIES)
    pool = eligible[eligible["model"] != best["model"]]
    while len(chosen) < k_max and not pool.empty:
        if n_tree >= max_tree_models:
            pool = pool[~pool["family"].isin(TREE_FAMILIES)]
            if pool.empty:
                break
        scored = pool.assign(
            max_kappa=[max(float(kappa.loc[m, c]) for c in chosen) for m in pool["model"]],
            same_family=pool["family"].isin(families),
        ).sort_values(["same_family", "max_kappa", metric], ascending=[True, True, False])
        pick = scored.iloc[0]
        chosen.append(pick["model"])
        families.add(pick["family"])
        n_tree += int(pick["family"] in TREE_FAMILIES)
        pool = pool[pool["model"] != pick["model"]]

    # Bila batas pohon membuat jumlah < k_min, isi dari model pohon terbaik yang tersisa.
    if len(chosen) < k_min:
        for m in eligible["model"]:
            if m not in chosen:
                chosen.append(m)
            if len(chosen) >= k_min:
                break
    return chosen


def main(result_dir: str = "results/s3") -> None:
    d = Path(result_dir)
    lb = pd.read_csv(d / "s3_flow_leaderboard.csv")
    kappa = pd.read_csv(d / "s3_flow_kappa.csv", index_col=0)
    if "macro_f1_robust" not in lb.columns:   # hasil lama: hitung dari F1 per kelas bila ada
        pc_path = d / "s3_flow_per_class_f1.csv"
        full_path = d / "s3_full_metrics.json"
        if pc_path.exists() and full_path.exists():
            pc = pd.read_csv(pc_path, index_col=0)
            full = json.loads(full_path.read_text(encoding="utf-8"))
            lb["macro_f1_robust"] = [
                pc.loc[[c for c, v in full[f"flow/{m}"]["metrics_12"]["per_class"].items() if v["support"] >= 10], m].mean()
                for m in lb["model"]
            ]
    metric = "macro_f1_robust" if "macro_f1_robust" in lb.columns else "macro_f1"
    lb = lb.sort_values(metric, ascending=False).reset_index(drop=True)
    chosen = select_diverse_base_models(lb, kappa)
    cols = [c for c in ["model", "family", "macro_f1_robust", "macro_f1", "benign_fpr", "train_time_sec", "ms_per_1k"]
            if c in lb.columns]
    print(lb[cols].round(4).to_string(index=False))
    print("\nKappa antar model terpilih:\n", kappa.loc[chosen, chosen].round(4))
    print("\nBase model S4:", chosen)
    with (d / "s3_s4_base_models.json").open("w", encoding="utf-8") as f:
        json.dump({"metric": metric, "base_models": chosen}, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/s3")
