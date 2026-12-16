"""
14b_stable_subset_drift_sensitivity.py — Punto 4
Sensibilidad del subconjunto estable al umbral de drift KS.

CORRECCIONES APLICADAS respecto al script original migrado:
  - load_all_folds() leia SOLO "_train.csv" de los 5 folds y los
    concatenaba -- como cada fila esta en el train de 4 de los 5 folds,
    esto duplicaba cada fila 4 veces. Corregido: se usan solo los 5
    "_val.csv" (disjuntos entre si en un stratified k-fold, reconstruyen
    el dataset completo EXACTAMENTE UNA VEZ, sin duplicar).
  - BOOTSTRAP_STABLE actualizado al subconjunto estable OFICIAL
    confirmado en 14a_stable_subset_formal.py (criterio SHAP top-10 +
    KS<0.15 + LOFO, sobre el dataset completo real): verified,
    avg_tweet_length, desc_length, following (4 features) -- en vez del
    set de 5 features documentado antes de esta ronda de correcciones
    (verified, followers, avg_tweet_length, lexical_diversity,
    retweet_ratio), que queda superado por el resultado de 14a.

Hallazgo esperado: ver si estas 4 features se identifican por bajo
drift KS o si son estables (via 14a) a pesar del drift distribucional.
Se amplian umbrales a 0.25, 0.30, 0.35, 0.40, 0.45 ademas de los
solicitados 0.10, 0.15, 0.20.
"""

import json, logging, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from scipy.stats import ks_2samp

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "14b_drift_sensitivity"
LOG_DIR    = OUTPUT_DIR / "logs"

TB20_FOLDS = DATA_DIR / "twibot20" / "processed" / "folds"
TB22_FOLDS = DATA_DIR / "twibot22" / "processed" / "folds"

LABEL_COL    = "label"
EXCLUDE_COLS = ["label", "total_activity"]
SUBSAMPLE_22 = None
SEED         = 42

THRESHOLDS_ORIGINAL = [0.10, 0.15, 0.20]
THRESHOLDS_EXTENDED = [0.25, 0.30, 0.35, 0.40, 0.45]
THRESHOLDS_ALL      = THRESHOLDS_ORIGINAL + THRESHOLDS_EXTENDED

# Subconjunto estable OFICIAL confirmado por 14a bajo Config A unificada
# (SHAP top-10 + KS<0.15 + LOFO): verified, avg_tweet_length, following (3
# features -- desc_length salio del conjunto al unificar hiperparametros,
# ya no aparece en el top-10 SHAP de TwiBot-20 bajo esta config).
BOOTSTRAP_STABLE = {
    "verified", "avg_tweet_length", "following"
}


def setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / f"drift_sens_{ts}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("drift_sens")


def load_all_folds(fold_dir, subsample=None):
    """Concatena SOLO los val sets de los 5 folds -- disjuntos entre si
    en un stratified k-fold, reconstruyen el dataset completo
    EXACTAMENTE UNA VEZ (sin duplicar filas). La version original leia
    solo _train.csv, contando cada fila 4 veces."""
    dfs = []
    for fold in range(1, 6):
        p = fold_dir / f"fold{fold}_val.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)
    if subsample and len(df) > subsample:
        n_per = subsample // df[LABEL_COL].nunique()
        parts = [g.sample(n=min(n_per, len(g)), random_state=SEED)
                 for _, g in df.groupby(LABEL_COL)]
        df = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df


def compute_ks_drift(df20, df22, features):
    rows = []
    for feat in features:
        if feat not in df20.columns or feat not in df22.columns:
            continue
        for cls, cls_name in [(0, "humans"), (1, "bots")]:
            v20 = df20[df20[LABEL_COL] == cls][feat].dropna().values
            v22 = df22[df22[LABEL_COL] == cls][feat].dropna().values
            if len(v20) < 10 or len(v22) < 10:
                continue
            ks, pval = ks_2samp(v20, v22)
            rows.append({"feature": feat, "class": cls_name, "ks": ks, "pval": pval})
    return pd.DataFrame(rows)


def select_stable_subset(ks_df, threshold, bootstrap_stable):
    pivot    = ks_df.pivot(index="feature", columns="class", values="ks").fillna(1.0)
    max_ks   = pivot.max(axis=1)
    low_drift = max_ks[max_ks < threshold].index.tolist()
    stable    = [f for f in low_drift if f in bootstrap_stable]
    return stable, low_drift, max_ks


def plot_ks_profile(pivot_full, out_path):
    pivot_full = pivot_full.sort_values("max_ks")
    colors = ["#E74C3C" if f in BOOTSTRAP_STABLE else "#4C72B0"
              for f in pivot_full.index]

    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(pivot_full))
    ax.barh(y, pivot_full["max_ks"], color=colors, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(pivot_full.index, fontsize=9)
    ax.set_xlabel("max KS (entre bots y humanos)", fontsize=11)
    ax.set_title("Drift KS por feature — TwiBot-20 vs TwiBot-22\n"
                 "(rojo = subconjunto estable oficial, 14a)", fontsize=11, fontweight="bold")

    for thr, ls in zip([0.20, 0.25, 0.30], ["--", "-.", ":"]):
        ax.axvline(thr, color="gray", linestyle=ls, linewidth=1,
                   label=f"KS = {thr}")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_membership_heatmap(all_subsets, all_features, out_path):
    matrix = pd.DataFrame(
        {thr: [1 if f in all_subsets.get(thr, set()) else 0
               for f in all_features]
         for thr in THRESHOLDS_ALL},
        index=all_features
    )

    fig, ax = plt.subplots(figsize=(12, max(4, len(all_features) * 0.38)))
    ax.imshow(matrix.values, aspect="auto", cmap="YlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(THRESHOLDS_ALL)))
    ax.set_xticklabels([f"KS<{t}" for t in THRESHOLDS_ALL], fontsize=9)
    ax.set_yticks(range(len(all_features)))
    ax.set_yticklabels(all_features, fontsize=9)
    ax.set_title("Membresia al subconjunto estable por umbral de drift KS\n"
                 "(verde = incluida, criterio: bajo drift + subconjunto oficial 14a)",
                 fontsize=11, fontweight="bold")

    ax.axvline(2.5, color="red", linewidth=1.5, linestyle="--", alpha=0.7)
    ax.text(1.0, -0.8, "Solicitados", ha="center", fontsize=8, color="red")
    ax.text(5.5, -0.8, "Extendidos",  ha="center", fontsize=8, color="red")

    for i in range(len(all_features)):
        for j in range(len(THRESHOLDS_ALL)):
            val = matrix.values[i, j]
            ax.text(j, i, "check" if val else ".",
                    ha="center", va="center",
                    fontsize=11 if val else 8,
                    color="black" if val else "lightgray")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logging()

    logger.info("=" * 60)
    logger.info("14b - Sensibilidad del subset al umbral KS")
    logger.info("=" * 60)
    logger.info(f"  Umbrales originales: {THRESHOLDS_ORIGINAL}")
    logger.info(f"  Umbrales extendidos: {THRESHOLDS_EXTENDED}")
    logger.info(f"  Subconjunto estable oficial (14a): {sorted(BOOTSTRAP_STABLE)}")

    logger.info("\n  Cargando datos...")
    df20 = load_all_folds(TB20_FOLDS)
    df22 = load_all_folds(TB22_FOLDS, subsample=SUBSAMPLE_22)
    logger.info(f"  TwiBot-20: {df20.shape}  |  TwiBot-22: {df22.shape}")

    features = [c for c in df22.columns
                if c not in EXCLUDE_COLS and c in df20.columns]
    logger.info(f"  Features comunes (sin total_activity): {len(features)}")

    logger.info("\n  Calculando KS drift...")
    ks_df = compute_ks_drift(df20, df22, features)
    ks_df.to_csv(OUTPUT_DIR / "14b_ks_drift.csv", index=False)

    pivot_full = ks_df.pivot(index="feature", columns="class", values="ks").fillna(1.0)
    pivot_full["max_ks"] = pivot_full.max(axis=1)
    pivot_full = pivot_full.sort_values("max_ks")

    logger.info("\n  KS por feature (ordenado por max_ks):")
    logger.info(f"  {'Feature':25s}  {'KS bots':>8}  {'KS humans':>10}  {'max KS':>8}  {'Estable?':>10}")
    logger.info("  " + "-" * 72)
    for feat, row in pivot_full.iterrows():
        in_stable = "SI" if feat in BOOTSTRAP_STABLE else ""
        logger.info(
            f"  {feat:25s}  {row.get('bots',1):>8.3f}  "
            f"{row.get('humans',1):>10.3f}  {row['max_ks']:>8.3f}  {in_stable:>10}"
        )

    logger.info("\n  Umbral minimo para incluir cada feature estable:")
    for feat in sorted(BOOTSTRAP_STABLE):
        if feat in pivot_full.index:
            min_thr = pivot_full.loc[feat, "max_ks"]
            logger.info(f"    {feat:25s}: necesita umbral > {min_thr:.3f}")

    results    = {}
    all_subsets = {}

    logger.info("\n  Resultados por umbral:")
    logger.info(f"  {'Umbral':>8}  {'N low-drift':>12}  {'N estable':>10}  Features estables")
    logger.info("  " + "-" * 75)

    for thr in THRESHOLDS_ALL:
        stable, low_drift, _ = select_stable_subset(ks_df, thr, BOOTSTRAP_STABLE)
        results[thr] = {
            "threshold":          thr,
            "n_low_drift":        len(low_drift),
            "n_stable":           len(stable),
            "stable_features":    sorted(stable),
            "low_drift_features": sorted(low_drift),
        }
        all_subsets[thr] = set(stable)
        logger.info(
            f"  {thr:>8.2f}  {len(low_drift):>12}  {len(stable):>10}  {sorted(stable)}"
        )

    orig_subsets = [all_subsets[t] for t in THRESHOLDS_ORIGINAL]
    intersection_orig = set.intersection(*orig_subsets) if all(orig_subsets) else set()

    ext_with_stable = [all_subsets[t] for t in THRESHOLDS_EXTENDED if all_subsets[t]]
    intersection_ext = set.intersection(*ext_with_stable) if ext_with_stable else set()

    logger.info(f"\n  Interseccion umbrales originales (0.10-0.20): {sorted(intersection_orig)}")
    logger.info(f"  Interseccion umbrales extendidos (0.25-0.45):  {sorted(intersection_ext)}")

    with open(OUTPUT_DIR / "14b_drift_sensitivity.json", "w") as f:
        json.dump({
            "thresholds_original":   THRESHOLDS_ORIGINAL,
            "thresholds_extended":   THRESHOLDS_EXTENDED,
            "official_stable_subset_14a": sorted(BOOTSTRAP_STABLE),
            "ks_profile_stable_features": {
                feat: {
                    "ks_bots":   round(float(pivot_full.loc[feat, "bots"]), 4)
                                 if "bots" in pivot_full.columns else None,
                    "ks_humans": round(float(pivot_full.loc[feat, "humans"]), 4)
                                 if "humans" in pivot_full.columns else None,
                    "max_ks":    round(float(pivot_full.loc[feat, "max_ks"]), 4),
                }
                for feat in BOOTSTRAP_STABLE if feat in pivot_full.index
            },
            "intersection_original_thresholds": sorted(intersection_orig),
            "intersection_extended_thresholds":  sorted(intersection_ext),
            "results_by_threshold": results,
        }, f, indent=2)

    pd.DataFrame([{"threshold": thr, **results[thr]} for thr in THRESHOLDS_ALL]
                 ).to_csv(OUTPUT_DIR / "14b_sensitivity_summary.csv", index=False)

    plot_ks_profile(pivot_full, OUTPUT_DIR / "14b_ks_profile.png")
    all_feats = sorted(set().union(*all_subsets.values()) | BOOTSTRAP_STABLE)
    plot_membership_heatmap(all_subsets, all_feats, OUTPUT_DIR / "14b_sensitivity_heatmap.png")

    logger.info(f"\n  Resultados en: {OUTPUT_DIR}")
    logger.info("  DONE")


if __name__ == "__main__":
    main()