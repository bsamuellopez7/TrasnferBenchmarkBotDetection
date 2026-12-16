"""
13b_spearman_shap_sin_total_activity.py
Correlación de Spearman entre rankings SHAP de TwiBot-20 y TwiBot-22
excluyendo total_activity (redundante con tweet_count).
Resultado: 19 features, correlación no inflada.
"""

import json
import logging
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from scipy.stats import spearmanr, pearsonr
import xgboost as xgb
import shap
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "13b_spearman"
LOG_DIR    = OUTPUT_DIR / "logs"

TB20_FOLDS = DATA_DIR / "twibot20" / "processed" / "folds"
TB22_FOLDS = DATA_DIR / "twibot22" / "processed" / "folds"

LABEL_COL    = "label"
EXCLUDE_COLS = ["label", "total_activity"]   # excluir total_activity
FOLDS        = 5
SUBSAMPLE_22 = None
SEED         = 42

XGB_PARAMS = {
    "objective": "binary:logistic", "eval_metric": "logloss",
    "device": "cuda",
    "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8,
    "min_child_weight": 5, "gamma": 0.1, "reg_alpha": 0.1, "reg_lambda": 1.0,
    "learning_rate": 0.05, "n_estimators": 500,
    "random_state": SEED, "verbosity": 0,
}

# ── LOGGING ───────────────────────────────────────────────
def setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / f"spearman_{ts}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("spearman")

# ── UTILIDADES ────────────────────────────────────────────
def load_fold(fold_dir, fold, subsample=None):
    train = pd.read_csv(fold_dir / f"fold{fold}_train.csv")
    val   = pd.read_csv(fold_dir / f"fold{fold}_val.csv")
    if subsample and len(train) > subsample:
        n_per = subsample // train[LABEL_COL].nunique()
        parts = [g.sample(n=min(n_per, len(g)), random_state=SEED)
                 for _, g in train.groupby(LABEL_COL)]
        train = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return train, val

def get_features(df):
    return [c for c in df.columns if c not in EXCLUDE_COLS]

def get_xy(df, features):
    X = df[features].fillna(0).astype(np.float32)
    y = df[LABEL_COL].astype(int)
    return X, y

# ── SHAP RANKINGS POR FOLD ────────────────────────────────
def compute_shap_rankings(fold_dir, dataset_name, subsample, logger):
    logger.info(f"\n  Calculando SHAP rankings — {dataset_name}")
    all_rankings = []

    for fold in range(1, FOLDS + 1):
        train, val = load_fold(fold_dir, fold, subsample)
        features   = get_features(train)
        X_train, y_train = get_xy(train, features)
        X_val,   y_val   = get_xy(val,   features)

        model = xgb.XGBClassifier(**XGB_PARAMS)
        model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)], verbose=False)

        explainer  = shap.TreeExplainer(model)
        shap_vals  = explainer.shap_values(X_val)
        mean_abs   = np.abs(shap_vals).mean(axis=0)
        ranking    = pd.Series(mean_abs, index=features).rank(ascending=False)

        all_rankings.append(ranking)
        logger.info(f"    Fold {fold} — top feature: {ranking.idxmin()}")

    # Promedio de rankings entre folds
    df_ranks  = pd.DataFrame(all_rankings)
    mean_rank = df_ranks.mean()
    std_rank  = df_ranks.std()

    logger.info(f"  {dataset_name} — features: {len(mean_rank)}")
    return mean_rank, std_rank, df_ranks

# ── MAIN ──────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logging()

    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║  13b — Spearman SHAP sin total_activity (19 f.)  ║")
    logger.info("╚══════════════════════════════════════════════════╝")

    # ── SHAP rankings ─────────────────────────────────────
    rank22, std22, folds22 = compute_shap_rankings(
        TB22_FOLDS, "TwiBot-22", SUBSAMPLE_22, logger)
    rank20, std20, folds20 = compute_shap_rankings(
        TB20_FOLDS, "TwiBot-20", None, logger)

    # ── Features comunes (19) ─────────────────────────────
    common = sorted(set(rank22.index) & set(rank20.index))
    logger.info(f"\n  Features comunes (sin total_activity): {len(common)}")

    r22 = rank22[common]
    r20 = rank20[common]

    # ── Spearman ──────────────────────────────────────────
    rho, pval = spearmanr(r22.values, r20.values)
    logger.info(f"\n  Spearman ρ = {rho:.4f}  p = {pval:.4e}")

    # Bootstrap IC95% para Spearman
    rng = np.random.default_rng(SEED)
    boot_rhos = []
    for _ in range(10_000):
        idx = rng.choice(len(common), len(common), replace=True)
        r, _ = spearmanr(r22.values[idx], r20.values[idx])
        boot_rhos.append(r)
    ci_lo = np.percentile(boot_rhos, 2.5)
    ci_hi = np.percentile(boot_rhos, 97.5)
    logger.info(f"  IC95% bootstrap: [{ci_lo:.4f}, {ci_hi:.4f}]")

    # ── Guardar resultados ────────────────────────────────
    df_results = pd.DataFrame({
        "feature":   common,
        "rank_tb22": r22.values,
        "rank_tb20": r20.values,
        "std_tb22":  std22[common].values,
        "std_tb20":  std20[common].values,
    }).sort_values("rank_tb22")

    df_results.to_csv(OUTPUT_DIR / "13b_spearman_results.csv", index=False)

    summary = {
        "n_features":      len(common),
        "excluded":        ["total_activity"],
        "spearman_rho":    round(rho, 4),
        "spearman_pval":   float(pval),
        "ci95_lo":         round(ci_lo, 4),
        "ci95_hi":         round(ci_hi, 4),
    }
    with open(OUTPUT_DIR / "13b_spearman_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ── Figura: scatter de rankings ───────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(r22.values, r20.values, s=60, alpha=0.8, color="#4C72B0", edgecolors="white")
    for feat in common:
        ax.annotate(feat, (r22[feat], r20[feat]),
                    fontsize=7, alpha=0.75,
                    xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("SHAP Rank — TwiBot-22", fontsize=12)
    ax.set_ylabel("SHAP Rank — TwiBot-20", fontsize=12)
    ax.set_title(
        f"Correlación Spearman de Rankings SHAP\n"
        f"(19 features, sin total_activity)\n"
        f"ρ = {rho:.4f}  IC95% [{ci_lo:.4f}, {ci_hi:.4f}]  p = {pval:.2e}",
        fontsize=11
    )
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "13b_spearman_scatter.png", dpi=150)
    plt.close()

    logger.info(f"\n  Resultados en: {OUTPUT_DIR}")
    logger.info("  DONE ✓")

if __name__ == "__main__":
    main()