"""
11b_ablation_signo_unificado.py — Punto 2
LOFO ablation con signo unificado:
    impacto = AUC_completo - AUC_sin_feature
Positivo = feature aporta. Negativo = feature perjudica.
Ambos datasets, ambas direcciones.
"""

import json, logging, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from tqdm import tqdm

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "11b_ablation"
LOG_DIR    = OUTPUT_DIR / "logs"

TB20_FOLDS = DATA_DIR / "twibot20" / "processed" / "folds"
TB22_FOLDS = DATA_DIR / "twibot22" / "processed" / "folds"

LABEL_COL    = "label"
EXCLUDE_COLS = ["label", "total_activity"]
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

def setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / f"ablation_{ts}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("ablation")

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

def train_eval(X_train, y_train, X_val, y_val):
    m = xgb.XGBClassifier(**XGB_PARAMS)
    m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    prob = m.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, prob)

def run_ablation(fold_dir, dataset_name, subsample, logger):
    logger.info(f"\n  LOFO ablation — {dataset_name}")

    fold_aucs_full = []
    fold_impacts   = {}  # feature -> list of impacts per fold

    for fold in range(1, FOLDS + 1):
        train, val = load_fold(fold_dir, fold, subsample)
        features   = get_features(train)

        X_tr = train[features].fillna(0).astype(np.float32)
        y_tr = train[LABEL_COL].astype(int)
        X_vl = val[features].fillna(0).astype(np.float32)
        y_vl = val[LABEL_COL].astype(int)

        # AUC modelo completo
        auc_full = train_eval(X_tr, y_tr, X_vl, y_vl)
        fold_aucs_full.append(auc_full)
        logger.info(f"    Fold {fold} — AUC completo: {auc_full:.4f}")

        for feat in tqdm(features, desc=f"Fold {fold}", leave=False):
            feats_minus = [f for f in features if f != feat]
            auc_minus   = train_eval(
                X_tr[feats_minus], y_tr,
                X_vl[feats_minus], y_vl
            )
            # impacto = AUC_completo - AUC_sin_feature
            # positivo → feature aporta
            impact = auc_full - auc_minus
            fold_impacts.setdefault(feat, []).append(impact)

    # Agregar por feature
    rows = []
    for feat, impacts in fold_impacts.items():
        rows.append({
            "feature":      feat,
            "dataset":      dataset_name,
            "auc_full":     round(np.mean(fold_aucs_full), 4),
            "impact_mean":  round(np.mean(impacts), 5),
            "impact_std":   round(np.std(impacts),  5),
            "impact_min":   round(np.min(impacts),  5),
            "impact_max":   round(np.max(impacts),  5),
        })

    df = pd.DataFrame(rows).sort_values("impact_mean", ascending=False)
    logger.info(f"\n  Top 5 features por impacto ({dataset_name}):")
    for _, row in df.head(5).iterrows():
        logger.info(f"    {row['feature']:25s}: {row['impact_mean']:+.5f} ± {row['impact_std']:.5f}")

    return df

def plot_ablation(df20, df22, out_path):
    # Unir y ordenar por impacto medio entre datasets
    merged = df22.set_index("feature")[["impact_mean"]].rename(
        columns={"impact_mean": "TB22"}).join(
        df20.set_index("feature")[["impact_mean"]].rename(
        columns={"impact_mean": "TB20"}), how="outer").fillna(0)
    merged["avg"] = (merged["TB22"] + merged["TB20"]) / 2
    merged = merged.sort_values("avg", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6, len(merged) * 0.35)))
    y = np.arange(len(merged))
    ax.barh(y - 0.2, merged["TB22"], height=0.35, label="TwiBot-22", color="#4C72B0", alpha=0.85)
    ax.barh(y + 0.2, merged["TB20"], height=0.35, label="TwiBot-20", color="#55A868", alpha=0.85)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(merged.index, fontsize=8)
    ax.set_xlabel("Impacto = AUC completo − AUC sin feature\n(positivo = feature aporta)", fontsize=10)
    ax.set_title("LOFO Ablation — Impacto por Feature (signo unificado)", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logging()

    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║  11b — LOFO Ablation signo unificado             ║")
    logger.info("╚══════════════════════════════════════════════════╝")
    logger.info("  Impacto = AUC_completo − AUC_sin_feature")
    logger.info("  Positivo → feature aporta | Negativo → feature perjudica")

    df22 = run_ablation(TB22_FOLDS, "TwiBot-22", SUBSAMPLE_22, logger)
    df20 = run_ablation(TB20_FOLDS, "TwiBot-20", None, logger)

    df_all = pd.concat([df22, df20], ignore_index=True)
    df_all.to_csv(OUTPUT_DIR / "11b_ablation_unified.csv", index=False)

    plot_ablation(df20, df22, OUTPUT_DIR / "11b_ablation_unified.png")

    logger.info(f"\n  Resultados en: {OUTPUT_DIR}")
    logger.info("  DONE ✓")

if __name__ == "__main__":
    main()