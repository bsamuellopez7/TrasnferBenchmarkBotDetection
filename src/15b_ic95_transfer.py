"""
15b_ic95_transfer.py — Punto 5
IC95% por bootstrap para AUC y AP en las tablas de transferencia.
Ambas direcciones: 20→22 y 22→20.
"""

import json, logging, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb
from tqdm import tqdm

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "15b_ic95_transfer"
LOG_DIR    = OUTPUT_DIR / "logs"

TB20_FOLDS = DATA_DIR / "twibot20" / "processed" / "folds"
TB22_FOLDS = DATA_DIR / "twibot22" / "processed" / "folds"

LABEL_COL    = "label"
EXCLUDE_COLS = ["label", "total_activity"]
FOLDS        = 5
SUBSAMPLE_22 = None
SEED         = 42
N_BOOT       = 1000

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
            logging.FileHandler(LOG_DIR / f"ic95_{ts}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("ic95")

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

def bootstrap_ci(y_true, y_prob, n_boot=N_BOOT, seed=SEED):
    """IC95% bootstrap para AUC y AP."""
    rng = np.random.default_rng(seed)
    aucs, aps = [], []
    for _ in range(n_boot):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
        aps.append(average_precision_score(yt, yp))
    return {
        "auc_mean":  round(np.mean(aucs), 4),
        "auc_ci_lo": round(np.percentile(aucs, 2.5), 4),
        "auc_ci_hi": round(np.percentile(aucs, 97.5), 4),
        "ap_mean":   round(np.mean(aps), 4),
        "ap_ci_lo":  round(np.percentile(aps, 2.5), 4),
        "ap_ci_hi":  round(np.percentile(aps, 97.5), 4),
    }

def run_transfer(src_dir, src_sub, tgt_dir, tgt_sub, direction, logger):
    logger.info(f"\n  Dirección: {direction}")
    fold_results = []

    for fold in tqdm(range(1, FOLDS + 1), desc=direction):
        src_train, src_val = load_fold(src_dir, fold, src_sub)
        tgt_train, tgt_val = load_fold(tgt_dir, fold, tgt_sub)

        # Features comunes entre source y target
        feats_src = get_features(src_train)
        feats_tgt = get_features(tgt_val)
        features  = [f for f in feats_src if f in feats_tgt]

        X_tr, y_tr = get_xy(src_train, features)
        X_sv, y_sv = get_xy(src_val,   features)
        X_tv, y_tv = get_xy(tgt_val,   features)

        # Entrenar en source
        spw = (y_tr == 0).sum() / (y_tr == 1).sum()
        model = xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=spw)
        model.fit(X_tr, y_tr, eval_set=[(X_sv, y_sv)], verbose=False)

        # Predicciones en target
        prob_tgt = model.predict_proba(X_tv)[:, 1]

        # Métricas puntuales
        auc_point = roc_auc_score(y_tv.values, prob_tgt)
        ap_point  = average_precision_score(y_tv.values, prob_tgt)

        # Bootstrap IC95%
        ci = bootstrap_ci(y_tv.values, prob_tgt)

        fold_results.append({
            "fold":      fold,
            "direction": direction,
            "auc":       round(auc_point, 4),
            "ap":        round(ap_point,  4),
            **ci,
        })

        logger.info(
            f"    Fold {fold} — AUC={auc_point:.4f} "
            f"IC95%[{ci['auc_ci_lo']:.4f},{ci['auc_ci_hi']:.4f}]  "
            f"AP={ap_point:.4f} IC95%[{ci['ap_ci_lo']:.4f},{ci['ap_ci_hi']:.4f}]"
        )

    df = pd.DataFrame(fold_results)

    # Agregar sobre folds: media de medias, IC pooled
    summary = {
        "direction":    direction,
        "auc_mean":     round(df["auc"].mean(), 4),
        "auc_std":      round(df["auc"].std(),  4),
        "auc_ci_lo":    round(df["auc_ci_lo"].mean(), 4),
        "auc_ci_hi":    round(df["auc_ci_hi"].mean(), 4),
        "ap_mean":      round(df["ap"].mean(), 4),
        "ap_std":       round(df["ap"].std(),  4),
        "ap_ci_lo":     round(df["ap_ci_lo"].mean(), 4),
        "ap_ci_hi":     round(df["ap_ci_hi"].mean(), 4),
    }

    logger.info(f"\n  Resumen {direction}:")
    logger.info(f"    AUC = {summary['auc_mean']:.4f} ± {summary['auc_std']:.4f}  "
                f"IC95%[{summary['auc_ci_lo']:.4f}, {summary['auc_ci_hi']:.4f}]")
    logger.info(f"    AP  = {summary['ap_mean']:.4f} ± {summary['ap_std']:.4f}  "
                f"IC95%[{summary['ap_ci_lo']:.4f}, {summary['ap_ci_hi']:.4f}]")

    return df, summary

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logging()

    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║  15b — IC95% bootstrap para AUC y AP             ║")
    logger.info("╚══════════════════════════════════════════════════╝")
    logger.info(f"  Bootstrap iterations: {N_BOOT}")

    df_20to22, sum_20to22 = run_transfer(
        TB20_FOLDS, None, TB22_FOLDS, SUBSAMPLE_22, "20→22", logger)
    df_22to20, sum_22to20 = run_transfer(
        TB22_FOLDS, SUBSAMPLE_22, TB20_FOLDS, None, "22→20", logger)

    # Guardar
    df_all = pd.concat([df_20to22, df_22to20], ignore_index=True)
    df_all.to_csv(OUTPUT_DIR / "15b_transfer_ic95.csv", index=False)

    with open(OUTPUT_DIR / "15b_transfer_summary.json", "w") as f:
        json.dump({"20_to_22": sum_20to22, "22_to_20": sum_22to20}, f, indent=2)

    # Tabla resumen para el paper
    logger.info("\n" + "="*60)
    logger.info("TABLA PARA EL PAPER")
    logger.info("="*60)
    for s in [sum_20to22, sum_22to20]:
        logger.info(
            f"  {s['direction']:8s} | "
            f"AUC = {s['auc_mean']:.4f} [{s['auc_ci_lo']:.4f}–{s['auc_ci_hi']:.4f}] | "
            f"AP = {s['ap_mean']:.4f} [{s['ap_ci_lo']:.4f}–{s['ap_ci_hi']:.4f}]"
        )

    logger.info(f"\n  Resultados en: {OUTPUT_DIR}")
    logger.info("  DONE ✓")

if __name__ == "__main__":
    main()