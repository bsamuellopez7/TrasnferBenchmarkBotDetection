#!/usr/bin/env python3
"""
06_transfer_crossdataset.py
REESCRITO para resolver la discrepancia con 15b_ic95_transfer.py.

CAMBIO DE FONDO respecto a la version anterior: esta version YA NO hace su
propio preprocesamiento desde el raw (log1p + StandardScaler propios).
En su lugar, usa los folds YA PREPROCESADOS por 02_preprocessing_twibot20/22
(data/*/processed/folds/) -- exactamente la misma fuente de datos que usan
03, 04, 07, 11b, 13b, 14, 14a y 15b. Antes, 06 era la excepcion metodologica
del pipeline (unico script con su propia rama de preprocesamiento), lo que
causaba que su AUC de transferencia 20->22 (0.6026) no coincidiera con el
de 15b (0.5106) para la misma cantidad conceptual.

Metodologia (igual que 15b, para consistencia total):
  Para cada fold 1..5:
    - Entrena en el fold{i}_train.csv del dataset ORIGEN (ya escalado)
    - Evalua en el fold{i}_val.csv del dataset ORIGEN (metrica intra, sanity check)
    - Evalua en el fold{i}_val.csv del dataset DESTINO (metrica de transferencia)
  Se agregan los 5 folds (media +/- std) para cada direccion.

Hiperparametros: Config A (identica a 03/15b/todo el pipeline unificado).

USO
  python 06_transfer_crossdataset.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    RocCurveDisplay, PrecisionRecallDisplay,
)
from xgboost import XGBClassifier

DATA_DIR   = Path("../data")
OUTPUT_DIR = Path("../outputs")

TB20_FOLDS = DATA_DIR / "twibot20" / "processed" / "folds"
TB22_FOLDS = DATA_DIR / "twibot22" / "processed" / "folds"

N_FOLDS     = 5
RANDOM_SEED = 42
LABEL_COL   = "label"

COMMON_FEATURES = [
    "followers", "following", "ratio", "account_age", "tweets_per_day",
    "tweet_count", "verified", "has_url", "has_location", "desc_length",
    "followers_growth", "follow_ratio",
    "avg_hashtags", "avg_mentions", "avg_urls",
    "retweet_ratio",
    "avg_tweet_length", "lexical_diversity", "uppercase_ratio",
]

XGB_PARAMS = dict(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    device="cuda",
    eval_metric="logloss",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)


def load_fold_xy(fold_dir, fold, suffix, features):
    df = pd.read_csv(fold_dir / f"fold{fold}_{suffix}.csv")
    X = df[features].fillna(0).astype(np.float32).values
    y = df[LABEL_COL].astype(int).values
    return X, y


def train_cv_and_transfer(src_dir, tgt_dir, src_name, tgt_name, features, n_folds, seed):
    results = []
    models = []

    print(f"\nTrain: {src_name} -> Test: {tgt_name}")
    print("-" * 45)

    for fold in range(1, n_folds + 1):
        X_train, y_train = load_fold_xy(src_dir, fold, "train", features)
        X_val,   y_val   = load_fold_xy(src_dir, fold, "val",   features)
        X_tgt,   y_tgt   = load_fold_xy(tgt_dir, fold, "val",   features)

        model = XGBClassifier(
            **XGB_PARAMS,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        prob_val = model.predict_proba(X_val)[:, 1]
        auc_val = roc_auc_score(y_val, prob_val)
        ap_val = average_precision_score(y_val, prob_val)

        prob_tgt = model.predict_proba(X_tgt)[:, 1]
        auc_tgt = roc_auc_score(y_tgt, prob_tgt)
        ap_tgt = average_precision_score(y_tgt, prob_tgt)

        results.append({
            "fold": fold, "AUC_val": auc_val, "AP_val": ap_val,
            "AUC_transfer": auc_tgt, "AP_transfer": ap_tgt,
        })
        models.append(model)

        print(f"  Fold {fold}: AUC_val={auc_val:.4f} AP_val={ap_val:.4f} | "
              f"AUC_tgt={auc_tgt:.4f} AP_tgt={ap_tgt:.4f}")

    return pd.DataFrame(results).set_index("fold"), models


def print_summary(results_df, src_name, tgt_name):
    summary = results_df.agg(["mean", "std"])
    print(f"\n{'=' * 50}")
    print(f"Train: {src_name} -> Test: {tgt_name}")
    print(f"{'=' * 50}")
    print("Metricas por fold:")
    print(results_df.round(4).to_string())
    print("\nPromedio +/- std:")
    for col in results_df.columns:
        print(f"  {col:<15}: {summary.loc['mean', col]:.4f} +/- {summary.loc['std', col]:.4f}")
    return summary


def get_best_model(results_df, models, tgt_dir, features):
    best_fold = results_df["AUC_transfer"].idxmax()
    model = models[best_fold - 1]
    X_tgt, y_tgt = load_fold_xy(tgt_dir, best_fold, "val", features)
    probs = model.predict_proba(X_tgt)[:, 1]
    return probs, y_tgt, best_fold


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Features comunes usadas: {len(COMMON_FEATURES)}")
    print("Cargando folds ya preprocesados (02_preprocessing) -- "
          "misma fuente que 03/04/07/11b/13b/14/14a/15b")

    results_22_20, models_22_20 = train_cv_and_transfer(
        TB22_FOLDS, TB20_FOLDS, "TwiBot-22", "TwiBot-20", COMMON_FEATURES, N_FOLDS, RANDOM_SEED)
    results_20_22, models_20_22 = train_cv_and_transfer(
        TB20_FOLDS, TB22_FOLDS, "TwiBot-20", "TwiBot-22", COMMON_FEATURES, N_FOLDS, RANDOM_SEED)

    summary_22_20 = print_summary(results_22_20, "TwiBot-22", "TwiBot-20")
    summary_20_22 = print_summary(results_20_22, "TwiBot-20", "TwiBot-22")

    results_22_20.to_csv(OUTPUT_DIR / "transfer_22to20_metrics.csv")
    results_20_22.to_csv(OUTPUT_DIR / "transfer_20to22_metrics.csv")
    print("\nResultados guardados")

    probs_22_20, y20_best, best_fold_22_20 = get_best_model(
        results_22_20, models_22_20, TB20_FOLDS, COMMON_FEATURES)
    probs_20_22, y22_best, best_fold_20_22 = get_best_model(
        results_20_22, models_20_22, TB22_FOLDS, COMMON_FEATURES)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    disp1 = RocCurveDisplay.from_predictions(y20_best, probs_22_20, ax=axes[0],
                                              name=f"22->20 (fold {best_fold_22_20})")
    disp1.line_.set_color("steelblue")
    disp2 = RocCurveDisplay.from_predictions(y22_best, probs_20_22, ax=axes[0],
                                              name=f"20->22 (fold {best_fold_20_22})")
    disp2.line_.set_color("darkorange")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set_title("Transferencia Cross-Dataset - ROC")

    disp3 = PrecisionRecallDisplay.from_predictions(y20_best, probs_22_20, ax=axes[1],
                                                     name=f"22->20 (fold {best_fold_22_20})")
    disp3.line_.set_color("steelblue")
    disp4 = PrecisionRecallDisplay.from_predictions(y22_best, probs_20_22, ax=axes[1],
                                                     name=f"20->22 (fold {best_fold_20_22})")
    disp4.line_.set_color("darkorange")
    axes[1].set_title("Transferencia Cross-Dataset - Precision-Recall")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "transfer_crossdataset_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    intra22_path = OUTPUT_DIR / "twibot22_xgb_cv_metrics.csv"
    intra20_path = OUTPUT_DIR / "twibot20_xgb_cv_metrics.csv"
    if intra22_path.exists() and intra20_path.exists():
        intra22 = pd.read_csv(intra22_path, index_col=0)
        intra20 = pd.read_csv(intra20_path, index_col=0)

        comparison = pd.DataFrame({
            "Experimento": ["Intra TwiBot-22", "Intra TwiBot-20", "Transfer 22->20", "Transfer 20->22"],
            "AUC_mean": [
                intra22["ROC-AUC"].mean(), intra20["ROC-AUC"].mean(),
                results_22_20["AUC_transfer"].mean(), results_20_22["AUC_transfer"].mean(),
            ],
            "AUC_std": [
                intra22["ROC-AUC"].std(), intra20["ROC-AUC"].std(),
                results_22_20["AUC_transfer"].std(), results_20_22["AUC_transfer"].std(),
            ],
            "AP_mean": [None, None, results_22_20["AP_transfer"].mean(), results_20_22["AP_transfer"].mean()],
            "AP_std": [None, None, results_22_20["AP_transfer"].std(), results_20_22["AP_transfer"].std()],
        })

        print("\nTabla comparativa Intra vs Transfer:")
        print(comparison.round(4).to_string(index=False))
        comparison.to_csv(OUTPUT_DIR / "transfer_vs_intra_comparison.csv", index=False)

        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["steelblue", "mediumseagreen", "darkorange", "crimson"]
        x = np.arange(len(comparison))
        ax.bar(x, comparison["AUC_mean"], yerr=comparison["AUC_std"], color=colors, alpha=0.8, capsize=5)
        ax.set_xticks(x)
        ax.set_xticklabels(comparison["Experimento"], rotation=15, ha="right")
        ax.set_ylabel("AUC (mean +/- std)")
        ax.set_ylim(0.4, 1.0)
        ax.set_title("AUC - Intra-dataset vs Transferencia Cross-Dataset")
        ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="Aleatorio")
        ax.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "transfer_vs_intra_auc.png", dpi=150, bbox_inches="tight")
        plt.close()
    else:
        print("\nMetricas intra-dataset no encontradas -- ejecuta primero 03_xgboost.py para ambos datasets.")

    print("\nTransferencia cross-dataset completada (usando folds oficiales preprocesados)")


if __name__ == "__main__":
    main()