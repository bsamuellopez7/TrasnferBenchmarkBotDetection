#!/usr/bin/env python3
"""
12_threshold_calibration.py
Calibracion de umbral en transferencia cross-dataset.

Hipotesis: la caida de AUC/F1 en la transferencia 20->22 puede deberse en
parte a descalibracion del umbral (el modelo se entrena con ~56% de bots
en TwiBot-20 pero TwiBot-22 tiene ~14%), no solo a perdida real de poder
discriminativo.

CORRECCIONES APLICADAS respecto al script original:
  - use_label_encoder=False eliminado -- ese parametro ya no existe en
    XGBoost 2.x y su sola presencia causa un TypeError al instanciar el
    clasificador.
  - XGB_PARAMS actualizado a Config A (la unica config del pipeline).
  - STABLE_FEATURES actualizado al subconjunto oficial confirmado por
    14a bajo Config A: verified, avg_tweet_length, following (antes: el
    set viejo de 5 features).
  - Ya NO preprocesa desde el raw con su propio StandardScaler -- usa los
    folds ya preprocesados por 02 (misma fuente que 03/04/06/07/11b/13b/
    14/14a/15b/17), para que el resultado sea consistente y comparable
    con el resto del pipeline.
  - Corre 5-fold CV (como 06/15b) en vez de un solo split train/test, para
    reportar media +/- std en vez de un unico numero puntual.
  - Corre la calibracion en DOS escenarios: (A) las 19 features comunes
    (para alimentar directamente la Tabla 6 del paper, que reporta la
    transferencia con el modelo completo) y (B) el subconjunto estable
    oficial de 3 features (para comparar si la calibracion ayuda igual
    en el modelo reducido).

USO
  python 12_threshold_calibration.py
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TB20_FOLDS = DATA_DIR / "twibot20" / "processed" / "folds"
TB22_FOLDS = DATA_DIR / "twibot22" / "processed" / "folds"

LABEL_COL   = "label"
RANDOM_SEED = 42
N_FOLDS     = 5

COMMON_FEATURES_19 = [
    "followers", "following", "ratio", "account_age", "tweets_per_day",
    "tweet_count", "verified", "has_url", "has_location", "desc_length",
    "followers_growth", "follow_ratio",
    "avg_hashtags", "avg_mentions", "avg_urls",
    "retweet_ratio",
    "avg_tweet_length", "lexical_diversity", "uppercase_ratio",
]

# Subconjunto estable OFICIAL confirmado por 14a bajo Config A
STABLE_SUBSET_3 = ["verified", "avg_tweet_length", "following"]

SCENARIOS = {
    "19_features": COMMON_FEATURES_19,
    "stable_subset_3": STABLE_SUBSET_3,
}

# Config A -- la unica config del pipeline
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
)


def load_fold_xy(fold_dir, fold, suffix, features):
    df = pd.read_csv(fold_dir / f"fold{fold}_{suffix}.csv")
    X = df[features].fillna(0).astype(np.float32).values
    y = df[LABEL_COL].astype(int).values
    return X, y


def metrics_at_threshold(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
    }


def find_optimal_threshold(y_true, probs):
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    idx = np.argmax(f1s)
    return thresholds[idx] if idx < len(thresholds) else 0.5


def run_direction_cv(src_dir, tgt_dir, features, n_folds, seed):
    fold_rows = []
    last_probs, last_y = None, None

    for fold in range(1, n_folds + 1):
        X_train, y_train = load_fold_xy(src_dir, fold, "train", features)
        X_tgt_val, y_tgt_val = load_fold_xy(tgt_dir, fold, "val", features)

        model = xgb.XGBClassifier(
            **XGB_PARAMS,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        )
        model.fit(X_train, y_train, verbose=False)
        probs = model.predict_proba(X_tgt_val)[:, 1]

        auc = roc_auc_score(y_tgt_val, probs)
        ap = average_precision_score(y_tgt_val, probs)
        m_default = metrics_at_threshold(y_tgt_val, probs, 0.5)
        opt_thr = find_optimal_threshold(y_tgt_val, probs)
        m_opt = metrics_at_threshold(y_tgt_val, probs, opt_thr)

        fold_rows.append({
            "fold": fold, "auc": auc, "ap": ap, "opt_thr": opt_thr,
            "f1_default": m_default["f1"], "precision_default": m_default["precision"],
            "recall_default": m_default["recall"],
            "f1_opt": m_opt["f1"], "precision_opt": m_opt["precision"], "recall_opt": m_opt["recall"],
        })
        last_probs, last_y = probs, y_tgt_val  # para graficar (ultimo fold)

    return pd.DataFrame(fold_rows), last_probs, last_y


def summarize(df):
    return {
        "auc_mean": df["auc"].mean(), "auc_std": df["auc"].std(),
        "ap_mean": df["ap"].mean(), "ap_std": df["ap"].std(),
        "f1_default_mean": df["f1_default"].mean(), "f1_default_std": df["f1_default"].std(),
        "f1_opt_mean": df["f1_opt"].mean(), "f1_opt_std": df["f1_opt"].std(),
        "opt_thr_mean": df["opt_thr"].mean(),
        "delta_f1": df["f1_opt"].mean() - df["f1_default"].mean(),
    }


def main():
    directions = [
        ("20to22", TB20_FOLDS, TB22_FOLDS, "TwiBot-20 -> TwiBot-22"),
        ("22to20", TB22_FOLDS, TB20_FOLDS, "TwiBot-22 -> TwiBot-20"),
    ]

    all_summaries = []
    plot_data = {}

    for scenario_name, features in SCENARIOS.items():
        print("=" * 65)
        print(f"Escenario: {scenario_name} ({len(features)} features)")
        print("=" * 65)

        for key, src_dir, tgt_dir, label in directions:
            print(f"\n  {label}")
            print("  " + "-" * 55)
            fold_df, last_probs, last_y = run_direction_cv(src_dir, tgt_dir, features, N_FOLDS, RANDOM_SEED)
            summary = summarize(fold_df)

            print(f"  AUC = {summary['auc_mean']:.4f}+/-{summary['auc_std']:.4f}  "
                  f"AP = {summary['ap_mean']:.4f}+/-{summary['ap_std']:.4f}")
            print(f"  F1 (thr=0.5)  = {summary['f1_default_mean']:.4f}+/-{summary['f1_default_std']:.4f}")
            print(f"  F1 (thr=opt.) = {summary['f1_opt_mean']:.4f}+/-{summary['f1_opt_std']:.4f}  "
                  f"(umbral medio optimo = {summary['opt_thr_mean']:.4f})")
            print(f"  DeltaF1 (opt - defecto) = {summary['delta_f1']:+.4f}")

            if summary["delta_f1"] > 0.05:
                print("  -> Mejora significativa: problema parcialmente de CALIBRACION")
            else:
                print("  -> Mejora marginal: problema principalmente de DISCRIMINACION")

            row = {"scenario": scenario_name, "direction": key, "direction_label": label, **summary}
            all_summaries.append(row)
            plot_data[(scenario_name, key)] = {
                "probs": last_probs, "y": last_y,
                "opt_thr": summary["opt_thr_mean"], "label": label,
                "auc": summary["auc_mean"], "ap": summary["ap_mean"],
            }

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(OUTPUT_DIR / "threshold_calibration.csv", index=False)
    print(f"\nGuardado: {OUTPUT_DIR / 'threshold_calibration.csv'}")

    # ── Graficas (una figura por escenario) ──────────────────────────────────
    for scenario_name in SCENARIOS:
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        for col, (key, _, _, label) in enumerate(directions):
            d = plot_data[(scenario_name, key)]
            probs, y_test, opt_thr, auc, ap = d["probs"], d["y"], d["opt_thr"], d["auc"], d["ap"]

            ax_roc = axes[col][0]
            fpr, tpr, _ = roc_curve(y_test, probs)
            ax_roc.plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.4f}")
            ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")
            ax_roc.set_title(f"ROC — {label} (last fold)")
            ax_roc.legend(loc="lower right")

            ax_pr = axes[col][1]
            prec, rec, thr_pr = precision_recall_curve(y_test, probs)
            f1s = 2 * prec * rec / (prec + rec + 1e-9)
            ax_pr.plot(rec, prec, color="darkorange", lw=2, label=f"AP = {ap:.4f}")
            ax_pr.axhline(y_test.mean(), color="gray", linestyle=":", lw=1,
                          label=f"Baseline ({y_test.mean():.2%} bots)")
            if len(thr_pr) > 0:
                idx_05 = np.argmin(np.abs(thr_pr - 0.5))
                idx_opt = np.argmin(np.abs(thr_pr - opt_thr))
                ax_pr.scatter(rec[idx_05], prec[idx_05], color="red", zorder=5, s=80,
                              label=f"thr=0.5 (F1={f1s[idx_05]:.3f})")
                ax_pr.scatter(rec[idx_opt], prec[idx_opt], color="green", zorder=5, s=80, marker="*",
                              label=f"thr={opt_thr:.3f} (F1={f1s[idx_opt]:.3f})")
            ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
            ax_pr.set_title(f"Precision-Recall — {label} (last fold)")
            ax_pr.legend(loc="upper right", fontsize=8)

        plt.suptitle(f"Threshold calibration — {scenario_name}", fontsize=12, y=1.01)
        plt.tight_layout()
        out_fig = OUTPUT_DIR / f"threshold_curves_{scenario_name}.png"
        plt.savefig(out_fig, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Figura guardada: {out_fig}")

    print("\nListo")


if __name__ == "__main__":
    main()