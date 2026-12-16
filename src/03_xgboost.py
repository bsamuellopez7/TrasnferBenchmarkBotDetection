#!/usr/bin/env python3
"""
03_xgboost.py
Convertido desde 03_xgboost_twibot20.ipynb / 03_xgboost_twibot22.ipynb.
Un solo script parametrizado por --dataset en vez de duplicar el notebook.

Pipeline: Carga folds -> XGBoost por fold -> Metricas promedio -> plot.
Logica e hiperparametros identicos a los notebooks originales.

RESUME / CHECKPOINTS
  - Todos los folds usan la MISMA GPU (device="cuda"), asi que se procesan
    SECUENCIALMENTE, no en paralelo (a diferencia del preprocesamiento) --
    entrenarlos a la vez competiria por la misma tarjeta y no ganarias nada.
  - Si el modelo de un fold ya existe en disco (models/xgb_<dataset>_fold{n}.pkl),
    NO se reentrena: se carga y solo se recalculan las metricas sobre el
    val set (rapido, sin gastar tiempo de GPU). Si se corta el proceso a
    medio camino, al reanudar retoma justo donde iba sin perder los folds
    ya entrenados.
  - Las metricas de cada fold se guardan incrementalmente (un .json por
    fold en outputs/_checkpoints_xgb_<dataset>/) apenas se calculan, asi
    que la agregacion final siempre puede reconstruirse leyendo lo que
    haya en disco, aunque el proceso muera antes de llegar al resumen.
  - Escrituras de modelo y metricas son atomicas (.tmp + rename).
  - --force ignora todo lo anterior y reentrena los 5 folds desde cero.

USO
  python 03_xgboost.py --dataset twibot20
  python 03_xgboost.py --dataset twibot22
  python 03_xgboost.py --dataset twibot22 --force

Para dejarlo corriendo desatendido:
  nohup python 03_xgboost.py --dataset twibot22 > nohup_xgb22.out 2>&1 &
  tail -f nohup_xgb22.out
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from xgboost import XGBClassifier

N_FOLDS     = 5
RANDOM_SEED = 42
LABEL_COL   = "label"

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

PLOT_COLORS = {"twibot20": "mediumseagreen", "twibot22": "steelblue"}


def setup_logging(dataset):
    log_dir = Path("../outputs/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_dir / f"xgboost_{dataset}_{ts}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(f"xgboost_{dataset}")


def fmt_time(s):
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(int(s), 60)
    return f"{m}m {s:02d}s"


def atomic_dump(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


def atomic_write_json(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def process_fold(fold, dataset, folds_dir, models_dir, ckpt_dir, force, logger):
    model_path = models_dir / f"xgb_{dataset}_fold{fold}.pkl"
    metrics_ckpt = ckpt_dir / f"metrics_fold{fold}.json"

    train_df = pd.read_csv(folds_dir / f"fold{fold}_train.csv")
    val_df   = pd.read_csv(folds_dir / f"fold{fold}_val.csv")
    feature_cols = [c for c in train_df.columns if c != LABEL_COL]

    X_train, y_train = train_df[feature_cols], train_df[LABEL_COL]
    X_val, y_val = val_df[feature_cols], val_df[LABEL_COL]

    t0 = time.time()

    if model_path.exists() and not force:
        logger.info(f"  Fold {fold}: modelo ya entrenado, cargando (sin reentrenar)")
        model = joblib.load(model_path)
    else:
        logger.info(f"  Fold {fold}: entrenando ...")
        logger.info(f"    Train: {X_train.shape} | bot={y_train.mean():.3f}")
        logger.info(f"    Val:   {X_val.shape}   | bot={y_val.mean():.3f}")

        model = XGBClassifier(
            **XGB_PARAMS,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        atomic_dump(model, model_path)

    y_pred = model.predict(X_val)
    y_pred_prob = model.predict_proba(X_val)[:, 1]

    metrics = {
        "fold": fold,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(y_val, y_pred, zero_division=0),
        "Recall": recall_score(y_val, y_pred, zero_division=0),
        "F1": f1_score(y_val, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, y_pred_prob),
    }
    atomic_write_json(metrics, metrics_ckpt)

    logger.info(
        f"  Fold {fold}: Acc={metrics['Accuracy']:.4f}  P={metrics['Precision']:.4f}  "
        f"R={metrics['Recall']:.4f}  F1={metrics['F1']:.4f}  AUC={metrics['ROC-AUC']:.4f} "
        f"[{fmt_time(time.time() - t0)}]"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento XGBoost con checkpoints por fold")
    parser.add_argument("--dataset", required=True, choices=["twibot20", "twibot22"])
    parser.add_argument("--force", action="store_true",
                         help="Ignora modelos ya entrenados y rehace los 5 folds")
    args = parser.parse_args()
    dataset = args.dataset

    logger = setup_logging(dataset)
    logger.info("=" * 60)
    logger.info(f"03_xgboost - {dataset} - con checkpoints por fold")
    logger.info("=" * 60)

    folds_dir = Path(f"../data/{dataset}/processed/folds")
    output_dir = Path("../outputs")
    models_dir = Path("../models")
    ckpt_dir = output_dir / f"_checkpoints_xgb_{dataset}"
    for d in (output_dir, models_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.force:
        for f in ckpt_dir.glob("metrics_fold*.json"):
            f.unlink()
        logger.info("--force: checkpoints de metricas eliminados, se reentrenan los 5 folds")

    t0 = time.time()
    all_metrics = []
    for fold in range(1, N_FOLDS + 1):
        metrics = process_fold(fold, dataset, folds_dir, models_dir, ckpt_dir, args.force, logger)
        all_metrics.append(metrics)

    metrics_df = pd.DataFrame(all_metrics).set_index("fold")
    logger.info("\nMetricas por fold:\n" + metrics_df.round(4).to_string())

    summary = metrics_df.agg(["mean", "std"])
    logger.info("\n-- Promedio +/- std --")
    for col in summary.columns:
        logger.info(f"  {col:<12}: {summary.loc['mean', col]:.4f} +/- {summary.loc['std', col]:.4f}")

    metrics_csv = output_dir / f"{dataset}_xgb_cv_metrics.csv"
    metrics_df.to_csv(metrics_csv)
    logger.info(f"\nGuardado: {metrics_csv}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    folds = metrics_df.index.tolist()
    color = PLOT_COLORS.get(dataset, "steelblue")
    for metric, ax in zip(["F1", "ROC-AUC"], axes):
        ax.plot(folds, metrics_df[metric], marker="o", color=color, linewidth=2)
        ax.axhline(metrics_df[metric].mean(), linestyle="--", color=color, alpha=0.5,
                    label=f"Mean={metrics_df[metric].mean():.4f}")
        ax.set_title(f"{dataset} XGBoost - {metric} por fold")
        ax.set_xlabel("Fold")
        ax.set_ylabel(metric)
        ax.set_xticks(folds)
        ax.legend()
    plt.tight_layout()
    plot_path = output_dir / f"{dataset}_xgb_cv_metrics.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Guardado: {plot_path}")

    logger.info("\n" + "=" * 50)
    logger.info(f"RESUMEN FINAL - {dataset} XGBoost 5-Fold CV")
    logger.info("=" * 50)
    for col in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
        logger.info(f"  {col:<12}: {summary.loc['mean', col]:.4f} +/- {summary.loc['std', col]:.4f}")

    logger.info(f"\nXGBoost {dataset} completado [{fmt_time(time.time() - t0)} total]")


if __name__ == "__main__":
    main()
