#!/usr/bin/env python3
"""
04_shap.py
Convertido desde 04_shap_twibot20.ipynb / 04_shap_twibot22.ipynb.
Un solo script parametrizado por --dataset en vez de duplicar el notebook.

Componentes (identicos a los notebooks originales):
  1. Importancia global SHAP con TreeExplainer (5-fold agregado)
  2. Chequeo univariante (AUC por feature)
  3. SHAP sin features dominantes (solo si AUC univariante >= umbral)
  4. Bootstrap del ranking (50 iteraciones, estabilidad)

RESUME / CHECKPOINTS
  - El calculo de SHAP por fold (TreeExplainer sobre el val set) es la
    parte cara del pipeline, sobre todo en TwiBot-22 (200k filas/fold).
    Se checkpointea por fold: shap values (.npy), X_val (.parquet) y
    y_val (.npy) se guardan apenas se calculan. Si el proceso se corta,
    al reanudar los folds ya calculados se cargan del checkpoint en vez
    de recalcular SHAP desde cero.
  - Lo mismo aplica al bloque "SHAP sin features dominantes" (solo corre
    si el chequeo univariante encuentra alguna feature dominante):
    reentrena + calcula SHAP por fold, con el mismo checkpoint por fold.
  - El bootstrap de estabilidad se salta por completo si su CSV final ya
    existe (no se reanuda a medio bootstrap; es rapido una vez que el
    SHAP agregado ya esta en cache, asi que no vale la pena more esfuerzo).
  - --force ignora todos los checkpoints.

  IMPORTANTE: si vienes de una migracion/limpieza reciente, corre la
  PRIMERA vez con --force para asegurar que no reusa algun leftover.

USO
  python 04_shap.py --dataset twibot20
  python 04_shap.py --dataset twibot22 --force

Para dejarlo corriendo desatendido:
  nohup python 04_shap.py --dataset twibot22 > nohup_shap22.out 2>&1 &
  tail -f nohup_shap22.out
"""

import argparse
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
import shap
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

N_FOLDS       = 5
N_BOOTSTRAP   = 50
RANDOM_SEED   = 42
LABEL_COL     = "label"
AUC_THRESHOLD = 0.75

PLOT_COLOR = {"twibot20": "mediumseagreen", "twibot22": "steelblue"}

REDUCED_XGB_PARAMS = dict(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    min_child_weight=5, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
    device="cuda", eval_metric="logloss", random_state=RANDOM_SEED,
)


def setup_logging(dataset):
    log_dir = Path("../outputs/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_dir / f"shap_{dataset}_{ts}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(f"shap_{dataset}")


def fmt_time(s):
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(int(s), 60)
    return f"{m}m {s:02d}s"


def atomic_save_npy(arr, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    np.save(tmp, arr)
    os.replace(str(tmp) + (".npy" if not str(tmp).endswith(".npy") else ""), path)


def _atomic_np_save(arr, path: Path):
    """np.save agrega .npy automaticamente; manejamos eso explicitamente."""
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _atomic_to_parquet(df, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def fold_shap_paths(ckpt_dir, fold, suffix=""):
    return {
        "shap": ckpt_dir / f"fold{fold}{suffix}_shap.npy",
        "xval": ckpt_dir / f"fold{fold}{suffix}_xval.parquet",
        "yval": ckpt_dir / f"fold{fold}{suffix}_yval.npy",
    }


def fold_shap_done(ckpt_dir, fold, suffix=""):
    paths = fold_shap_paths(ckpt_dir, fold, suffix)
    return all(p.exists() for p in paths.values())


def load_fold_shap(ckpt_dir, fold, suffix=""):
    paths = fold_shap_paths(ckpt_dir, fold, suffix)
    shap_values = np.load(paths["shap"])
    X_val = pd.read_parquet(paths["xval"])
    y_val = np.load(paths["yval"])
    return shap_values, X_val, y_val


def save_fold_shap(ckpt_dir, fold, shap_values, X_val, y_val, suffix=""):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    paths = fold_shap_paths(ckpt_dir, fold, suffix)
    _atomic_np_save(shap_values, paths["shap"])
    _atomic_to_parquet(X_val.reset_index(drop=True), paths["xval"])
    _atomic_np_save(y_val, paths["yval"])


def compute_full_shap(dataset, folds_dir, models_dir, ckpt_dir, force, logger):
    """Etapa A: SHAP por fold sobre los modelos ya entrenados (03)."""
    all_shap, all_X, all_y = [], [], []
    feature_cols = None

    for fold in range(1, N_FOLDS + 1):
        t0 = time.time()
        if not force and fold_shap_done(ckpt_dir, fold):
            logger.info(f"  Fold {fold}: SHAP ya calculado, cargando checkpoint")
            shap_values, X_val, y_val = load_fold_shap(ckpt_dir, fold)
        else:
            model = joblib.load(models_dir / f"xgb_{dataset}_fold{fold}.pkl")
            val_df = pd.read_csv(folds_dir / f"fold{fold}_val.csv")
            X_val = val_df[[c for c in val_df.columns if c != LABEL_COL]]
            y_val = val_df[LABEL_COL].values

            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_val)

            save_fold_shap(ckpt_dir, fold, shap_values, X_val, y_val)
            logger.info(f"  Fold {fold}: SHAP calculado [{fmt_time(time.time() - t0)}]")

        if feature_cols is None:
            feature_cols = list(X_val.columns)

        all_shap.append(shap_values)
        all_X.append(X_val)
        all_y.extend(y_val)

    shap_all = np.concatenate(all_shap, axis=0)
    X_all = pd.concat(all_X, axis=0).reset_index(drop=True)
    y_all = np.array(all_y)
    return shap_all, X_all, y_all, feature_cols


def global_importance_and_plots(dataset, shap_all, X_all, feature_cols, output_dir, logger):
    mean_abs_shap = np.abs(shap_all).mean(axis=0)
    shap_importance = pd.DataFrame({
        "feature": feature_cols, "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_importance.index += 1
    logger.info(f"Ranking SHAP global - {dataset}:\n" + shap_importance.to_string())
    shap_importance.to_csv(output_dir / f"{dataset}_shap_ranking.csv")

    plt.figure()
    shap.summary_plot(shap_all, X_all, feature_names=feature_cols, show=False)
    plt.title(f"{dataset} - SHAP Beeswarm (5-Fold)")
    plt.tight_layout()
    plt.savefig(output_dir / f"{dataset}_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_all, X_all, feature_names=feature_cols, plot_type="bar", show=False)
    plt.title(f"{dataset} - SHAP Importancia Global (5-Fold)")
    plt.tight_layout()
    plt.savefig(output_dir / f"{dataset}_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Plots SHAP (beeswarm, bar) guardados")


def univariate_check(dataset, X_all, y_all, feature_cols, output_dir, logger):
    univariate_aucs = {}
    for feat in feature_cols:
        x_feat = X_all[feat].values
        try:
            auc = roc_auc_score(y_all, x_feat)
            auc = max(auc, 1 - auc)
        except Exception:
            auc = 0.5
        univariate_aucs[feat] = auc

    univariate_df = pd.DataFrame({
        "feature": list(univariate_aucs.keys()), "AUC": list(univariate_aucs.values()),
    }).sort_values("AUC", ascending=False).reset_index(drop=True)
    univariate_df.index += 1
    logger.info(f"AUC univariante (umbral dominante: {AUC_THRESHOLD}):\n" + univariate_df.round(4).to_string())
    univariate_df.to_csv(output_dir / f"{dataset}_univariate_auc.csv")

    dominant_features = univariate_df[univariate_df["AUC"] >= AUC_THRESHOLD]["feature"].tolist()
    logger.info(f"Features dominantes (AUC >= {AUC_THRESHOLD}): {dominant_features}")

    color = PLOT_COLOR.get(dataset, "steelblue")
    colors = ["crimson" if auc >= AUC_THRESHOLD else color for auc in univariate_df["AUC"]]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(univariate_df["feature"][::-1], univariate_df["AUC"][::-1], color=colors[::-1])
    ax.axvline(AUC_THRESHOLD, color="red", linestyle="--", alpha=0.7, label=f"Umbral dominante ({AUC_THRESHOLD})")
    ax.axvline(0.5, color="gray", linestyle=":", alpha=0.5, label="Aleatorio (0.5)")
    ax.set_xlabel("AUC Univariante")
    ax.set_title(f"{dataset} - AUC univariante por feature")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"{dataset}_univariate_auc.png", dpi=150, bbox_inches="tight")
    plt.close()

    return dominant_features


def compute_reduced_shap(dataset, dominant_features, feature_cols, folds_dir,
                          ckpt_dir, output_dir, force, logger):
    """Etapa D: reentrena + SHAP sin las features dominantes, con checkpoint por fold."""
    logger.info(f"Reentrenando sin: {dominant_features}")
    reduced_cols = [f for f in feature_cols if f not in dominant_features]

    all_shap_r, all_X_r = [], []
    for fold in range(1, N_FOLDS + 1):
        t0 = time.time()
        if not force and fold_shap_done(ckpt_dir, fold, suffix="_reduced"):
            logger.info(f"  Fold {fold} reducido: ya calculado, cargando checkpoint")
            shap_r, X_val, _ = load_fold_shap(ckpt_dir, fold, suffix="_reduced")
        else:
            train_df = pd.read_csv(folds_dir / f"fold{fold}_train.csv")
            val_df = pd.read_csv(folds_dir / f"fold{fold}_val.csv")

            X_train, y_train = train_df[reduced_cols], train_df[LABEL_COL]
            X_val, y_val = val_df[reduced_cols], val_df[LABEL_COL]

            model_r = XGBClassifier(
                **REDUCED_XGB_PARAMS,
                scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            )
            model_r.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

            exp_r = shap.TreeExplainer(model_r)
            shap_r = exp_r.shap_values(X_val)
            save_fold_shap(ckpt_dir, fold, shap_r, X_val, y_val.values, suffix="_reduced")
            logger.info(f"  Fold {fold} reducido: entrenado + SHAP [{fmt_time(time.time() - t0)}]")

        all_shap_r.append(shap_r)
        all_X_r.append(X_val)

    shap_reduced = np.concatenate(all_shap_r, axis=0)
    X_reduced = pd.concat(all_X_r, axis=0).reset_index(drop=True)

    plt.figure()
    shap.summary_plot(shap_reduced, X_reduced, feature_names=reduced_cols, plot_type="bar", show=False)
    plt.title(f"{dataset} - SHAP sin features dominantes ({dominant_features})")
    plt.tight_layout()
    plt.savefig(output_dir / f"{dataset}_shap_reduced.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs_reduced = np.abs(shap_reduced).mean(axis=0)
    shap_reduced_df = pd.DataFrame({
        "feature": reduced_cols, "mean_abs_shap": mean_abs_reduced,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_reduced_df.index += 1
    logger.info("Ranking SHAP reducido:\n" + shap_reduced_df.to_string())
    shap_reduced_df.to_csv(output_dir / f"{dataset}_shap_ranking_reduced.csv")


def bootstrap_stability(dataset, shap_all, feature_cols, output_dir, force, logger):
    out_csv = output_dir / f"{dataset}_shap_bootstrap_stability.csv"
    if not force and out_csv.exists():
        logger.info(f"Bootstrap de estabilidad ya existe ({out_csv}), se omite")
        return

    logger.info(f"Bootstrap del ranking SHAP ({N_BOOTSTRAP} iteraciones)...")
    t0 = time.time()
    np.random.seed(RANDOM_SEED)

    n_samples = shap_all.shape[0]
    bootstrap_ranks = np.zeros((N_BOOTSTRAP, len(feature_cols)))

    for b in range(N_BOOTSTRAP):
        idx = np.random.choice(n_samples, size=n_samples, replace=True)
        shap_boot = shap_all[idx]
        mean_boot = np.abs(shap_boot).mean(axis=0)
        ranks = pd.Series(mean_boot).rank(ascending=False).values
        bootstrap_ranks[b] = ranks
        if (b + 1) % 10 == 0:
            logger.info(f"  Bootstrap {b + 1}/{N_BOOTSTRAP}")

    rank_mean = bootstrap_ranks.mean(axis=0)
    rank_std = bootstrap_ranks.std(axis=0)
    stability_df = pd.DataFrame({
        "feature": feature_cols, "rank_mean": rank_mean, "rank_std": rank_std,
    }).sort_values("rank_mean").reset_index(drop=True)
    stability_df.index += 1
    logger.info("Estabilidad del ranking:\n" + stability_df.round(2).to_string())
    stability_df.to_csv(out_csv)

    top15 = stability_df.head(15)
    color = PLOT_COLOR.get(dataset, "steelblue")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top15["feature"][::-1], top15["rank_mean"][::-1],
            xerr=top15["rank_std"][::-1], color=color, alpha=0.7, capsize=4)
    ax.set_xlabel("Rank promedio (menor = mas importante)")
    ax.set_title(f"{dataset} - Estabilidad del ranking SHAP ({N_BOOTSTRAP} bootstraps)")
    plt.tight_layout()
    plt.savefig(output_dir / f"{dataset}_shap_bootstrap.png", dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Bootstrap de estabilidad completado [{fmt_time(time.time() - t0)}]")


def main():
    parser = argparse.ArgumentParser(description="Analisis SHAP con checkpoints por fold")
    parser.add_argument("--dataset", required=True, choices=["twibot20", "twibot22"])
    parser.add_argument("--force", action="store_true",
                         help="Ignora checkpoints y recalcula todo desde cero")
    args = parser.parse_args()
    dataset = args.dataset

    logger = setup_logging(dataset)
    logger.info("=" * 60)
    logger.info(f"04_shap - {dataset} - con checkpoints por fold")
    logger.info("=" * 60)

    folds_dir = Path(f"../data/{dataset}/processed/folds")
    models_dir = Path("../models")
    output_dir = Path("../outputs")
    ckpt_dir = output_dir / f"_checkpoints_shap_{dataset}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.force and ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir)
        logger.info("--force: checkpoints de SHAP eliminados")

    t0 = time.time()

    logger.info("Etapa A: SHAP por fold (5-fold agregado)")
    shap_all, X_all, y_all, feature_cols = compute_full_shap(
        dataset, folds_dir, models_dir, ckpt_dir, args.force, logger)
    logger.info(f"SHAP shape: {shap_all.shape}  |  X shape: {X_all.shape}")

    logger.info("\nEtapa B: importancia global + plots")
    global_importance_and_plots(dataset, shap_all, X_all, feature_cols, output_dir, logger)

    logger.info("\nEtapa C: chequeo univariante")
    dominant_features = univariate_check(dataset, X_all, y_all, feature_cols, output_dir, logger)

    if dominant_features:
        logger.info("\nEtapa D: SHAP sin features dominantes")
        compute_reduced_shap(dataset, dominant_features, feature_cols, folds_dir,
                              ckpt_dir, output_dir, args.force, logger)
    else:
        logger.info("\nEtapa D: sin features dominantes, se omite")

    logger.info("\nEtapa E: bootstrap de estabilidad del ranking")
    bootstrap_stability(dataset, shap_all, feature_cols, output_dir, args.force, logger)

    logger.info(f"\nAnalisis SHAP {dataset} completado [{fmt_time(time.time() - t0)} total]")


if __name__ == "__main__":
    main()
