#!/usr/bin/env python3
"""
02_preprocessing_twibot22.py
Convertido desde 02_preprocessing_twibot22.ipynb — TwiBot-22 completo (~1M filas).

Pipeline: Carga → Limpieza → Log1p → 5-Fold Estratificado → StandardScaler
por fold → Guardado. Lógica y valores idénticos al notebook original; lo
que cambia es la resiliencia y el uso de hardware:

RESUME / CHECKPOINTS
  - Etapa 1 (carga + limpieza + log1p) se guarda en un checkpoint
    (.parquet). Si el script se corta y lo vuelves a correr, esta etapa
    NO se repite — se carga directo del checkpoint.
  - Etapa 2 (folds): cada fold se considera terminado si sus 3 archivos
    de salida ya existen (scaler + train.csv + val.csv). Si el script se
    corta a medio proceso, al reejecutar solo se recalculan los folds
    que faltaron.
  - Todas las escrituras a disco son atómicas (se escribe a un .tmp y se
    renombra al final), para que un corte de luz a medio `to_csv` no deje
    un archivo corrupto que el script de resume interprete como "listo".
  - Usa --force para ignorar todo lo anterior y reprocesar desde cero.

USO DE HARDWARE (Quantum)
  - Esta etapa (StandardScaler + StratifiedKFold de scikit-learn, sobre
    pandas) es intrínsecamente CPU-bound: no hay ganancia real de GPU
    aquí — el GPU de Quantum se aprovecha en las etapas de entrenamiento
    XGBoost/SHAP (03 en adelante), no en este preprocesamiento.
  - Lo que SÍ es paralelizable: los 5 folds son independientes entre sí
    (cada uno ajusta su propio scaler solo sobre su train). Se procesan
    en paralelo con joblib sobre todos los núcleos de CPU disponibles
    (--jobs -1 por defecto), en vez de un for secuencial.

USO
  python 02_preprocessing_twibot22.py                 # corre / resume
  python 02_preprocessing_twibot22.py --force          # reprocesa todo
  python 02_preprocessing_twibot22.py --jobs 8         # limita a 8 núcleos
  python 02_preprocessing_twibot22.py --skip-plot      # omite el plot log1p

Para dejarlo corriendo desatendido (recomendado dado el tamaño del CSV):
  nohup python 02_preprocessing_twibot22.py > /dev/null 2>&1 &
  # el progreso real queda en outputs/logs/preprocessing_twibot22_*.log
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

# ── Rutas (idénticas al notebook — correr desde notebooks/, o ajustar) ───────
INPUT_PATH  = Path("../data/twibot22/raw/dataset_raw_eda.csv")
OUTPUT_DIR  = Path("../data/twibot22/processed")
FOLD_DIR    = OUTPUT_DIR / "folds"
CHECKPOINT  = OUTPUT_DIR / "_checkpoint_cleaned.parquet"
LOG_DIR     = Path("../outputs/logs")
PLOT_PATH   = Path("../outputs/twibot22_log1p_effect.png")

RANDOM_SEED = 42
N_FOLDS     = 5
TARGET      = "label"

BINARY_FEATURES = ["verified", "has_url", "has_location"]

LOG_FEATURES = [
    "ratio", "tweets_per_day", "followers_growth", "follow_ratio",
    "total_activity", "network_ratio", "followers", "following",
    "tweet_count", "in_degree", "out_degree",
]

NUMERIC_FEATURES = [
    "followers", "following", "ratio", "account_age", "tweets_per_day",
    "tweet_count", "desc_length", "in_degree", "out_degree",
    "followers_growth", "follow_ratio", "total_activity", "network_ratio",
    "engagement_score", "avg_hashtags", "avg_mentions", "avg_urls",
    "retweet_ratio", "original_tweet_ratio", "avg_tweet_length",
    "lexical_diversity", "emoji_ratio", "uppercase_ratio", "punctuation_ratio",
]

ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES


# ── Helpers ───────────────────────────────────────────────────────────────────

def setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / f"preprocessing_twibot22_{ts}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("preprocess_tb22")


def fmt_time(s):
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(int(s), 60)
    return f"{m}m {s:02d}s"


def atomic_to_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_dump(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


def atomic_to_parquet(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


# ── Etapa 1: carga + limpieza + log1p (checkpointed) ─────────────────────────

def load_and_clean(logger, force):
    if force and CHECKPOINT.exists():
        logger.info("--force: eliminando checkpoint de limpieza existente")
        CHECKPOINT.unlink()

    if CHECKPOINT.exists():
        logger.info(f"Checkpoint encontrado en {CHECKPOINT} — cargando en vez de reprocesar")
        logger.info("(usa --force para ignorar el checkpoint y reprocesar desde el CSV crudo)")
        df = pd.read_parquet(CHECKPOINT)
        logger.info(f"Shape cargado desde checkpoint: {df.shape}")
        return df

    t0 = time.time()
    logger.info(f"Cargando {INPUT_PATH} ...")
    df = pd.read_csv(INPUT_PATH)
    logger.info(f"Shape: {df.shape}  [{fmt_time(time.time() - t0)}]")

    logger.info("Distribucion de clases:")
    logger.info(df[TARGET].value_counts().to_string())
    logger.info(f"Balance: {df[TARGET].value_counts(normalize=True).round(3).to_dict()}")

    nulls = df.isnull().sum()
    if nulls.sum() > 0:
        logger.info("Valores nulos por columna:\n" + nulls[nulls > 0].to_string())
    else:
        logger.info("Sin valores nulos")

    before = len(df)
    df = df.drop_duplicates(subset="author_id")
    logger.info(f"Duplicados eliminados: {before - len(df)}")

    for col in NUMERIC_FEATURES:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"  Imputado {col} con mediana={median_val:.4f}")

    df["label_enc"] = (df[TARGET] == "bot").astype(int)
    logger.info(f"Shape tras limpieza: {df.shape}")

    skew_before = df[LOG_FEATURES].skew().round(2)
    for col in LOG_FEATURES:
        min_val = df[col].min()
        if min_val < 0:
            df[col] = df[col] - min_val
            logger.info(f"  {col}: shift aplicado ({min_val:.4f})")
        df[col] = np.log1p(df[col])
    skew_after = df[LOG_FEATURES].skew().round(2)
    comparison = pd.DataFrame({"skew_antes": skew_before, "skew_despues": skew_after})
    logger.info("Skewness antes vs despues de log1p:\n" + comparison.to_string())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_to_parquet(df, CHECKPOINT)
    logger.info(f"Checkpoint guardado: {CHECKPOINT}  [{fmt_time(time.time() - t0)} total]")
    return df


def save_log1p_plot(df, logger):
    """Solo ilustrativo — si falla no debe tumbar el pipeline."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sample_cols = ["followers", "ratio", "tweet_count", "follow_ratio"]
        df_orig = pd.read_csv(INPUT_PATH, usecols=sample_cols)

        fig, axes = plt.subplots(2, 4, figsize=(16, 6))
        for i, col in enumerate(sample_cols):
            axes[0, i].hist(df_orig[col], bins=50, color="steelblue", alpha=0.7, edgecolor="none")
            axes[0, i].set_title(f"{col}\noriginal (skew={df_orig[col].skew():.1f})", fontsize=8)
            axes[1, i].hist(df[col], bins=50, color="darkorange", alpha=0.7, edgecolor="none")
            axes[1, i].set_title(f"{col}\nlog1p (skew={df[col].skew():.1f})", fontsize=8)

        plt.suptitle("TwiBot-22 - Efecto de log1p", fontsize=11)
        plt.tight_layout()
        PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Plot guardado: {PLOT_PATH}")
    except Exception as e:
        logger.warning(f"No se pudo generar el plot de log1p (no critico, se continua): {e}")


# ── Etapa 2: folds (checkpointed por fold, paralelizado) ─────────────────────

def fold_is_done(fold):
    files = [
        FOLD_DIR / f"scaler_fold{fold}.pkl",
        FOLD_DIR / f"fold{fold}_train.csv",
        FOLD_DIR / f"fold{fold}_val.csv",
    ]
    return all(f.exists() for f in files)


def process_fold(fold, train_idx, val_idx, X, y, num_idx, force):
    if not force and fold_is_done(fold):
        return {"fold": fold, "skipped": True}

    t0 = time.time()
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_train_scaled[:, num_idx] = scaler.fit_transform(X_train[:, num_idx])
    X_val_scaled[:, num_idx] = scaler.transform(X_val[:, num_idx])

    atomic_dump(scaler, FOLD_DIR / f"scaler_fold{fold}.pkl")

    train_df = pd.DataFrame(X_train_scaled, columns=ALL_FEATURES)
    train_df["label"] = y_train
    val_df = pd.DataFrame(X_val_scaled, columns=ALL_FEATURES)
    val_df["label"] = y_val

    atomic_to_csv(train_df, FOLD_DIR / f"fold{fold}_train.csv")
    atomic_to_csv(val_df, FOLD_DIR / f"fold{fold}_val.csv")

    return {
        "fold": fold,
        "skipped": False,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "bot_train": float(y_train.mean()),
        "bot_val": float(y_val.mean()),
        "elapsed": time.time() - t0,
    }


def generate_folds(df, logger, n_jobs, force):
    FOLD_DIR.mkdir(parents=True, exist_ok=True)

    X = df[ALL_FEATURES].values
    y = df["label_enc"].values
    num_idx = [ALL_FEATURES.index(f) for f in NUMERIC_FEATURES]

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    splits = list(enumerate(skf.split(X, y), start=1))

    if not force:
        already_done = [f for f, _ in splits if fold_is_done(f)]
        if already_done:
            logger.info(f"Folds ya completos (se omiten): {already_done}")

    logger.info(f"Generando {N_FOLDS} folds estratificados (n_jobs={n_jobs})...")
    logger.info(f"Semilla: {RANDOM_SEED}")

    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(process_fold)(fold, train_idx, val_idx, X, y, num_idx, force)
        for fold, (train_idx, val_idx) in splits
    )

    for r in sorted(results, key=lambda r: r["fold"]):
        if r["skipped"]:
            logger.info(f"Fold {r['fold']}: ya existia, omitido (usa --force para rehacer)")
        else:
            logger.info(
                f"Fold {r['fold']}: train={r['n_train']:,} | val={r['n_val']:,} | "
                f"bot_train={r['bot_train']:.3f} | bot_val={r['bot_val']:.3f} "
                f"[{fmt_time(r['elapsed'])}]"
            )

    logger.info(f"Todos los folds procesados en {fmt_time(time.time() - t0)}")
    logger.info(f"Folds guardados en: {FOLD_DIR}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Preprocesamiento TwiBot-22 con checkpoints")
    parser.add_argument("--force", action="store_true",
                         help="Ignora checkpoints y reprocesa todo desde cero")
    parser.add_argument("--jobs", type=int, default=-1,
                         help="Nucleos CPU para procesar folds en paralelo (-1 = todos)")
    parser.add_argument("--skip-plot", action="store_true",
                         help="Omite la generacion del plot de log1p (mas rapido)")
    args = parser.parse_args()

    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("02_preprocessing_twibot22 - con checkpoints")
    logger.info("=" * 60)

    t0 = time.time()
    df = load_and_clean(logger, args.force)

    if not args.skip_plot:
        save_log1p_plot(df, logger)

    generate_folds(df, logger, n_jobs=args.jobs, force=args.force)

    logger.info(f"\nPreprocesamiento TwiBot-22 completado [{fmt_time(time.time() - t0)} total]")


if __name__ == "__main__":
    main()