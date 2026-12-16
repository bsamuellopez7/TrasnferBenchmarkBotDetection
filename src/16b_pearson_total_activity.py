"""
16b_pearson_total_activity.py — Punto 3
Confirma con correlación de Pearson que total_activity ≡ tweet_count
en TwiBot-20, para eliminarla de forma coherente en ambos datasets.
"""

import logging, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "16b_pearson"
LOG_DIR    = OUTPUT_DIR / "logs"

TB20_FOLDS = DATA_DIR / "twibot20" / "processed" / "folds"
TB22_FOLDS = DATA_DIR / "twibot22" / "processed" / "folds"

def setup_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / f"pearson_{ts}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("pearson")

def check_correlation(fold_dir, dataset_name, col_a, col_b, logger):
    """Calcula Pearson entre col_a y col_b usando todos los folds."""
    dfs = []
    for fold in range(1, 6):
        p = fold_dir / f"fold{fold}_train.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    if not dfs:
        logger.warning(f"  {dataset_name}: no se encontraron folds")
        return None, None

    df = pd.concat(dfs, ignore_index=True)

    if col_a not in df.columns:
        logger.warning(f"  {dataset_name}: columna '{col_a}' no existe")
        return None, None
    if col_b not in df.columns:
        logger.warning(f"  {dataset_name}: columna '{col_b}' no existe")
        return None, None

    vals_a = df[col_a].fillna(0).values
    vals_b = df[col_b].fillna(0).values

    r, pval = pearsonr(vals_a, vals_b)
    logger.info(f"  {dataset_name} — Pearson({col_a}, {col_b}) = {r:.6f}  p = {pval:.2e}")
    return r, pval

def plot_scatter(fold_dir, dataset_name, col_a, col_b, out_path, r):
    dfs = [pd.read_csv(fold_dir / f"fold{fold}_train.csv")
           for fold in range(1, 6)
           if (fold_dir / f"fold{fold}_train.csv").exists()]
    df = pd.concat(dfs, ignore_index=True).sample(5000, random_state=42)

    if col_a not in df.columns or col_b not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df[col_a], df[col_b], alpha=0.3, s=10, color="#4C72B0")
    ax.set_xlabel(col_a, fontsize=11)
    ax.set_ylabel(col_b, fontsize=11)
    ax.set_title(f"{dataset_name}\nPearson r = {r:.6f}", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logging()

    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║  16b — Pearson total_activity vs tweet_count     ║")
    logger.info("╚══════════════════════════════════════════════════╝")

    results = {}

    # TwiBot-22 (tweet_count existe, total_activity existe)
    r22, p22 = check_correlation(
        TB22_FOLDS, "TwiBot-22", "total_activity", "tweet_count", logger)
    if r22 is not None:
        results["twibot22"] = {"pearson_r": round(r22, 6), "pval": float(p22)}
        plot_scatter(TB22_FOLDS, "TwiBot-22", "total_activity", "tweet_count",
                     OUTPUT_DIR / "pearson_tb22.png", r22)

    # TwiBot-20 (verificar si total_activity existe)
    r20, p20 = check_correlation(
        TB20_FOLDS, "TwiBot-20", "total_activity", "tweet_count", logger)
    if r20 is not None:
        results["twibot20"] = {"pearson_r": round(r20, 6), "pval": float(p20)}
        plot_scatter(TB20_FOLDS, "TwiBot-20", "total_activity", "tweet_count",
                     OUTPUT_DIR / "pearson_tb20.png", r20)

    # Resumen
    import json
    with open(OUTPUT_DIR / "16b_pearson_summary.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"\n  Resultados en: {OUTPUT_DIR}")
    logger.info("  DONE ✓")

if __name__ == "__main__":
    main()