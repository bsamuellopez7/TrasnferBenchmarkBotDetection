#!/usr/bin/env python3
"""
18_domain_adaptation_coral_kmm.py
Experimento de domain adaptation (CORAL y KMM) para la transferencia
cross-dataset TwiBot-20 <-> TwiBot-22. Reconstruido desde cero -- el
codigo original de `domain_adaptatio_socialbots_v2` no se encontro ni en
Quantum ni en la laptop, asi que este es un experimento nuevo, consistente
con el resto del pipeline (folds oficiales de 02, 19 features comunes,
Config A).

METODOS
  Baseline    : XGBoost entrenado directo en origen, evaluado en destino
                (sin adaptacion) -- se reusa el numero ya confirmado de
                15b_ic95_transfer.py en vez de recalcularlo.
  CORAL       : alinea la matriz de covarianza de las features de origen
                con la de destino (transformacion lineal barata, escala
                con el numero de FEATURES al cuadrado, no con el numero
                de filas -- corre sobre el dataset de origen completo).
  KMM         : reponderar las muestras de origen para que su distribucion
                en un espacio de kernel RBF se parezca a la de destino.
                La matriz de kernel escala con el CUADRADO del numero de
                filas, asi que solo es viable sobre una submuestra
                (--n-kmm-samples, default 2000) tanto de origen como de
                destino para resolver el problema de optimizacion; el
                clasificador final se entrena sobre esa submuestra
                reponderada (no sobre el dataset de origen completo).

Para cada fold 1..5 y cada direccion (20->22, 22->20):
  - CORAL: transforma X_source_train, entrena, evalua en X_target_val real.
  - KMM: submuestra X_source_train y X_target_train, calcula pesos KMM,
    entrena con esos pesos, evalua en X_target_val real.
Se agregan los 5 folds (media +/- std) por metodo y direccion.

CHECKPOINTS: cada combinacion (metodo, direccion, fold) se guarda apenas
se calcula en un JSON incremental -- si el proceso se corta (KMM puede
tardar), al reanudar solo se recalculan las combinaciones faltantes.
--force ignora el checkpoint.

USO
  python 18_domain_adaptation_coral_kmm.py
  python 18_domain_adaptation_coral_kmm.py --n-kmm-samples 1500
  python 18_domain_adaptation_coral_kmm.py --force
"""

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from scipy.optimize import Bounds, LinearConstraint, minimize
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
CKPT_PATH  = OUTPUT_DIR / "18_domain_adaptation_checkpoint.json"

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
    n_jobs=-1,
)

# Baseline ya confirmado por 15b_ic95_transfer.py bajo Config A (no se
# recalcula aqui, se reutiliza para la tabla comparativa final).
BASELINE_AUC = {"20to22": 0.5236, "22to20": 0.7841}
BASELINE_AP  = {"20to22": 0.1468, "22to20": 0.7572}


def load_fold_xy(fold_dir, fold, suffix, features):
    df = pd.read_csv(fold_dir / f"fold{fold}_{suffix}.csv")
    X = df[features].fillna(0).astype(np.float64).values
    y = df[LABEL_COL].astype(int).values
    return X, y


def stratified_subsample(X, y, n, seed):
    if n >= len(X):
        return X, y
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    n_pos = max(1, int(n * len(idx_pos) / len(y)))
    n_neg = n - n_pos
    sel = np.concatenate([
        rng.choice(idx_pos, size=min(n_pos, len(idx_pos)), replace=False),
        rng.choice(idx_neg, size=min(n_neg, len(idx_neg)), replace=False),
    ])
    return X[sel], y[sel]


# ── CORAL ─────────────────────────────────────────────────────────────────────

def coral_transform(Xs, Xt, reg=1e-3):
    """Alinea la covarianza de Xs con la de Xt (Sun & Saenko 2016)."""
    Cs = np.cov(Xs, rowvar=False) + reg * np.eye(Xs.shape[1])
    Ct = np.cov(Xt, rowvar=False) + reg * np.eye(Xt.shape[1])
    Cs_inv_sqrt = fractional_matrix_power(Cs, -0.5)
    Ct_sqrt = fractional_matrix_power(Ct, 0.5)
    Xs_aligned = Xs @ Cs_inv_sqrt @ Ct_sqrt
    return np.real(Xs_aligned)


# ── KMM ───────────────────────────────────────────────────────────────────────

def kmm_weights(Xs, Xt, B=1000.0, gamma=None):
    """Pesos KMM (Huang et al. 2007) via QP con scipy.optimize (SLSQP)."""
    ns, nt = len(Xs), len(Xt)
    if gamma is None:
        gamma = 1.0 / Xs.shape[1]
    eps = B / np.sqrt(ns)

    K = rbf_kernel(Xs, Xs, gamma=gamma)
    kappa = (float(ns) / nt) * rbf_kernel(Xs, Xt, gamma=gamma).sum(axis=1)

    def objective(beta):
        return 0.5 * beta @ K @ beta - kappa @ beta

    def objective_grad(beta):
        return K @ beta - kappa

    bounds = Bounds(0, B)
    lin_constraint = LinearConstraint(np.ones((1, ns)), ns * (1 - eps), ns * (1 + eps))
    beta0 = np.ones(ns)

    res = minimize(objective, beta0, jac=objective_grad, method="SLSQP",
                    bounds=bounds, constraints=[lin_constraint],
                    options={"maxiter": 200, "ftol": 1e-6})
    return np.clip(res.x, 0, B)


# ── Checkpoint ────────────────────────────────────────────────────────────────

def load_checkpoint():
    if CKPT_PATH.exists():
        with open(CKPT_PATH) as f:
            return json.load(f)
    return {}


def save_checkpoint(results):
    tmp = CKPT_PATH.with_suffix(".tmp.json")
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, CKPT_PATH)


def fmt_time(s):
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(int(s), 60)
    return f"{m}m {s:02d}s"


# ── Experimento por fold ──────────────────────────────────────────────────────

def run_fold(method, direction, fold, src_dir, tgt_dir, features, n_kmm, force, results, logger_print):
    key = f"{method}_{direction}_fold{fold}"
    if not force and key in results:
        logger_print(f"  [{key}] ya calculado, se omite")
        return results[key]

    t0 = time.time()
    Xs_tr, ys_tr = load_fold_xy(src_dir, fold, "train", features)
    Xt_tr, yt_tr = load_fold_xy(tgt_dir, fold, "train", features)
    Xt_val, yt_val = load_fold_xy(tgt_dir, fold, "val", features)

    if method == "coral":
        Xs_aligned = coral_transform(Xs_tr, Xt_tr)
        model = XGBClassifier(
            **XGB_PARAMS,
            scale_pos_weight=(ys_tr == 0).sum() / (ys_tr == 1).sum(),
        )
        model.fit(Xs_aligned, ys_tr, verbose=False)
        proba = model.predict_proba(Xt_val)[:, 1]

    elif method == "kmm":
        Xs_sub, ys_sub = stratified_subsample(Xs_tr, ys_tr, n_kmm, RANDOM_SEED)
        Xt_sub, _ = stratified_subsample(Xt_tr, yt_tr, n_kmm, RANDOM_SEED)
        weights = kmm_weights(Xs_sub, Xt_sub)
        model = XGBClassifier(
            **XGB_PARAMS,
            scale_pos_weight=(ys_sub == 0).sum() / (ys_sub == 1).sum(),
        )
        model.fit(Xs_sub, ys_sub, sample_weight=weights, verbose=False)
        proba = model.predict_proba(Xt_val)[:, 1]

    else:
        raise ValueError(method)

    auc = roc_auc_score(yt_val, proba)
    ap = average_precision_score(yt_val, proba)
    elapsed = time.time() - t0

    logger_print(f"  [{key}] AUC={auc:.4f}  AP={ap:.4f}  [{fmt_time(elapsed)}]")

    result = {"auc": round(float(auc), 4), "ap": round(float(ap), 4), "elapsed_s": round(elapsed, 1)}
    results[key] = result
    save_checkpoint(results)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-kmm-samples", type=int, default=2000,
                         help="Tamano de submuestra origen/destino para KMM (default 2000)")
    parser.add_argument("--force", action="store_true",
                         help="Ignora el checkpoint y recalcula todo")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.force and CKPT_PATH.exists():
        CKPT_PATH.unlink()

    results = load_checkpoint()
    t0 = time.time()

    directions = [
        ("20to22", TB20_FOLDS, TB22_FOLDS),
        ("22to20", TB22_FOLDS, TB20_FOLDS),
    ]

    print("=" * 60)
    print("18 - Domain Adaptation: CORAL y KMM")
    print("=" * 60)
    print(f"Features comunes: {len(COMMON_FEATURES)}")
    print(f"Submuestra KMM: {args.n_kmm_samples}")

    for method in ["coral", "kmm"]:
        print(f"\n--- Metodo: {method.upper()} ---")
        for direction, src_dir, tgt_dir in directions:
            print(f" Direccion: {direction}")
            for fold in range(1, N_FOLDS + 1):
                run_fold(method, direction, fold, src_dir, tgt_dir, COMMON_FEATURES,
                          args.n_kmm_samples, args.force, results, print)

    # ── Agregacion ────────────────────────────────────────────────────────────
    rows = []
    for method in ["baseline", "coral", "kmm"]:
        for direction in ["20to22", "22to20"]:
            if method == "baseline":
                rows.append({
                    "method": "baseline", "direction": direction,
                    "auc_mean": BASELINE_AUC[direction], "auc_std": None,
                    "ap_mean": BASELINE_AP[direction], "ap_std": None,
                })
            else:
                aucs = [results[f"{method}_{direction}_fold{f}"]["auc"] for f in range(1, N_FOLDS + 1)]
                aps = [results[f"{method}_{direction}_fold{f}"]["ap"] for f in range(1, N_FOLDS + 1)]
                rows.append({
                    "method": method, "direction": direction,
                    "auc_mean": round(float(np.mean(aucs)), 4), "auc_std": round(float(np.std(aucs)), 4),
                    "ap_mean": round(float(np.mean(aps)), 4), "ap_std": round(float(np.std(aps)), 4),
                })

    summary_df = pd.DataFrame(rows)
    print("\n" + "=" * 60)
    print("TABLA PARA EL PAPER — Domain Adaptation (CORAL / KMM)")
    print("=" * 60)
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUTPUT_DIR / "18_domain_adaptation_summary.csv", index=False)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    methods = ["baseline", "coral", "kmm"]
    colors = {"baseline": "gray", "coral": "steelblue", "kmm": "darkorange"}
    x = np.arange(2)
    width = 0.25
    for i, method in enumerate(methods):
        sub = summary_df[summary_df["method"] == method].set_index("direction")
        means = [sub.loc["20to22", "auc_mean"], sub.loc["22to20", "auc_mean"]]
        stds = [sub.loc["20to22", "auc_std"] or 0, sub.loc["22to20", "auc_std"] or 0]
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, label=method,
               color=colors[method], alpha=0.85, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["20->22", "22->20"])
    ax.axhline(0.5, color="black", linestyle=":", alpha=0.4, label="Aleatorio")
    ax.set_ylabel("AUC")
    ax.set_title("Transferencia cross-dataset: Baseline vs CORAL vs KMM")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "18_domain_adaptation_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nGuardado: outputs/18_domain_adaptation_summary.csv")
    print(f"Guardado: outputs/18_domain_adaptation_comparison.png")
    print(f"\nTiempo total: {fmt_time(time.time() - t0)}")
    print("\nCompletado")


if __name__ == "__main__":
    main()
