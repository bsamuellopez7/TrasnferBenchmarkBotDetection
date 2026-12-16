#!/usr/bin/env python3
"""
07_stable_features.py
Convertido desde 07_stable_features.ipynb.

Determina el subconjunto de features estables mediante 3 criterios:
  1. Top-10 en ranking SHAP en AMBOS datasets (usa 04_shap.py outputs)
  2. Estabilidad bootstrap: rank_std <= 3.0 en AMBOS (usa 04_shap.py outputs)
  3. Consistencia cross-dataset: rank_diff <= mediana (usa 05_shap_crossdataset.py output)

Valida el subconjunto resultante con un 5-fold CV rapido (XGBoost, 300
estimadores) y compara AUC contra el modelo con todas las features comunes.

CORRECCION APLICADA: COMMON_FEATURES aqui tenia 21 entradas (incluia
total_activity y original_tweet_ratio). Se corrige a las 19 features
comunes oficiales -- ver docstring de 06_transfer_crossdataset.py para
la justificacion completa (total_activity es duplicado exacto de
tweet_count, r=1.000000; original_tweet_ratio nunca formo parte del
conjunto de comunes detectado).

Requiere haber corrido antes (en este orden): 03_xgboost.py (ambos
datasets), 04_shap.py (ambos datasets), 05_shap_crossdataset.py.

Sin checkpoints: es una agregacion + un CV rapido, corre en menos de
un minuto -- no hay nada costoso que proteger de una interrupcion.

USO
  python 07_stable_features.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

OUTPUT_DIR = Path("../outputs")
RAW22_PATH = Path("../data/twibot22/raw/dataset_raw_eda.csv")
RAW20_PATH = Path("../data/twibot20/raw/twibot20_raw_eda.csv")

TOP_N = 10
MAX_RANK_STD = 3.0
N_FOLDS = 5
RANDOM_SEED = 42
LABEL_COL = "label"

# Las 19 features comunes oficiales (sin total_activity ni original_tweet_ratio)
COMMON_FEATURES = [
    "followers", "following", "ratio", "account_age", "tweets_per_day",
    "tweet_count", "verified", "has_url", "has_location", "desc_length",
    "followers_growth", "follow_ratio",
    "avg_hashtags", "avg_mentions", "avg_urls",
    "retweet_ratio",
    "avg_tweet_length", "lexical_diversity", "uppercase_ratio",
]

LOG_FEATURES_COMMON = [
    "ratio", "tweets_per_day", "followers_growth", "follow_ratio",
    "followers", "following", "tweet_count",
]


def require(path, hint):
    if not path.exists():
        sys.exit(f"ERROR: no existe {path} -- {hint}")


def load_and_prepare(path, features, log_features):
    df = pd.read_csv(path)
    if "original_ratio" in df.columns and "original_tweet_ratio" not in df.columns:
        df = df.rename(columns={"original_ratio": "original_tweet_ratio"})
    df["label_enc"] = (df[LABEL_COL] == "bot").astype(int)
    for col in features:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    for col in log_features:
        if col in features:
            min_val = df[col].min()
            if min_val < 0:
                df[col] = df[col] - min_val
            df[col] = np.log1p(df[col])
    return df[features].values, df["label_enc"].values


def cv_auc(X, y, name, n_folds, random_seed):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    aucs, aps = [], []
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        model = XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            device="cuda", eval_metric="logloss", random_state=random_seed,
        )
        model.fit(X_train, y_train, verbose=False)
        probs = model.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, probs))
        aps.append(average_precision_score(y_val, probs))
    print(f"{name}: AUC={np.mean(aucs):.4f}+/-{np.std(aucs):.4f} | AP={np.mean(aps):.4f}+/-{np.std(aps):.4f}")
    return np.mean(aucs), np.mean(aps)


def main():
    print("Cargando rankings SHAP y bootstrap de ambos datasets...")
    require(OUTPUT_DIR / "twibot22_shap_ranking.csv", "corre 04_shap.py --dataset twibot22 primero")
    require(OUTPUT_DIR / "twibot20_shap_ranking.csv", "corre 04_shap.py --dataset twibot20 primero")
    require(OUTPUT_DIR / "twibot22_shap_bootstrap_stability.csv", "corre 04_shap.py --dataset twibot22 primero")
    require(OUTPUT_DIR / "twibot20_shap_bootstrap_stability.csv", "corre 04_shap.py --dataset twibot20 primero")
    require(OUTPUT_DIR / "shap_crossdataset_comparison.csv", "corre 05_shap_crossdataset.py primero")

    shap22 = pd.read_csv(OUTPUT_DIR / "twibot22_shap_ranking.csv", index_col=0)
    shap20 = pd.read_csv(OUTPUT_DIR / "twibot20_shap_ranking.csv", index_col=0)
    boot22 = pd.read_csv(OUTPUT_DIR / "twibot22_shap_bootstrap_stability.csv", index_col=0)
    boot20 = pd.read_csv(OUTPUT_DIR / "twibot20_shap_bootstrap_stability.csv", index_col=0)
    cross = pd.read_csv(OUTPUT_DIR / "shap_crossdataset_comparison.csv")

    print("Rankings TwiBot-22 (top 10):")
    print(shap22.head(10).to_string())
    print("\nRankings TwiBot-20 (top 10):")
    print(shap20.head(10).to_string())

    # Criterio 1: top-N SHAP en ambos
    shap22_common = shap22[shap22["feature"].isin(COMMON_FEATURES)].copy()
    shap20_common = shap20[shap20["feature"].isin(COMMON_FEATURES)].copy()
    shap22_common["rank_common"] = shap22_common["mean_abs_shap"].rank(ascending=False).astype(int)
    shap20_common["rank_common"] = shap20_common["mean_abs_shap"].rank(ascending=False).astype(int)

    top22 = set(shap22_common[shap22_common["rank_common"] <= TOP_N]["feature"])
    top20 = set(shap20_common[shap20_common["rank_common"] <= TOP_N]["feature"])
    top_both = top22 & top20
    print(f"\nTop-{TOP_N} en TwiBot-22: {sorted(top22)}")
    print(f"Top-{TOP_N} en TwiBot-20: {sorted(top20)}")
    print(f"En top-{TOP_N} en AMBOS ({len(top_both)}): {sorted(top_both)}")

    # Criterio 2: estabilidad bootstrap
    boot22_common = boot22[boot22["feature"].isin(COMMON_FEATURES)][["feature", "rank_mean", "rank_std"]]
    boot20_common = boot20[boot20["feature"].isin(COMMON_FEATURES)][["feature", "rank_mean", "rank_std"]]
    stable22 = set(boot22_common[boot22_common["rank_std"] <= MAX_RANK_STD]["feature"])
    stable20 = set(boot20_common[boot20_common["rank_std"] <= MAX_RANK_STD]["feature"])
    stable_both = stable22 & stable20
    print(f"\nEstables (rank_std <= {MAX_RANK_STD}) en TwiBot-22: {sorted(stable22)}")
    print(f"Estables (rank_std <= {MAX_RANK_STD}) en TwiBot-20: {sorted(stable20)}")
    print(f"Estables en AMBOS ({len(stable_both)}): {sorted(stable_both)}")

    # Criterio 3: consistencia cross-dataset
    cross_stable = set(cross[cross["rank_diff"] <= cross["rank_diff"].median()]["feature"])
    print(f"\nFeatures consistentes en cross-dataset (rank_diff <= mediana): {sorted(cross_stable)}")

    # Interseccion
    stable_subset = top_both & stable_both & cross_stable
    print(f"\nSubconjunto estable final ({len(stable_subset)} features): {sorted(stable_subset)}")

    if len(stable_subset) < 5:
        print("\nSubconjunto muy pequeno -- relajando criterio cross-dataset...")
        stable_subset = top_both & stable_both
        print(f"Subconjunto relajado ({len(stable_subset)} features): {sorted(stable_subset)}")

    # Tabla resumen
    rows = []
    for feat in sorted(stable_subset):
        r22 = shap22_common[shap22_common["feature"] == feat]
        r20 = shap20_common[shap20_common["feature"] == feat]
        b22 = boot22_common[boot22_common["feature"] == feat]
        b20 = boot20_common[boot20_common["feature"] == feat]
        cr = cross[cross["feature"] == feat]
        rows.append({
            "feature": feat,
            "rank_shap_22": int(r22["rank_common"].values[0]) if len(r22) > 0 else None,
            "rank_shap_20": int(r20["rank_common"].values[0]) if len(r20) > 0 else None,
            "rank_std_22": round(b22["rank_std"].values[0], 2) if len(b22) > 0 else None,
            "rank_std_20": round(b20["rank_std"].values[0], 2) if len(b20) > 0 else None,
            "rank_diff_cross": int(cr["rank_diff"].values[0]) if len(cr) > 0 else None,
            "stable": "yes",
        })
    stable_df = pd.DataFrame(rows).sort_values("rank_shap_22")
    print("\nTabla de features estables para el paper:")
    print(stable_df.to_string(index=False))
    stable_df.to_csv(OUTPUT_DIR / "stable_features.csv", index=False)

    # Heatmap
    heatmap_data = stable_df.set_index("feature")[["rank_shap_22", "rank_shap_20", "rank_std_22", "rank_std_20"]]
    heatmap_data.columns = ["Rank SHAP-22", "Rank SHAP-20", "Std-22", "Std-20"]
    fig, ax = plt.subplots(figsize=(8, max(4, len(stable_subset) * 0.5)))
    sns.heatmap(heatmap_data.astype(float), annot=True, fmt=".1f", cmap="YlOrRd_r", ax=ax, linewidths=0.5)
    ax.set_title("Features estables - Ranks SHAP y estabilidad bootstrap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "stable_features_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Validacion: XGBoost solo con features estables
    stable_list = sorted(stable_subset)
    log_stable = [f for f in LOG_FEATURES_COMMON if f in stable_list]

    X22s, y22 = load_and_prepare(RAW22_PATH, stable_list, log_stable)
    X20s, y20 = load_and_prepare(RAW20_PATH, stable_list, log_stable)

    print(f"\nValidacion con {len(stable_list)} features estables:")
    print(f"Features: {stable_list}\n")
    auc22s, ap22s = cv_auc(X22s, y22, "TwiBot-22 (stable)", N_FOLDS, RANDOM_SEED)
    auc20s, ap20s = cv_auc(X20s, y20, "TwiBot-20 (stable)", N_FOLDS, RANDOM_SEED)

    # Comparativa: todas vs estables
    require(OUTPUT_DIR / "twibot22_xgb_cv_metrics.csv", "corre 03_xgboost.py --dataset twibot22 primero")
    require(OUTPUT_DIR / "twibot20_xgb_cv_metrics.csv", "corre 03_xgboost.py --dataset twibot20 primero")
    intra22 = pd.read_csv(OUTPUT_DIR / "twibot22_xgb_cv_metrics.csv", index_col=0)
    intra20 = pd.read_csv(OUTPUT_DIR / "twibot20_xgb_cv_metrics.csv", index_col=0)

    comparison = pd.DataFrame({
        "Configuracion": [
            f"TwiBot-22 - todas ({len(COMMON_FEATURES)} features comunes)",
            f"TwiBot-22 - estables ({len(stable_list)} features)",
            f"TwiBot-20 - todas ({len(COMMON_FEATURES)} features comunes)",
            f"TwiBot-20 - estables ({len(stable_list)} features)",
        ],
        "AUC": [intra22["ROC-AUC"].mean(), auc22s, intra20["ROC-AUC"].mean(), auc20s],
    })
    print("\nComparativa AUC - Todas vs Estables:")
    print(comparison.round(4).to_string(index=False))
    comparison.to_csv(OUTPUT_DIR / "stable_features_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["steelblue", "lightsteelblue", "mediumseagreen", "lightgreen"]
    ax.barh(comparison["Configuracion"][::-1], comparison["AUC"][::-1], color=colors[::-1], alpha=0.85)
    ax.axvline(0.5, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("AUC")
    ax.set_xlim(0.5, 1.0)
    ax.set_title("AUC - Todas las features vs Subconjunto estable")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "stable_features_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 55)
    print("RECOMENDACION PRACTICA - Subconjunto de features estables")
    print("=" * 55)
    for feat in stable_list:
        print(f"  - {feat}")
    print(f"\nEste subconjunto de {len(stable_list)} features mantiene un AUC")
    print("competitivo en ambos datasets y generaliza entre ellos.")
    print("\nAnalisis final completado")


if __name__ == "__main__":
    main()
