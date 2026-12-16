#!/usr/bin/env python3
"""
05_shap_crossdataset.py
Convertido desde 05_shap_crossdataset.ipynb.

Compara los rankings SHAP de TwiBot-22 y TwiBot-20 sobre las features
comunes (Spearman, scatter, heatmap). Depende de que 04_shap.py ya haya
corrido para ambos datasets (lee twibot22_shap_ranking.csv y
twibot20_shap_ranking.csv de outputs/).

Sin checkpoints: esta etapa solo agrega/compara CSVs ya calculados, no
entrena ni recalcula SHAP -- corre en menos de un segundo, no hay nada
costoso que proteger de una interrupcion.

USO
  python 05_shap_crossdataset.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

OUTPUT_DIR = Path("../outputs")


def main():
    r22_path = OUTPUT_DIR / "twibot22_shap_ranking.csv"
    r20_path = OUTPUT_DIR / "twibot20_shap_ranking.csv"

    for p in (r22_path, r20_path):
        if not p.exists():
            sys.exit(f"ERROR: no existe {p} -- corre 04_shap.py para ambos datasets primero.")

    ranking22 = pd.read_csv(r22_path, index_col=0)
    ranking20 = pd.read_csv(r20_path, index_col=0)

    print("TwiBot-22 features:", ranking22["feature"].tolist())
    print("TwiBot-20 features:", ranking20["feature"].tolist())

    features22 = set(ranking22["feature"].tolist())
    features20 = set(ranking20["feature"].tolist())

    common_features = sorted(features22 & features20)
    only_in_22 = sorted(features22 - features20)
    only_in_20 = sorted(features20 - features22)

    print(f"\nFeatures comunes ({len(common_features)}): {common_features}")
    print(f"Solo en TwiBot-22 ({len(only_in_22)}): {only_in_22}")
    print(f"Solo en TwiBot-20 ({len(only_in_20)}): {only_in_20}")

    r22 = ranking22[ranking22["feature"].isin(common_features)].copy()
    r20 = ranking20[ranking20["feature"].isin(common_features)].copy()

    r22["shap_norm"] = r22["mean_abs_shap"] / r22["mean_abs_shap"].sum()
    r20["shap_norm"] = r20["mean_abs_shap"] / r20["mean_abs_shap"].sum()

    r22["rank"] = r22["mean_abs_shap"].rank(ascending=False).astype(int)
    r20["rank"] = r20["mean_abs_shap"].rank(ascending=False).astype(int)

    comparison = r22[["feature", "shap_norm", "rank"]].merge(
        r20[["feature", "shap_norm", "rank"]], on="feature", suffixes=("_22", "_20")
    ).sort_values("rank_22")
    comparison["rank_diff"] = (comparison["rank_22"] - comparison["rank_20"]).abs()

    print("\nComparacion de rankings SHAP (features comunes):")
    print(comparison.round(4).to_string(index=False))
    comparison.to_csv(OUTPUT_DIR / "shap_crossdataset_comparison.csv", index=False)

    corr, pval = spearmanr(comparison["rank_22"], comparison["rank_20"])
    print(f"\nCorrelacion de Spearman entre rankings SHAP:")
    print(f"  rho = {corr:.4f}")
    print(f"  p   = {pval:.4f}")
    if corr >= 0.7:
        print("  -> Rankings altamente consistentes entre datasets")
    elif corr >= 0.4:
        print("  -> Consistencia moderada entre datasets")
    else:
        print("  -> Rankings poco consistentes -- los datasets difieren en senales discriminativas")

    # Barras agrupadas
    comp_sorted = comparison.sort_values("shap_norm_22", ascending=False)
    x = np.arange(len(comp_sorted))
    width = 0.35
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width / 2, comp_sorted["shap_norm_22"], width, label="TwiBot-22", color="steelblue", alpha=0.8)
    ax.bar(x + width / 2, comp_sorted["shap_norm_20"], width, label="TwiBot-20", color="mediumseagreen", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(comp_sorted["feature"], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Importancia SHAP normalizada")
    ax.set_title(f"SHAP Cross-Dataset - Features comunes\n(Spearman rho={corr:.3f}, p={pval:.4f})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_crossdataset_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Scatter de ranks
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(comparison["rank_22"], comparison["rank_20"], color="purple", alpha=0.7, s=80)
    for _, row in comparison.iterrows():
        ax.annotate(row["feature"], (row["rank_22"], row["rank_20"]),
                    fontsize=7, ha="left", va="bottom", xytext=(3, 3), textcoords="offset points")
    max_rank = len(common_features)
    ax.plot([1, max_rank], [1, max_rank], "k--", alpha=0.3, label="Ranking identico")
    ax.set_xlabel("Rank en TwiBot-22")
    ax.set_ylabel("Rank en TwiBot-20")
    ax.set_title(f"SHAP Cross-Dataset - Scatter de ranks\n(Spearman rho={corr:.3f})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_crossdataset_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Heatmap
    heatmap_data = comparison.set_index("feature")[["shap_norm_22", "shap_norm_20"]]
    heatmap_data.columns = ["TwiBot-22", "TwiBot-20"]
    heatmap_data = heatmap_data.sort_values("TwiBot-22", ascending=False)
    fig, ax = plt.subplots(figsize=(5, 10))
    sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax, linewidths=0.5)
    ax.set_title("SHAP Cross-Dataset - Heatmap importancia normalizada")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_crossdataset_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n=== RESUMEN CROSS-DATASET ===")
    print(f"Features comunes analizadas : {len(common_features)}")
    print(f"Correlacion Spearman        : rho={corr:.4f} (p={pval:.4f})")
    print(f"Feature mas estable         : {comparison.loc[comparison['rank_diff'].idxmin(), 'feature']}")
    print(f"Feature mas discrepante     : {comparison.loc[comparison['rank_diff'].idxmax(), 'feature']}")
    print("\nAnalisis cross-dataset completado")


if __name__ == "__main__":
    main()