"""
09_shap_bootstrap_model.py
==========================
Punto 2 – Bootstrap del modelo (no solo del cálculo SHAP)

Metodología CORRECTA para el paper:
  Por cada iteración bootstrap:
    1. Remuestrea el train set CON reemplazo (mismo tamaño)
    2. Entrena XGBoost desde cero sobre ese sample
    3. Calcula SHAP sobre el val set COMPLETO (fijo)
    4. Rankea features por mean_abs_shap

Esto captura la variabilidad inducida por el proceso de entrenamiento,
no solo el ruido del remuestreo de SHAP values sobre un modelo fijo.

Diferencia clave vs implementación anterior:
  - Antes: modelo fijo → bootstrap de filas para SHAP → rank_std ≈ 0 (artificial)
  - Ahora: bootstrap de train → modelo nuevo → SHAP sobre val fijo → rank_std real

Uso:
    python src/09_shap_bootstrap_model.py

Salida:
    outputs/shap_bootstrap_model_twibot20.csv   (rank_mean, rank_std, ci_95 por feature)
    outputs/shap_bootstrap_model_twibot22.csv
    outputs/shap_bootstrap_model_report.txt
    outputs/shap_bootstrap_model_twibot20.png
    outputs/shap_bootstrap_model_twibot22.png
"""

import warnings
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Rutas ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DATASETS = {
    "twibot20": DATA_DIR / "twibot20" / "processed" / "folds",
    "twibot22": DATA_DIR / "twibot22" / "processed" / "folds",
}
N_FOLDS         = 5
N_BOOTSTRAP     = 200   # subir a 300 si el tiempo es asumible
TARGET          = "label"
RANDOM_SEED     = 42
rng             = np.random.default_rng(RANDOM_SEED)

# ── Parámetros XGBoost (idénticos al baseline) ─────────────────────────────────
XGB_PARAMS = dict(
    n_estimators     = 300,
    max_depth        = 6,
    learning_rate    = 0.1,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    use_label_encoder= False,
    eval_metric      = "logloss",
    random_state     = 42,
    tree_method      = "hist",
    device           = "cuda",   # cambia a "cpu" si hace falta
)

LABEL_MAP = {"bot": 1, "human": 0, 1: 1, 0: 0}

# ── Helpers ────────────────────────────────────────────────────────────────────

def load_folds(folds_path: Path, n_folds: int):
    folds = []
    for k in range(1, n_folds + 1):
        tr = pd.read_csv(folds_path / f"fold{k}_train.csv")
        va = pd.read_csv(folds_path / f"fold{k}_val.csv")
        folds.append((tr, va))
    return folds


def get_features(folds):
    drop = {TARGET, "user_id", "id", "index"}
    return [c for c in folds[0][0].columns if c not in drop]


def encode_labels(series):
    return series.map(LABEL_MAP).astype(int)


def bootstrap_shap(folds, features, n_bootstrap, seed_rng):
    """
    Por cada iteración:
      - Elige un fold aleatorio
      - Remuestrea train con reemplazo
      - Entrena XGBoost
      - Calcula SHAP sobre val completo
      - Retorna DataFrame con rank por iteración
    """
    n_feats      = len(features)
    shap_matrix  = np.zeros((n_bootstrap, n_feats))   # mean_abs_shap por iter

    for i in tqdm(range(n_bootstrap), desc="Bootstrap", ncols=70):
        # Seleccionar fold aleatorio
        fold_idx = seed_rng.integers(0, len(folds))
        tr, va   = folds[fold_idx]

        y_tr = encode_labels(tr[TARGET])
        y_va = encode_labels(va[TARGET])
        X_tr = tr[features].values
        X_va = va[features].values

        # Remuestrear train CON reemplazo
        n_tr    = len(X_tr)
        boot_idx = seed_rng.choice(n_tr, size=n_tr, replace=True)
        X_boot  = X_tr[boot_idx]
        y_boot  = y_tr.values[boot_idx]

        # Entrenar modelo nuevo
        model = xgb.XGBClassifier(**XGB_PARAMS)
        model.fit(X_boot, y_boot, verbose=False)

        # SHAP sobre val COMPLETO (fijo, sin remuestrear)
        explainer   = shap.TreeExplainer(model)
        shap_vals   = explainer.shap_values(X_va)
        shap_matrix[i] = np.abs(shap_vals).mean(axis=0)

    # Ranking por iteración (1 = más importante)
    rank_matrix = np.argsort(np.argsort(-shap_matrix, axis=1), axis=1) + 1

    results = []
    for j, feat in enumerate(features):
        shap_col = shap_matrix[:, j]
        rank_col = rank_matrix[:, j]
        ci_lo, ci_hi = np.percentile(rank_col, [2.5, 97.5])
        results.append({
            "feature"      : feat,
            "shap_mean"    : shap_col.mean(),
            "shap_std"     : shap_col.std(),
            "rank_mean"    : rank_col.mean(),
            "rank_std"     : rank_col.std(),
            "rank_median"  : np.median(rank_col),
            "ci_95_lo"     : ci_lo,
            "ci_95_hi"     : ci_hi,
            "ci_width"     : ci_hi - ci_lo,
        })

    df = (pd.DataFrame(results)
            .sort_values("shap_mean", ascending=False)
            .reset_index(drop=True))
    df.index += 1
    return df


def plot_bootstrap(df, ds_name, out_path):
    """Gráfica de ranking con intervalos de confianza 95%."""
    df_plot = df.sort_values("rank_mean")
    features = df_plot["feature"]
    rank_mean = df_plot["rank_mean"]
    ci_lo     = df_plot["ci_95_lo"]
    ci_hi     = df_plot["ci_95_hi"]

    fig, ax = plt.subplots(figsize=(9, max(5, len(features) * 0.38)))

    y_pos = np.arange(len(features))
    ax.barh(y_pos, rank_mean, xerr=[rank_mean - ci_lo, ci_hi - rank_mean],
            align="center", alpha=0.75, color="steelblue",
            error_kw=dict(elinewidth=1.2, capsize=3, ecolor="gray"))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Rank medio (1 = más importante)")
    ax.set_title(
        f"Bootstrap SHAP — {ds_name.upper()} ({N_BOOTSTRAP} iteraciones)\n"
        f"Barras: rank medio  |  Error: IC 95%"
    )
    ax.axvline(1, color="gray", linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figura guardada: {out_path}")


# ── Pipeline principal ─────────────────────────────────────────────────────────

report_lines = [f"Bootstrap SHAP con reentrenamiento — {N_BOOTSTRAP} iteraciones\n"]

for ds_name, folds_path in DATASETS.items():
    print(f"\n{'='*60}")
    print(f"  Dataset: {ds_name.upper()}  |  Bootstrap: {N_BOOTSTRAP} iters")
    print(f"{'='*60}")

    folds    = load_folds(folds_path, N_FOLDS)
    features = get_features(folds)
    print(f"  Features: {len(features)}  |  Folds: {N_FOLDS}")

    df_boot = bootstrap_shap(folds, features, N_BOOTSTRAP, rng)

    # Guardar CSV
    out_csv = OUTPUT_DIR / f"shap_bootstrap_model_{ds_name}.csv"
    df_boot.to_csv(out_csv)
    print(f"\n  Guardado: {out_csv}")

    # Mostrar tabla
    print(f"\n  Ranking bootstrap — {ds_name.upper()}:")
    print(df_boot[["feature", "shap_mean", "rank_mean", "rank_std",
                   "ci_95_lo", "ci_95_hi"]].to_string())

    # Gráfica
    out_fig = OUTPUT_DIR / f"shap_bootstrap_model_{ds_name}.png"
    plot_bootstrap(df_boot, ds_name, out_fig)

    # Reporte
    report_lines.append(f"\n{'='*60}")
    report_lines.append(f"  {ds_name.upper()}")
    report_lines.append(f"{'='*60}")
    report_lines.append(df_boot.to_string())

    # Comparar con bootstrap anterior (si existe)
    old_path = OUTPUT_DIR / f"{ds_name}_shap_bootstrap_stability.csv"
    if old_path.exists():
        old = pd.read_csv(old_path, index_col=0)
        merged = df_boot[["feature", "rank_mean", "rank_std"]].merge(
            old[["feature", "rank_mean", "rank_std"]],
            on="feature", suffixes=("_nuevo", "_anterior")
        )
        print(f"\n  Comparativa rank_std — anterior vs nuevo:")
        print(merged[["feature", "rank_std_anterior", "rank_std_nuevo"]].to_string())
        report_lines.append("\nComparativa rank_std anterior vs nuevo:")
        report_lines.append(merged.to_string())

# Guardar reporte
report_path = OUTPUT_DIR / "shap_bootstrap_model_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\n\nReporte completo: {report_path}")
print("Listo ✓")
