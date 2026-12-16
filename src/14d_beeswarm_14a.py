"""
14d_beeswarm_14a.py
Beeswarm SHAP de TwiBot-22 (19 features comunes) con el MISMO protocolo que
14a_stable_subset_formal.py: un XGBoost (semilla 42, scale_pos_weight)
entrenado con el dataset completo y SHAP sobre una submuestra estratificada
de hasta SHAP_SAMPLE_SIZE usuarios.

Reutiliza constantes y funciones de 14a (no duplica la configuracion).
Colocar en src/ junto a 14a y ejecutar:  python 14d_beeswarm_14a.py
Salida: outputs/twibot22_shap_beeswarm_14a.png
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

# Importa 14a como modulo (el nombre empieza con un digito, por eso importlib).
spec = importlib.util.spec_from_file_location(
    "a14", Path(__file__).resolve().parent / "14a_stable_subset_formal.py")
a14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a14)


def beeswarm(dataset_name, folds_dir, common, out_name):
    # Mismo dataset completo que usa 14a (union de los cinco _val.csv).
    X, y = a14.concat_folds(a14.load_folds(folds_dir))
    X = X[common]

    # Mismo modelo que get_shap_importance() de 14a.
    spw = (y == 0).sum() / (y == 1).sum()
    model = xgb.XGBClassifier(
        **{**a14.XGB_PARAMS, "random_state": a14.RANDOM_SEED},
        scale_pos_weight=spw)
    model.fit(X, y)

    # Misma submuestra estratificada para SHAP.
    Xs, _ = a14.shap_subsample(X, y, a14.SHAP_SAMPLE_SIZE, a14.RANDOM_SEED)
    vals = shap.TreeExplainer(model).shap_values(Xs)

    plt.figure()
    shap.summary_plot(vals, Xs, max_display=len(common), show=False)
    plt.title(f"{dataset_name} - SHAP Beeswarm, {len(common)} common features "
              f"(single model, seed {a14.RANDOM_SEED})", fontsize=11)
    plt.tight_layout()
    out = a14.OUT / out_name
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print("Guardado:", out)


if __name__ == "__main__":
    X20, _ = a14.concat_folds(a14.load_folds(a14.FOLDS_20))
    X22, _ = a14.concat_folds(a14.load_folds(a14.FOLDS_22))
    common = [f for f in X20.columns.intersection(X22.columns)
              if f not in a14.EXCLUDE_FROM_COMMON]
    beeswarm("TwiBot-22", a14.FOLDS_22, common, "twibot22_shap_beeswarm_14a.png")
