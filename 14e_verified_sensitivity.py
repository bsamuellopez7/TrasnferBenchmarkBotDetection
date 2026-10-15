"""
14e_verified_sensitivity.py
Sensibilidad del subconjunto estable a la feature 'verified'.

Corre el mismo procedimiento de 14a (criterios A, B y C) dos veces:
  1) con las 19 features comunes (debe reproducir el subconjunto de 14a)
  2) sin 'verified' (18 features)

Reutiliza constantes y funciones de 14a (protocolo identico: un modelo por
dataset, semilla 42, scale_pos_weight, SHAP sobre submuestra estratificada).
Colocar en src/ junto a 14a y ejecutar:  python 14e_verified_sensitivity.py
Salida: outputs/14e_verified_sensitivity.csv
"""
import importlib.util
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

# Importa 14a como modulo (el nombre empieza con un digito, por eso importlib).
spec = importlib.util.spec_from_file_location(
    "a14", Path(__file__).resolve().parent / "14a_stable_subset_formal.py")
a14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a14)

LOFO_THRESHOLD = 0.005  # mismo umbral del criterio C de 14a


def run(label, common, X20, y20, X22, y22):
    print("\n" + "#" * 60)
    print(f"# {label}: {len(common)} features")
    print("#" * 60)

    # Criterio A: top-10 SHAP en ambos datasets (mismo modelo que 14a).
    s20 = a14.get_shap_importance(X20[common], y20, a14.RANDOM_SEED)
    s22 = a14.get_shap_importance(X22[common], y22, a14.RANDOM_SEED)
    crit_a = set(s20.head(10).index) & set(s22.head(10).index)
    print("  A (top-10 en ambos):", sorted(crit_a))

    # Criterio B: KS entre datasets, por clase; pasa si KS < umbral en >= 1 clase.
    ks = {}
    for f in common:
        k_bots = ks_2samp(X20.loc[y20 == 1, f].dropna(),
                          X22.loc[y22 == 1, f].dropna()).statistic
        k_hum = ks_2samp(X20.loc[y20 == 0, f].dropna(),
                         X22.loc[y22 == 0, f].dropna()).statistic
        ks[f] = (k_bots, k_hum)
    crit_b = {f for f, (kb, kh) in ks.items()
              if min(kb, kh) < a14.KS_THRESHOLD}
    cand = sorted(crit_a & crit_b)
    print("  B (KS < %.2f en >=1 clase):" % a14.KS_THRESHOLD, sorted(crit_b))
    print("  Candidatos A y B:", cand)
    for f in cand:
        print(f"    {f:20s} KS_bots={ks[f][0]:.4f}  KS_humans={ks[f][1]:.4f}")

    # Criterio C: LOFO dentro de los candidatos (como en 14a).
    lofo = {}
    if len(cand) >= 2:
        b1 = roc_auc_score(y22, a14.train_predict(X20[cand], y20, X22[cand]))
        b2 = roc_auc_score(y20, a14.train_predict(X22[cand], y22, X20[cand]))
        print(f"  Baseline candidatos: 20->22 AUC={b1:.4f}  22->20 AUC={b2:.4f}")
        for f in cand:
            sub = [c for c in cand if c != f]
            d1 = b1 - roc_auc_score(y22, a14.train_predict(X20[sub], y20, X22[sub]))
            d2 = b2 - roc_auc_score(y20, a14.train_predict(X22[sub], y22, X20[sub]))
            lofo[f] = (d1, d2, abs(d1) > LOFO_THRESHOLD or abs(d2) > LOFO_THRESHOLD)
            print(f"    {f:20s} D20->22={d1:+.4f}  D22->20={d2:+.4f}  "
                  f"{'OK' if lofo[f][2] else 'NO'}")
        subset = sorted(f for f in cand if lofo[f][2])
    else:
        print("  Menos de 2 candidatos: LOFO no aplicable.")
        subset = []
    print("  SUBCONJUNTO ESTABLE:", subset)

    return {
        "run": label, "n_features": len(common),
        "A": ";".join(sorted(crit_a)), "A_and_B": ";".join(cand),
        "stable_subset": ";".join(subset),
    }


if __name__ == "__main__":
    X20, y20 = a14.concat_folds(a14.load_folds(a14.FOLDS_20))
    X22, y22 = a14.concat_folds(a14.load_folds(a14.FOLDS_22))
    common = [f for f in X20.columns.intersection(X22.columns)
              if f not in a14.EXCLUDE_FROM_COMMON]

    rows = [
        run("con verified", common, X20, y20, X22, y22),
        run("sin verified", [f for f in common if f != "verified"],
            X20, y20, X22, y22),
    ]
    out = a14.OUT / "14e_verified_sensitivity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nGuardado:", out)
    print("COPIA Y PEGA la salida completa en la conversacion.")
