"""
14a_stable_subset_formal.py
Subset estable formal con criterio triple (version revisada):
  (A) Top-10 SHAP en AMBOS datasets (rankings del bootstrap reentrenado)
  (B) KS drift: estadistico KS < 0.15 en al menos una clase (bots o humanos)
      JUSTIFICACION: con N grande el p-value tiene potencia casi infinita y
      cualquier diferencia minima produce p~0. El estadistico KS mide
      magnitud real del drift.
  (C) Leave-One-Feature-Out: |DeltaAUC| > 0.005 en al menos una direccion transfer

CORRECCIONES APLICADAS respecto al script original migrado de Windows:
  - BASE_DIR ya no esta hardcodeado a una ruta de Windows -- se calcula
    dinamicamente a partir de la ubicacion del script.
  - 'total_activity' se excluye explicitamente de las features comunes
    (duplicado exacto de tweet_count, Pearson r=1.000000, ver
    16b_pearson_total_activity.py) -- config oficial de 19 features.
  - --force: si el resultado final ya existe, no vuelve a correr todo
    el SHAP+LOFO (computo pesado).

Este es el resultado OFICIAL a reportar en el paper para el criterio B
(responde directamente a la correccion de Ruben sobre el cambio 4->5
features y el criterio de rank).

USO
  python 14a_stable_subset_formal.py
  python 14a_stable_subset_formal.py --force
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import xgboost as xgb
import shap
import time
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

BASE     = Path(__file__).resolve().parent.parent
FOLDS_20 = BASE / "data" / "twibot20" / "processed" / "folds"
FOLDS_22 = BASE / "data" / "twibot22" / "processed" / "folds"
OUT      = BASE / "outputs"
OUT.mkdir(exist_ok=True)

RANDOM_SEED      = 42
SHAP_SAMPLE_SIZE = 50_000
KS_THRESHOLD     = 0.15
TARGET           = "label"

EXCLUDE_FROM_COMMON = {"total_activity"}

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
)


def fmt_time(s):
    if s < 60: return f"{s:.0f}s"
    m, s = divmod(int(s), 60)
    return f"{m}m {s:02d}s"


def load_folds(fold_dir: Path):
    """Concatena SOLO los val sets de los 5 folds -- en un stratified
    k-fold, los 5 val sets son disjuntos entre si y juntos reconstruyen
    el dataset completo EXACTAMENTE UNA VEZ (sin duplicar filas).
    (Version original leia train+val de cada fold, lo que contaba cada
    fila original 5 veces con distinto escalado -- inflaba N de forma
    artificial para el test de KS.)"""
    folds = []
    for i in range(1, 6):
        p = fold_dir / f"fold{i}_val.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        y  = df[TARGET]
        X  = df.drop(columns=[TARGET])
        drop_cols = [c for c in X.columns if c.lower() in ("id", "user_id", "tweet_id")]
        X = X.drop(columns=drop_cols, errors="ignore").select_dtypes(include=[np.number])
        folds.append((X, y))
    return folds


def concat_folds(folds):
    X = pd.concat([f[0] for f in folds], ignore_index=True)
    y = pd.concat([f[1] for f in folds], ignore_index=True)
    return X, y


def shap_subsample(X, y, n, seed):
    if n is None or n >= len(X):
        return X, y
    rng = np.random.default_rng(seed)
    idx_b = np.where(y == 1)[0]
    idx_h = np.where(y == 0)[0]
    n_b = int(n * len(idx_b) / len(y))
    n_h = n - n_b
    sel = np.concatenate([
        rng.choice(idx_b, size=min(n_b, len(idx_b)), replace=False),
        rng.choice(idx_h, size=min(n_h, len(idx_h)), replace=False),
    ])
    return X.iloc[sel].reset_index(drop=True), y.iloc[sel].reset_index(drop=True)


def get_shap_importance(X_train, y_train, seed):
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    model = xgb.XGBClassifier(**{**XGB_PARAMS, "random_state": seed}, scale_pos_weight=spw)
    model.fit(X_train, y_train)
    Xs, _ = shap_subsample(X_train, y_train, SHAP_SAMPLE_SIZE, seed)
    explainer = shap.TreeExplainer(model)
    vals = explainer.shap_values(Xs)
    importance = np.abs(vals).mean(axis=0)
    return pd.Series(importance, index=Xs.columns).sort_values(ascending=False)


def train_predict(X_train, y_train, X_test):
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    model = xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=spw)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                         help="Ignora el resultado final existente y recalcula todo")
    args = parser.parse_args()

    out_path = OUT / "14a_stable_subset.csv"
    if out_path.exists() and not args.force:
        print(f"Ya existe {out_path} -- usa --force para recalcular (computo pesado).")
        return

    print("=" * 60)
    t0 = time.time()
    print("Cargando datos...")
    X20, y20 = concat_folds(load_folds(FOLDS_20))
    X22, y22 = concat_folds(load_folds(FOLDS_22))
    print(f"TwiBot-20: {X20.shape}  |  TwiBot-22: {X22.shape}  [{fmt_time(time.time()-t0)}]")

    common_raw = list(X20.columns.intersection(X22.columns))
    common = [f for f in common_raw if f not in EXCLUDE_FROM_COMMON]
    print(f"Features comunes (interseccion cruda): {len(common_raw)}")
    print(f"Features comunes (config oficial, sin {sorted(EXCLUDE_FROM_COMMON)}): {len(common)}")
    print(f"Criterio B: KS < {KS_THRESHOLD} en al menos una clase (en lugar de p>0.05)")

    print("\n[A] Calculando rankings SHAP reentrenados...")
    t = time.time()
    shap20 = get_shap_importance(X20[common], y20, RANDOM_SEED)
    print(f"  TwiBot-20 listo [{fmt_time(time.time()-t)}]")
    t = time.time()
    shap22 = get_shap_importance(X22[common], y22, RANDOM_SEED)
    print(f"  TwiBot-22 listo [{fmt_time(time.time()-t)}]")

    top10_20 = set(shap20.head(10).index)
    top10_22 = set(shap22.head(10).index)
    criterion_A = top10_20 & top10_22

    print(f"\n  Top-10 TwiBot-20 : {sorted(top10_20)}")
    print(f"  Top-10 TwiBot-22 : {sorted(top10_22)}")
    print(f"  Interseccion (A) : {sorted(criterion_A)}  (n={len(criterion_A)})")

    print(f"\n[B] KS por clase -- umbral estadistico KS < {KS_THRESHOLD}...")
    print(f"    (p-value descartado: con N grande tiene potencia casi infinita)")
    ks_results = {}
    for feat in criterion_A:
        bots20   = X20.loc[y20 == 1, feat].dropna()
        humans20 = X20.loc[y20 == 0, feat].dropna()
        bots22   = X22.loc[y22 == 1, feat].dropna()
        humans22 = X22.loc[y22 == 0, feat].dropna()

        ks_b, p_b = stats.ks_2samp(bots20,   bots22)
        ks_h, p_h = stats.ks_2samp(humans20, humans22)

        passes_new = (ks_b < KS_THRESHOLD) or (ks_h < KS_THRESHOLD)
        passes_old = (p_b > 0.05) or (p_h > 0.05)

        ks_results[feat] = {
            "ks_bots":    round(ks_b, 4), "p_bots":   round(p_b, 4),
            "ks_humans":  round(ks_h, 4), "p_humans": round(p_h, 4),
            "passes_B_new": passes_new,
            "passes_B_old": passes_old,
        }
        print(f"  {feat:25s}  "
              f"KS_bots={ks_b:.4f}  KS_humans={ks_h:.4f}  "
              f"B_nuevo={'OK' if passes_new else 'NO'}  "
              f"B_viejo={'OK' if passes_old else 'NO'}")

    criterion_B = {f for f, v in ks_results.items() if v["passes_B_new"]}
    candidates_AB = criterion_A & criterion_B
    print(f"\n  Pasan B (KS<{KS_THRESHOLD}) : {sorted(criterion_B)}")
    print(f"  Candidatos A y B     : {sorted(candidates_AB)}  (n={len(candidates_AB)})")

    print("\n[C] Leave-One-Feature-Out (transferencia cross-dataset)...")
    feats_ab = sorted(candidates_AB)
    X20_ab = X20[feats_ab]
    X22_ab = X22[feats_ab]

    print("  Calculando baseline AUC (candidatas A y B)...")
    t = time.time()
    p_20to22 = train_predict(X20_ab, y20, X22_ab)
    p_22to20 = train_predict(X22_ab, y22, X20_ab)
    auc_base_20to22 = roc_auc_score(y22, p_20to22)
    auc_base_22to20 = roc_auc_score(y20, p_22to20)
    print(f"  Baseline: 20->22 AUC={auc_base_20to22:.4f}  22->20 AUC={auc_base_22to20:.4f}  [{fmt_time(time.time()-t)}]")

    lofo_results = {}
    pbar = tqdm(feats_ab, desc="LOFO", unit="feat")
    for feat in pbar:
        pbar.set_postfix(feature=feat)
        subset = [f for f in feats_ab if f != feat]
        if not subset:
            lofo_results[feat] = {
                "auc_20to22": None, "delta_20to22": None,
                "auc_22to20": None, "delta_22to20": None,
                "passes_C": False, "note": "unico candidato, sin subset"
            }
            tqdm.write(f"  {feat:25s}  unica feature en A y B -- LOFO no aplicable")
            continue
        p1 = train_predict(X20[subset], y20, X22[subset])
        p2 = train_predict(X22[subset], y22, X20[subset])
        auc1 = roc_auc_score(y22, p1)
        auc2 = roc_auc_score(y20, p2)
        d1 = auc_base_20to22 - auc1
        d2 = auc_base_22to20 - auc2
        passes = abs(d1) > 0.005 or abs(d2) > 0.005
        lofo_results[feat] = {
            "auc_20to22": round(auc1, 4), "delta_20to22": round(d1, 4),
            "auc_22to20": round(auc2, 4), "delta_22to20": round(d2, 4),
            "passes_C": passes,
        }
        tqdm.write(f"  {feat:25s}  D20->22={d1:+.4f}  D22->20={d2:+.4f}  {'OK' if passes else 'NO'}")

    criterion_C = {f for f, v in lofo_results.items() if v.get("passes_C")}
    stable_subset = criterion_A & criterion_B & criterion_C

    print("\n" + "="*60)
    print("SUBSET ESTABLE FORMAL 14a (criterio B revisado: KS < 0.15)")
    print("="*60)
    print(f"A - Top-10 SHAP en ambos          : {sorted(criterion_A)}")
    print(f"B - KS < {KS_THRESHOLD} en >=1 clase        : {sorted(criterion_B)}")
    print(f"C - LOFO |DeltaAUC|>0.005 en >=1 dir : {sorted(criterion_C)}")
    print(f"\nSUBSET ESTABLE FINAL              : {sorted(stable_subset)}  (n={len(stable_subset)})")
    print(f"Tiempo total                      : {fmt_time(time.time()-t0)}")

    rank_df = pd.DataFrame({
        "shap_mean_20": shap20,
        "shap_mean_22": shap22,
    }).loc[common]
    rank_df["rank_20"] = rank_df["shap_mean_20"].rank(ascending=False).astype(int)
    rank_df["rank_22"] = rank_df["shap_mean_22"].rank(ascending=False).astype(int)
    rank_df["in_top10_20"]      = rank_df["rank_20"] <= 10
    rank_df["in_top10_22"]      = rank_df["rank_22"] <= 10
    rank_df["in_criterion_A"]   = rank_df.index.isin(criterion_A)
    rank_df["in_criterion_B"]   = rank_df.index.isin(criterion_B)
    rank_df["in_criterion_C"]   = rank_df.index.isin(criterion_C)
    rank_df["in_stable_subset"] = rank_df.index.isin(stable_subset)
    rank_df = rank_df.sort_values("rank_20")

    print("\nRankings SHAP completos:")
    print(rank_df.to_string())

    rank_df.to_csv(OUT / "14a_shap_rankings.csv")
    pd.DataFrame(ks_results).T.to_csv(OUT / "14a_ks_results.csv")
    pd.DataFrame(lofo_results).T.to_csv(OUT / "14a_lofo_results.csv")
    pd.Series(sorted(stable_subset), name="stable_features").to_csv(
        OUT / "14a_stable_subset.csv", index=False)

    print(f"\nGuardado: outputs/14a_shap_rankings.csv")
    print(f"Guardado: outputs/14a_ks_results.csv")
    print(f"Guardado: outputs/14a_lofo_results.csv")
    print(f"Guardado: outputs/14a_stable_subset.csv")


if __name__ == "__main__":
    main()
