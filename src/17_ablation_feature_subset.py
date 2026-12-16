"""
17_ablation_feature_subset.py
Ablacion de features no comunes.
- Checkpoints por experimento (salta los ya completados)
- tqdm + prints con ETA
- Sin subsampling (dataset completo)

CORRECCIONES APLICADAS respecto al script original migrado de Windows:
  - BASE hardcodeado a ruta de Windows -> dinamico.
  - load_folds() leia train+val de los 5 folds y los concatenaba, contando
    cada fila 5 veces (mismo bug que 14/14a). Corregido: solo los 5
    _val.csv (disjuntos, reconstruyen el dataset exacto una vez).
  - STABLE_SUBSET actualizado al subconjunto oficial confirmado por
    14a_stable_subset_formal.py bajo Config A: verified, avg_tweet_length,
    following (3 features -- el set anterior de 4, con desc_length, quedo
    superado al unificar hiperparametros).
  - XGB_PARAMS actualizado de Config C a Config A (la unica config del
    pipeline: depth=6, subsample/colsample=0.8, lr=0.05, n_est=500,
    regularizacion, sin early stopping).

IMPORTANTE: si existe un outputs/17_checkpoint.json de una corrida
anterior (antes de estas correcciones), el script lo va a reusar
silenciosamente y dar resultados obsoletos. BORRALO antes de la primera
corrida con este script corregido:
    rm -f ../outputs/17_checkpoint.json
"""

import numpy as np
import pandas as pd
from pathlib import Path
import xgboost as xgb
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
import time
import json
import warnings
from tqdm import tqdm
warnings.filterwarnings("ignore")

# Rutas (corregido: dinamico en vez de ruta absoluta de Windows)
BASE     = Path(__file__).resolve().parent.parent
FOLDS_20 = BASE / "data" / "twibot20" / "processed" / "folds"
FOLDS_22 = BASE / "data" / "twibot22" / "processed" / "folds"
OUT      = BASE / "outputs"
OUT.mkdir(exist_ok=True)

CKPT = OUT / "17_checkpoint.json"

RANDOM_SEED    = 42
N_FOLDS        = 5
TARGET         = "label"
CV_SAMPLE_SIZE = None   # dataset completo, sin subsample

# Subconjunto estable OFICIAL confirmado por 14a bajo Config A unificada
STABLE_SUBSET = ["verified", "avg_tweet_length", "following"]

# Config A -- unica config del pipeline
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
    """Concatena SOLO los val sets de los 5 folds -- disjuntos entre si
    en un stratified k-fold, reconstruyen el dataset completo
    EXACTAMENTE UNA VEZ (sin duplicar filas). La version original leia
    train+val de cada fold, contando cada fila 5 veces."""
    folds = []
    for i in range(1, 6):
        p = fold_dir / f"fold{i}_val.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        y  = df[TARGET]
        X  = df.drop(columns=[TARGET])
        drop_cols = [c for c in X.columns if c.lower() in ("id", "user_id", "tweet_id", "total_activity")]
        X = X.drop(columns=drop_cols, errors="ignore").select_dtypes(include=[np.number])
        folds.append((X, y))
    return folds


def concat_folds(folds):
    X = pd.concat([f[0] for f in folds], ignore_index=True)
    y = pd.concat([f[1] for f in folds], ignore_index=True)
    return X, y


def stratified_sample(X, y, n, seed):
    if n is None or n >= len(X):
        return X, y
    rng   = np.random.default_rng(seed)
    idx_b = np.where(y == 1)[0]
    idx_h = np.where(y == 0)[0]
    n_b   = int(n * len(idx_b) / len(y))
    n_h   = n - n_b
    sel   = np.concatenate([
        rng.choice(idx_b, size=min(n_b, len(idx_b)), replace=False),
        rng.choice(idx_h, size=min(n_h, len(idx_h)), replace=False),
    ])
    return X.iloc[sel].reset_index(drop=True), y.iloc[sel].reset_index(drop=True)


def load_checkpoint():
    if CKPT.exists():
        with open(CKPT) as f:
            data = json.load(f)
        print(f"  Checkpoint encontrado: {list(data.keys())} ya completados.")
        print(f"  (si este checkpoint es de ANTES de las correcciones de config, "
              f"bora {CKPT} y vuelve a correr desde cero)")
        return data
    return {}


def save_checkpoint(results: dict):
    with open(CKPT, "w") as f:
        json.dump(results, f, indent=2)


def cv_evaluate(X: pd.DataFrame, y: pd.Series, label: str,
                sample_size=None) -> dict:
    if sample_size and len(X) > sample_size:
        print(f"  Subsampling estratificado: {len(X):,} -> {sample_size:,} filas")
        X, y = stratified_sample(X, y, sample_size, RANDOM_SEED)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    aucs, f1s, aps = [], [], []
    t_cv = time.time()

    pbar = tqdm(
        enumerate(skf.split(X, y)),
        total=N_FOLDS,
        desc=f"  CV {label}",
        unit="fold",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| fold {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    )

    for fold_i, (train_idx, val_idx) in pbar:
        t_fold = time.time()
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        spw = (y_tr == 0).sum() / (y_tr == 1).sum()

        model = xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=spw)
        model.fit(X_tr, y_tr, verbose=False)
        proba = model.predict_proba(X_val)[:, 1]
        pred  = (proba >= 0.5).astype(int)

        auc = roc_auc_score(y_val, proba)
        f1  = f1_score(y_val, pred)
        ap  = average_precision_score(y_val, proba)

        aucs.append(auc); f1s.append(f1); aps.append(ap)

        elapsed   = time.time() - t_cv
        remaining = elapsed / (fold_i + 1) * (N_FOLDS - fold_i - 1)
        pbar.set_postfix(
            fold=f"{fold_i+1}/{N_FOLDS}",
            AUC=f"{auc:.4f}",
            F1=f"{f1:.4f}",
            iter_s=f"{time.time()-t_fold:.1f}s",
            ETA=fmt_time(remaining)
        )
        tqdm.write(
            f"    Fold {fold_i+1}/{N_FOLDS}  AUC={auc:.4f}  F1={f1:.4f}  "
            f"AP={ap:.4f}  [{fmt_time(time.time()-t_fold)}]"
        )

    return {
        "auc_mean": round(float(np.mean(aucs)), 4),
        "auc_std":  round(float(np.std(aucs)),  4),
        "f1_mean":  round(float(np.mean(f1s)),  4),
        "f1_std":   round(float(np.std(f1s)),   4),
        "ap_mean":  round(float(np.mean(aps)),   4),
        "ap_std":   round(float(np.std(aps)),    4),
        "n_features": int(X.shape[1]),
        "n_samples":  int(len(X)),
    }


def transfer_evaluate(X_train, y_train, X_test, y_test, label: str) -> dict:
    t = time.time()
    print(f"  Entrenando {label}...")
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    model = xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=spw)
    model.fit(X_train, y_train, verbose=False)
    proba = model.predict_proba(X_test)[:, 1]
    pred  = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, proba)
    f1  = f1_score(y_test, pred)
    ap  = average_precision_score(y_test, proba)
    print(f"  {label}: AUC={auc:.4f}  F1={f1:.4f}  AP={ap:.4f}  [{fmt_time(time.time()-t)}]")
    return {
        "auc": round(float(auc), 4),
        "f1":  round(float(f1),  4),
        "ap":  round(float(ap),  4),
        "n_features": int(X_train.shape[1]),
    }


def main():
    print("=" * 60)
    t0 = time.time()
    print("Cargando datos...")
    X20, y20 = concat_folds(load_folds(FOLDS_20))
    X22, y22 = concat_folds(load_folds(FOLDS_22))
    print(f"TwiBot-20: {X20.shape}  |  TwiBot-22: {X22.shape}  [{fmt_time(time.time()-t0)}]")

    all_feats_20 = list(X20.columns)
    all_feats_22 = list(X22.columns)
    stable_20    = [f for f in STABLE_SUBSET if f in X20.columns]
    stable_22    = [f for f in STABLE_SUBSET if f in X22.columns]
    common_feats = list(X20.columns.intersection(X22.columns))
    common_stable = [f for f in STABLE_SUBSET if f in common_feats]

    print(f"Features TB20 (todas): {len(all_feats_20)}  |  subset: {len(stable_20)}")
    print(f"Features TB22 (todas): {len(all_feats_22)}  |  subset: {len(stable_22)}")
    print(f"Features comunes: {len(common_feats)}")
    print(f"Subset estable: {STABLE_SUBSET}")

    results = load_checkpoint()

    EXPERIMENTS = [
        ("tb20_all",    X20, y20, all_feats_20, None,           "[1/6] Intra TB20 - todas las features"),
        ("tb20_subset", X20, y20, stable_20,    None,           "[2/6] Intra TB20 - subset estable"),
        ("tb22_all",    X22, y22, all_feats_22, CV_SAMPLE_SIZE, "[3/6] Intra TB22 - todas las features"),
        ("tb22_subset", X22, y22, stable_22,    CV_SAMPLE_SIZE, "[4/6] Intra TB22 - subset estable"),
    ]

    for key, X, y, feats, sample, label in EXPERIMENTS:
        print(f"\n{'='*60}")
        print(label)
        if key in results:
            print(f"  Ya completado. Saltando.")
            continue
        res = cv_evaluate(X[feats], y, label=key, sample_size=sample)
        results[key] = res
        save_checkpoint(results)
        print(f"  Checkpoint guardado: {key}")

    print(f"\n{'='*60}")
    print("[5/6] Transferencia - subset estable")

    if "tr_sub_20to22" not in results:
        results["tr_sub_20to22"] = transfer_evaluate(
            X20[common_stable], y20, X22[common_stable], y22, "20->22 subset")
        save_checkpoint(results)
    else:
        print("  20->22 subset: ya completado.")

    if "tr_sub_22to20" not in results:
        results["tr_sub_22to20"] = transfer_evaluate(
            X22[common_stable], y22, X20[common_stable], y20, "22->20 subset")
        save_checkpoint(results)
    else:
        print("  22->20 subset: ya completado.")

    print(f"\n{'='*60}")
    print("[6/6] Transferencia - todas las features comunes")

    if "tr_all_20to22" not in results:
        results["tr_all_20to22"] = transfer_evaluate(
            X20[common_feats], y20, X22[common_feats], y22, "20->22 todas")
        save_checkpoint(results)
    else:
        print("  20->22 todas: ya completado.")

    if "tr_all_22to20" not in results:
        results["tr_all_22to20"] = transfer_evaluate(
            X22[common_feats], y22, X20[common_feats], y20, "22->20 todas")
        save_checkpoint(results)
    else:
        print("  22->20 todas: ya completado.")

    print(f"\n{'='*60}")
    print("RESUMEN ABLACION")
    print(f"{'='*60}")

    intra = pd.DataFrame({
        "TB20 - todas":  results["tb20_all"],
        "TB20 - subset": results["tb20_subset"],
        "TB22 - todas":  results["tb22_all"],
        "TB22 - subset": results["tb22_subset"],
    }).T
    print("\nRendimiento intra-dataset (5-fold CV):")
    print(intra[["n_features","n_samples","auc_mean","auc_std","f1_mean","f1_std","ap_mean","ap_std"]].to_string())

    transfer_df = pd.DataFrame({
        "20->22 subset": results["tr_sub_20to22"],
        "20->22 todas":  results["tr_all_20to22"],
        "22->20 subset": results["tr_sub_22to20"],
        "22->20 todas":  results["tr_all_22to20"],
    }).T
    print("\nRendimiento transferencia cross-dataset:")
    print(transfer_df[["n_features","auc","f1","ap"]].to_string())

    delta_auc_20 = results["tb20_all"]["auc_mean"] - results["tb20_subset"]["auc_mean"]
    delta_auc_22 = results["tb22_all"]["auc_mean"] - results["tb22_subset"]["auc_mean"]
    print(f"\nDeltaAUC intra TB20 (todas - subset) = {delta_auc_20:+.4f}")
    print(f"DeltaAUC intra TB22 (todas - subset) = {delta_auc_22:+.4f}")

    if abs(delta_auc_20) < 0.01 and abs(delta_auc_22) < 0.01:
        print("\n-> DeltaAUC < 0.01 en ambos: el subset rinde igual que el modelo completo.")
        print("   La perdida cross-dataset se debe al DRIFT, no a la falta de features.")
    else:
        print("\n-> DeltaAUC >= 0.01: hay perdida intra-dataset con el subset.")
        print("   Parte de la perdida cross-dataset puede deberse a reduccion de features.")

    print(f"\nTiempo total: {fmt_time(time.time()-t0)}")

    intra.to_csv(OUT / "17_ablation_intra_dataset.csv")
    transfer_df.to_csv(OUT / "17_ablation_transfer.csv")
    if CKPT.exists():
        CKPT.unlink()
        print("Checkpoint eliminado (ejecucion completa).")
    print("Guardado: outputs/17_ablation_intra_dataset.csv")
    print("Guardado: outputs/17_ablation_transfer.csv")


if __name__ == "__main__":
    main()