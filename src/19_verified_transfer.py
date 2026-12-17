"""
19_verified_transfer.py
Transferencia entre TwiBot-20 y TwiBot-22 en tres condiciones:
19 features, sin 'verified' (18) y solo 'verified' (1).
Ademas calcula P(bot | verified) en cada benchmark.

Uso (desde la raiz del proyecto):  python src/19_verified_transfer.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score)

# Carpetas: las mismas que usan los demas scripts
BASE = Path(__file__).resolve().parent.parent
TB20 = BASE / "data" / "twibot20" / "processed" / "folds"
TB22 = BASE / "data" / "twibot22" / "processed" / "folds"
OUT = BASE / "outputs" / "19_verified_transfer"

# Misma configuracion de XGBoost que 15b_ic95_transfer.py
PARAMS = dict(objective="binary:logistic", eval_metric="logloss", device="cuda",
              max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
              gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, learning_rate=0.05,
              n_estimators=500, random_state=42, verbosity=0)


def load(folder, fold, part):
    """Lee un fold ya preprocesado."""
    return pd.read_csv(folder / f"fold{fold}_{part}.csv")


def verified_table(folder, name):
    """Une los 5 folds de validacion (dataset completo) y cuenta por 'verified'."""
    df = pd.concat([load(folder, k, "val")[["verified", "label"]] for k in range(1, 6)])
    assert set(df["verified"].unique()) <= {0, 1}, "'verified' no es 0/1"
    print(f"\n{name}")
    for value in (0, 1):
        group = df[df["verified"] == value]
        print(f"  verified={value}: n={len(group):>7}  P(bot)={group['label'].mean():.4f}")
    for label, who in ((0, "humanos"), (1, "bots")):
        share = df[df["label"] == label]["verified"].mean()
        print(f"  {who} verificados: {share:.4f}")


def evaluate(source, target, condition):
    """Entrena en el origen y evalua en el destino, fold por fold."""
    rows = []
    for k in range(1, 6):
        train, val = load(source, k, "train"), load(target, k, "val")
        features = [c for c in train.columns
                    if c in val.columns and c not in ("label", "total_activity")]
        if condition == "sin_verified":
            features.remove("verified")
        elif condition == "solo_verified":
            features = ["verified"]

        y_train, y_val = train["label"].astype(int), val["label"].astype(int)
        weight = (y_train == 0).sum() / (y_train == 1).sum()
        model = xgb.XGBClassifier(**PARAMS, scale_pos_weight=weight)
        model.fit(train[features].fillna(0).astype(np.float32), y_train, verbose=False)
        prob = model.predict_proba(val[features].fillna(0).astype(np.float32))[:, 1]

        # Umbral oraculo: el que maximiza F1 usando las etiquetas del destino
        precision, recall, _ = precision_recall_curve(y_val, prob)
        f1_all = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

        rows.append(dict(n_features=len(features),
                         auc=roc_auc_score(y_val, prob),
                         ap=average_precision_score(y_val, prob),
                         f1_05=f1_score(y_val, prob >= 0.5),
                         f1_oracle=f1_all.max()))
    return pd.DataFrame(rows).mean()


verified_table(TB20, "TwiBot-20")
verified_table(TB22, "TwiBot-22")

results = []
for direction, source, target in (("20->22", TB20, TB22), ("22->20", TB22, TB20)):
    for condition in ("todas_19", "sin_verified", "solo_verified"):
        print(f"\nEntrenando {direction} | {condition} ...")
        row = evaluate(source, target, condition)
        results.append({"direccion": direction, "condicion": condition, **row.round(4)})

table = pd.DataFrame(results)
OUT.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT / "19_results.csv", index=False)
print("\n" + table.to_string(index=False))
