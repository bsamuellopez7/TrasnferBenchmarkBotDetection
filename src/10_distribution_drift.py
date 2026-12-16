"""
10_distribution_drift.py
========================
Punto 3 – Drift de distribuciones por feature

Para cada feature común a TwiBot-20 y TwiBot-22:
  - Calcula estadístico KS y distancia Wasserstein
  - Separando por clase: bots vs bots, humanos vs humanos
  - También calcula drift global (sin separar clase) como referencia

Interpretación:
  - KS alto + Wasserstein alto en BOTS → el modelo aprendió patrones de bots
    que no se sostienen en el otro dataset → mala transferencia esperada
  - KS alto en HUMANOS → los "negativos" también cambian → problema doble

Uso:
    python src/10_distribution_drift.py

Salida:
    outputs/drift_bots.csv
    outputs/drift_humans.csv
    outputs/drift_global.csv
    outputs/drift_report.txt
    outputs/drift_heatmap.png
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import ks_2samp
from scipy.stats import wasserstein_distance

warnings.filterwarnings("ignore")

# ── Rutas ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RAW20_PATH = DATA_DIR / "twibot20" / "raw" / "twibot20_raw_eda.csv"
RAW22_PATH = DATA_DIR / "twibot22" / "raw" / "dataset_raw_eda.csv"

LABEL_COL  = "label"

# Features comunes a ambos datasets (las que comparten nombre)
COMMON_FEATURES = [
    "followers", "following", "ratio", "account_age", "tweets_per_day",
    "tweet_count", "verified", "has_url", "has_location", "desc_length",
    "followers_growth", "follow_ratio", "total_activity",
    "avg_hashtags", "avg_mentions", "avg_urls",
    "retweet_ratio", "avg_tweet_length", "lexical_diversity", "uppercase_ratio",
]

# Features a transformar con log1p antes de comparar (reduce efecto de outliers extremos)
LOG_FEATURES = [
    "followers", "following", "ratio", "tweets_per_day", "followers_growth",
    "follow_ratio", "total_activity", "tweet_count",
]

# ── Cargar datos ───────────────────────────────────────────────────────────────

def load_dataset(path: Path, features: list, log_features: list):
    df = pd.read_csv(path)

    # Normalizar nombre de columna label
    if "label" not in df.columns and "Label" in df.columns:
        df = df.rename(columns={"Label": "label"})

    # Normalizar original_ratio / original_tweet_ratio
    if "original_ratio" in df.columns and "original_tweet_ratio" not in df.columns:
        df = df.rename(columns={"original_ratio": "original_tweet_ratio"})

    # Codificar label
    df["label_enc"] = df[LABEL_COL].map({"bot": 1, "human": 0, 1: 1, 0: 0})

    # Filtrar features disponibles
    available = [f for f in features if f in df.columns]

    # Imputar nulos con mediana
    for col in available:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # Log1p en features sesgadas
    for col in log_features:
        if col in available:
            min_val = df[col].min()
            if min_val < 0:
                df[col] = df[col] - min_val
            df[col] = np.log1p(df[col])

    return df, available


print("Cargando datasets...")
df20, avail20 = load_dataset(RAW20_PATH, COMMON_FEATURES, LOG_FEATURES)
df22, avail22 = load_dataset(RAW22_PATH, COMMON_FEATURES, LOG_FEATURES)

# Features realmente comunes (presentes en ambos)
common = [f for f in COMMON_FEATURES if f in avail20 and f in avail22]
print(f"Features comunes encontradas: {len(common)}")
print(f"  {common}\n")

# Separar por clase
bots20   = df20[df20["label_enc"] == 1]
humans20 = df20[df20["label_enc"] == 0]
bots22   = df22[df22["label_enc"] == 1]
humans22 = df22[df22["label_enc"] == 0]

print(f"TwiBot-20 → bots: {len(bots20):,}  humanos: {len(humans20):,}")
print(f"TwiBot-22 → bots: {len(bots22):,}  humanos: {len(humans22):,}\n")

# ── Calcular drift ─────────────────────────────────────────────────────────────

def compute_drift(df_a, df_b, features, label_a="20", label_b="22"):
    rows = []
    for feat in features:
        a = df_a[feat].dropna().values
        b = df_b[feat].dropna().values

        ks_stat, ks_pval = ks_2samp(a, b)
        wass             = wasserstein_distance(a, b)

        rows.append({
            "feature"    : feat,
            "ks_stat"    : round(ks_stat, 4),
            "ks_pval"    : round(ks_pval, 4),
            "wasserstein": round(wass, 4),
            f"mean_{label_a}": round(a.mean(), 4),
            f"mean_{label_b}": round(b.mean(), 4),
            f"std_{label_a}" : round(a.std(), 4),
            f"std_{label_b}" : round(b.std(), 4),
        })

    return (pd.DataFrame(rows)
              .sort_values("ks_stat", ascending=False)
              .reset_index(drop=True))


print("Calculando drift — BOTS (TwiBot-20 vs TwiBot-22)...")
drift_bots   = compute_drift(bots20,   bots22,   common)

print("Calculando drift — HUMANOS (TwiBot-20 vs TwiBot-22)...")
drift_humans = compute_drift(humans20, humans22, common)

print("Calculando drift — GLOBAL (sin separar clase)...")
drift_global = compute_drift(df20,     df22,     common)

# Guardar CSVs
drift_bots.to_csv(  OUTPUT_DIR / "drift_bots.csv",   index=False)
drift_humans.to_csv(OUTPUT_DIR / "drift_humans.csv", index=False)
drift_global.to_csv(OUTPUT_DIR / "drift_global.csv", index=False)

# ── Reporte en consola ─────────────────────────────────────────────────────────

def print_drift(df, title):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")
    print(df[["feature", "ks_stat", "ks_pval", "wasserstein"]].to_string(index=False))

print_drift(drift_bots,   "DRIFT — BOTS     (TwiBot-20 bots vs TwiBot-22 bots)")
print_drift(drift_humans, "DRIFT — HUMANOS  (TwiBot-20 humans vs TwiBot-22 humans)")
print_drift(drift_global, "DRIFT — GLOBAL   (sin separar clase)")

# ── Tabla combinada para análisis cruzado ─────────────────────────────────────

combined = drift_bots[["feature", "ks_stat", "wasserstein"]].copy()
combined = combined.rename(columns={
    "ks_stat"    : "ks_bots",
    "wasserstein": "wass_bots",
})
combined = combined.merge(
    drift_humans[["feature", "ks_stat", "wasserstein"]].rename(columns={
        "ks_stat"    : "ks_humans",
        "wasserstein": "wass_humans",
    }), on="feature"
)
combined["ks_max"]   = combined[["ks_bots", "ks_humans"]].max(axis=1)
combined["drift_gap"] = (combined["ks_bots"] - combined["ks_humans"]).abs()
combined = combined.sort_values("ks_max", ascending=False).reset_index(drop=True)
combined.to_csv(OUTPUT_DIR / "drift_combined.csv", index=False)

print(f"\n\n{'='*65}")
print("  TABLA COMBINADA — KS por clase")
print(f"{'='*65}")
print(combined.to_string(index=False))

# ── Heatmap ────────────────────────────────────────────────────────────────────

heatmap_data = combined.set_index("feature")[["ks_bots", "ks_humans"]].copy()
heatmap_data.columns = ["KS Bots", "KS Humanos"]
heatmap_data = heatmap_data.sort_values("KS Bots", ascending=False)

fig, ax = plt.subplots(figsize=(6, max(6, len(common) * 0.42)))
sns.heatmap(
    heatmap_data, annot=True, fmt=".3f",
    cmap="YlOrRd", ax=ax,
    linewidths=0.5, vmin=0, vmax=1,
    cbar_kws={"label": "KS statistic (0=igual, 1=totalmente distinto)"}
)
ax.set_title(
    "Drift de distribuciones por feature y clase\n"
    "TwiBot-20 vs TwiBot-22",
    fontsize=11
)
ax.set_xlabel("")
ax.set_ylabel("")
plt.tight_layout()
out_fig = OUTPUT_DIR / "drift_heatmap.png"
plt.savefig(out_fig, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nHeatmap guardado: {out_fig}")

# ── Reporte texto ──────────────────────────────────────────────────────────────

lines = [
    "Drift de distribuciones — TwiBot-20 vs TwiBot-22",
    f"Features analizadas: {len(common)}",
    "",
    "DRIFT BOTS:",
    drift_bots.to_string(index=False),
    "",
    "DRIFT HUMANOS:",
    drift_humans.to_string(index=False),
    "",
    "DRIFT GLOBAL:",
    drift_global.to_string(index=False),
    "",
    "TABLA COMBINADA (KS por clase):",
    combined.to_string(index=False),
]

with open(OUTPUT_DIR / "drift_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\nReporte guardado: {OUTPUT_DIR / 'drift_report.txt'}")
print("\nListo ✓")
