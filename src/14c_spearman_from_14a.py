import numpy as np, pandas as pd
from scipy.stats import spearmanr
d = pd.read_csv("../outputs/14a_shap_rankings.csv", index_col=0).sort_index()
a, b = d["rank_22"].values, d["rank_20"].values
rho, p = spearmanr(a, b)
rng = np.random.default_rng(42)
bs = [spearmanr(a[i], b[i])[0] for i in (rng.choice(len(a), len(a)) for _ in range(10_000))]
lo, hi = np.nanpercentile(bs, [2.5, 97.5])
print(f"rho={rho:.4f} p={p:.4f} CI95=[{lo:.4f}, {hi:.4f}]")