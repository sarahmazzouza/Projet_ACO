"""Statistiques de l'étude de sensibilité : écart moyen, IC 95 % (bootstrap), nombre d'exécutions à
l'optimum, Wilcoxon apparié contre la configuration de référence, correction de Holm.
Usage : python analyse_sensitivity_v2.py results_sens_v2_berlin52"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

d = sys.argv[1]
runs = pd.read_csv(d + "/sensitivity_runs.csv")
REF = {"T": 10, "mu": 0.2, "smoothing": 0.5, "w_min": 0.05, "m_s": 5, "lam": 0.5}
rng = np.random.default_rng(0)
rows = []
for (f, v), g in runs.groupby(["factor", "parameter_value"]):
    g = g.sort_values("seed")
    ref = runs[(runs.factor == f) & (np.isclose(runs.parameter_value, REF[f]))].sort_values("seed")
    gaps = g.gap_percent.values
    boots = [rng.choice(gaps, len(gaps)).mean() for _ in range(2000)]
    p = np.nan
    if not np.isclose(v, REF[f]):
        diff = gaps - ref.gap_percent.values
        p = 1.0 if np.all(diff == 0) else wilcoxon(gaps, ref.gap_percent.values).pvalue
    rows.append(dict(factor=f, valeur=v, n=len(g), gap_moy=gaps.mean(),
                     ic95_bas=np.percentile(boots, 2.5), ic95_haut=np.percentile(boots, 97.5),
                     ecart_type_obj=g.objective_value.std(),
                     a_loptimum=int((g.gap_percent == 0).sum()),
                     eval_estimation=g.estimation_evaluations.mean(), p_brut=p))
T = pd.DataFrame(rows)
mask = T.p_brut.notna()
sub = T[mask].sort_values("p_brut"); m = len(sub); run = 0; hs = []
for r, p in enumerate(sub.p_brut):
    run = max(run, min(1.0, (m - r) * p)); hs.append(run)
T.loc[sub.index, "p_holm"] = hs
pd.set_option("display.width", 200)
print(T.round(4).to_string(index=False))
T.to_csv(d + "/sensibilite_stats.csv", index=False)
