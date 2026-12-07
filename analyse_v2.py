"""Analyse de l'évaluation finale v2 : écart moyen, Wilcoxon apparié, Holm (famille = toutes les
comparaisons de fshap_mix et quality_alloc contre les autres variantes, par instance)."""
import sys
import pandas as pd
from scipy.stats import wilcoxon

d = sys.argv[1] if len(sys.argv) > 1 else "results_v2"
import glob, os, re
inst = sorted({re.match(r"runs_(.+)_(?:%s)\.csv" % "|".join(["no_exchange","uniform","quality_alloc","quality","shapley","fshap_mix","fshap_alloc"]), os.path.basename(f)).group(1)
               for f in glob.glob(d + "/runs_*.csv")
               if re.match(r"runs_(.+)_(?:no_exchange|uniform|quality_alloc|quality|shapley|fshap_mix|fshap_alloc)\.csv", os.path.basename(f))})
order = ["no_exchange", "uniform", "quality", "shapley", "fshap_mix", "fshap_alloc", "quality_alloc"]
pairs = [("fshap_mix", b) for b in ("no_exchange", "uniform", "quality", "shapley", "quality_alloc")] \
        + [("fshap_alloc", b) for b in ("no_exchange", "uniform", "quality", "shapley", "quality_alloc")] \
        + [("quality_alloc", b) for b in ("no_exchange", "uniform", "quality", "shapley")]
rows, tests = [], []
for i in inst:
    data = {}
    for v in order:
        try:
            data[v] = pd.read_csv("%s/runs_%s_%s.csv" % (d, i, v)).set_index("seed")
        except FileNotFoundError:
            pass
    for v, x in data.items():
        rows.append(dict(instance=i, variant=v, n=len(x), gap_moy=x.gap_percent.mean(),
                         gap_med=x.gap_percent.median(), ecart_type=x.objective_value.std(),
                         succes_2pct=int((x.gap_percent <= 2).sum()),
                         optimum=int(x.success.sum()), eval_gap2=x.evaluations_to_gap_target.mean()))
    for a, b in pairs:
        if a in data and b in data:
            s = data[a].index.intersection(data[b].index)
            da, db = data[a].loc[s].gap_percent, data[b].loc[s].gap_percent
            diff = da - db
            p = 1.0 if (diff == 0).all() else wilcoxon(da, db, zero_method="wilcox").pvalue
            tests.append(dict(instance=i, a=a, b=b, n=len(s), diff_med=diff.median(), p_brut=p))
T = pd.DataFrame(tests)
# Holm par instance
out = []
for i, g in T.groupby("instance"):
    g = g.sort_values("p_brut").copy(); m = len(g); run = 0
    hs = []
    for r, p in enumerate(g.p_brut):
        run = max(run, min(1.0, (m - r) * p)); hs.append(run)
    g["p_holm"] = hs; out.append(g)
T = pd.concat(out)
pd.set_option("display.width", 200)
R = pd.DataFrame(rows)
print(R.round(3).to_string(index=False)); print(); print(T.round(4).to_string(index=False))
R.to_csv("%s/resume_v2.csv" % d, index=False); T.to_csv("%s/tests_v2.csv" % d, index=False)
