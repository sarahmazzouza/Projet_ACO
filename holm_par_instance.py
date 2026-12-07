"""Holm PAR INSTANCE sur les 3 références du plan (single, no_exchange, uniform).

Aucune expérience à relancer : lit results/runs_<instance>_<variante>.csv.
Pour chaque instance : 3 Wilcoxon appariés (mêmes graines, bilatéral) de la variante cible
contre single, no_exchange et uniform, puis correction de Holm sur ces 3 tests seulement.

    python holm_par_instance.py --results-dir results --target shapley
Sortie : holm_par_instance_<cible>.csv et .tex dans results-dir.
"""
import argparse
import csv
import glob
import os
import re

import numpy as np

REFERENCES = ["single", "no_exchange", "uniform"]
RUNS_RE = re.compile(r"^runs_(.+)_(shapley_free|no_exchange|single|uniform|random|quality|replicator|shapley)\.csv$")


def load(results_dir):
    data = {}
    for path in glob.glob(os.path.join(results_dir, "runs_*.csv")):
        m = RUNS_RE.match(os.path.basename(path))
        if not m:
            continue
        instance, variant = m.groups()
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("gap_percent", "") != "":
                    data.setdefault(instance, {}).setdefault(variant, {})[int(row["seed"])] = float(row["gap_percent"])
    return data


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--target", default="shapley")
    args = ap.parse_args(argv)
    from scipy.stats import wilcoxon

    rows = []
    for instance, variants in sorted(load(args.results_dir).items()):
        if args.target not in variants:
            continue
        block = []
        for ref in REFERENCES:
            if ref not in variants:
                continue
            seeds = sorted(set(variants[args.target]) & set(variants[ref]))
            if not seeds:
                continue
            a = np.array([variants[args.target][s] for s in seeds])
            b = np.array([variants[ref][s] for s in seeds])
            d = a - b                       # écart à l'optimum : négatif = cible meilleure
            p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b, zero_method="wilcox").pvalue)
            block.append({"instance": instance, "reference": ref, "n": len(seeds),
                          "gap_cible_%": a.mean(), "gap_ref_%": b.mean(),
                          "diff_mediane": float(np.median(d)), "p_brut": p})
        for r, adj in zip(block, holm([r["p_brut"] for r in block])):
            r["p_holm"] = float(adj)
            r["verdict"] = ("cible meilleure" if adj < 0.05 and r["diff_mediane"] < 0 else
                            "cible moins bonne" if adj < 0.05 and r["diff_mediane"] > 0 else
                            "pas de différence significative")
        rows += block
    if not rows:
        raise SystemExit("rien à comparer dans %s (variante %r absente ?)" % (args.results_dir, args.target))

    base = os.path.join(args.results_dir, "holm_par_instance_%s" % args.target)
    fields = list(rows[0].keys())
    with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(base + ".tex", "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{llrrrrl}\n\\hline\nInstance & Référence & Gap %s (\\%%) & Gap réf. (\\%%) "
                "& $p$ brut & $p$ Holm & Verdict \\\\\n\\hline\n" % args.target.replace("_", "\\_"))
        for r in rows:
            f.write("%s & %s & %.2f & %.2f & %.4f & %.4f & %s \\\\\n" % (
                r["instance"].replace("_", "\\_"), r["reference"].replace("_", "\\_"),
                r["gap_cible_%"], r["gap_ref_%"], r["p_brut"], r["p_holm"], r["verdict"]))
        f.write("\\hline\n\\end{tabular}\n")
    for r in rows:
        print("%-28s vs %-12s gap %.2f vs %.2f  p_holm=%.4f  %s" % (
            r["instance"], r["reference"], r["gap_cible_%"], r["gap_ref_%"], r["p_holm"], r["verdict"]))
    print("écrit :", os.path.abspath(base) + ".csv / .tex")


if __name__ == "__main__":
    main()
