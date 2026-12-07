"""Figures de sensibilité : une figure par paramètre (mu, T, m_s, smoothing, w_min, eta).

Lit <dossier>/sensitivity_runs.csv produit par run_sensitivity.py. Trace l'écart moyen à
l'optimum (%) avec un intervalle de confiance à 95 %, pour une ou plusieurs études
superposées (par exemple shapley et uniform) :

    python plot_sensitivity.py --dirs results_sens_berlin52 --out figures_sensibilite
    python plot_sensitivity.py --dirs sens_shapley sens_uniform --labels shapley uniform
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np

LABEL = {"mu": "μ (intensité d'échange)", "T": "T (période de coopération)",
         "m_s": "m_s (fourmis d'échantillonnage)", "smoothing": "lissage des poids",
         "w_min": "w_min (plancher des poids)", "eta": "η (réplicateur)"}


def load(directory):
    groups = defaultdict(lambda: defaultdict(list))
    instance = ""
    with open(os.path.join(directory, "sensitivity_runs.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            value = float(row["gap_percent"]) if row["gap_percent"] != "" else float(row["objective_value"])
            groups[row["factor"]][float(row["parameter_value"])].append(value)
            instance = row["instance"]
    return instance, groups


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", default="figures_sensibilite")
    args = ap.parse_args(argv)
    labels = args.labels or [os.path.basename(os.path.normpath(d)) for d in args.dirs]
    if len(labels) != len(args.dirs):
        ap.error("--labels doit avoir autant d'éléments que --dirs")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    studies = [load(d) for d in args.dirs]
    factors = sorted({f for _, g in studies for f in g})
    os.makedirs(args.out, exist_ok=True)
    summary = []
    for factor in factors:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for (instance, groups), label in zip(studies, labels):
            if factor not in groups:
                continue
            xs = sorted(groups[factor])
            means = np.array([np.mean(groups[factor][x]) for x in xs])
            half = np.array([1.96 * np.std(groups[factor][x], ddof=1) / np.sqrt(len(groups[factor][x]))
                             if len(groups[factor][x]) > 1 else 0.0 for x in xs])
            ax.errorbar(range(len(xs)), means, yerr=half, marker="o", capsize=3, label=label)
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([("%g" % x) for x in xs])
            for x, m, h in zip(xs, means, half):
                summary.append({"instance": instance, "etude": label, "parametre": factor,
                                "valeur": x, "gap_moyen_%": m, "ic95": h})
        ax.set_xlabel(LABEL.get(factor, factor))
        ax.set_ylabel("écart moyen à l'optimum (%)")
        ax.set_title("Sensibilité à %s — %s" % (factor, studies[0][0]))
        ax.grid(alpha=0.3)
        if len(studies) > 1:
            ax.legend()
        fig.tight_layout()
        path = os.path.join(args.out, "sensibilite_%s_%s.png" % (factor, studies[0][0]))
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print("figure :", path)
    with open(os.path.join(args.out, "sensibilite_resume.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
