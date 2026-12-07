"""Analyse expérimentale : tableaux, Wilcoxon-Holm et figures.

Le script lit uniquement les fichiers produits par la version actuelle de main.py.
Il ne tente volontairement PAS de corriger les anciennes courbes Shapley : après le
correctif de multi.py, les expériences doivent être relancées pour garantir que les axes
et les mesures de diversité utilisent la même définition.

Exemple :
    python analyze_results.py --results-dir results --wilcoxon --figures
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

from problems.tsp import KNOWN_OPTIMA

FILENAME_RE = re.compile(r"^(shapley_free|no_exchange|single|uniform|random|quality|shapley)_(.+)_s(\d+)_curve\.csv$")
VARIANTS_ORDER = ["single", "no_exchange", "uniform", "random", "quality", "shapley", "shapley_free"]


def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_curves(results_dir):
    groups = defaultdict(list)
    paths = glob.glob(os.path.join(results_dir, "*_curve.csv"))
    for path in paths:
        match = FILENAME_RE.match(os.path.basename(path))
        if not match:
            continue
        variant, instance, seed_text = match.groups()
        rows = read_csv(path)
        curve = [(int(float(row["evaluations"])), float(row["best"])) for row in rows]
        if not curve:
            continue
        curve.sort(key=lambda item: item[0])
        if any(curve[i][0] >= curve[i + 1][0] for i in range(len(curve) - 1)):
            raise ValueError("évaluations non strictement croissantes dans %s" % path)
        groups[(instance, variant)].append({
            "seed": int(seed_text), "curve": curve, "source": os.path.basename(path)
        })
    # Dédupliquer par graine : la dernière entrée triée remplace la précédente si un
    # dossier comporte par erreur plusieurs exemplaires du même couple variante/graine.
    cleaned = {}
    for key, runs in groups.items():
        unique = {run["seed"]: run for run in sorted(runs, key=lambda item: item["source"])}
        cleaned[key] = sorted(unique.values(), key=lambda item: item["seed"])
    return cleaned


def load_run_metadata(results_dir):
    metadata = {}
    for path in glob.glob(os.path.join(results_dir, "runs_*.csv")):
        for row in read_csv(path):
            instance = row.get("instance", "").strip()
            variant = row.get("variant", "").strip()
            try:
                seed = int(row["seed"])
            except (KeyError, TypeError, ValueError):
                continue
            if not instance:
                # Ancienne convention : runs_<instance>_<variant>.csv.
                name = os.path.basename(path)[len("runs_"):-len(".csv")]
                if name.endswith("_" + variant):
                    instance = name[:-(len(variant) + 1)]
            metadata[(instance, variant, seed)] = row
    return metadata


def infer_problem(instance, runs, metadata, explicit="auto"):
    if explicit != "auto":
        return explicit
    if instance.lower().startswith("knap"):
        return "knapsack"
    for run in runs:
        row = metadata.get((instance, run["variant"], run["seed"]), {})
        if row.get("problem") in ("tsp", "knapsack"):
            return row["problem"]
    scores = [run["curve"][-1][1] for run in runs]
    return "tsp" if float(np.mean(scores)) < 0 else "knapsack"


def objective_value(score, problem):
    return -float(score) if problem == "tsp" else float(score)


def optimization_loss(value, problem):
    """Perte à minimiser pour Wilcoxon, quelle que soit la nature de l'objectif."""
    return float(value) if problem == "tsp" else -float(value)


def gap_percent(value, optimum, problem):
    if problem == "tsp":
        return 100.0 * (value - optimum) / optimum
    return 100.0 * (optimum - value) / optimum


def step_value(curve, x):
    result = curve[0][1]
    for evals, score in curve:
        if evals > x:
            break
        result = score
    return result


def sample_std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def evaluations_to_gap(curve, optimum, problem, target_percent):
    if optimum is None or optimum <= 0:
        return None
    for evaluations, score in curve:
        value = objective_value(score, problem)
        if gap_percent(value, optimum, problem) <= target_percent:
            return int(evaluations)
    return None


def holm_adjust(p_values):
    """p-values ajustées de Holm-Bonferroni, renvoyées dans l'ordre d'origine."""
    p_values = [float(p) for p in p_values]
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = (count - rank) * p_values[index]
        running_max = max(running_max, candidate)
        adjusted[index] = min(1.0, running_max)
    return adjusted


def build_wilcoxon_rows(instance_metrics):
    """Compare Shapley aux autres variantes sur graines communes, puis applique Holm.

    Les différences sont calculées sur une perte à minimiser : différence médiane < 0
    signifie que Shapley est meilleur. Les valeurs brutes et les médianes sont conservées.
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError as exc:
        raise RuntimeError("SciPy est requis : pip install -r requirements-analysis.txt") from exc

    rows = []
    for instance, data in sorted(instance_metrics.items()):
        variants = data["values"]
        problem = data["problem"]
        if "shapley" not in variants:
            continue
        for other in VARIANTS_ORDER:
            if other == "shapley" or other not in variants:
                continue
            common = sorted(set(variants["shapley"]) & set(variants[other]))
            if not common:
                continue
            shapley_values = [optimization_loss(variants["shapley"][seed], problem) for seed in common]
            baseline_values = [optimization_loss(variants[other][seed], problem) for seed in common]
            differences = np.asarray(shapley_values) - np.asarray(baseline_values)
            if np.allclose(differences, 0.0):
                statistic, pvalue = 0.0, 1.0
            else:
                statistic, pvalue = wilcoxon(
                    shapley_values, baseline_values, alternative="two-sided", zero_method="wilcox"
                )
            median_difference = float(np.median(differences))
            direction = ("shapley_better" if median_difference < 0 else
                         "shapley_worse" if median_difference > 0 else "tie")
            rows.append({
                "instance": instance,
                "comparison": "shapley_vs_%s" % other,
                "paired_runs": len(common),
                "seeds": ";".join(str(seed) for seed in common),
                "median_shapley_loss": float(np.median(shapley_values)),
                "median_baseline_loss": float(np.median(baseline_values)),
                "median_difference_shapley_minus_baseline": median_difference,
                "direction": direction,
                "wilcoxon_statistic": float(statistic),
                "p_value_raw": float(pvalue),
            })

    if rows:
        adjusted = holm_adjust([row["p_value_raw"] for row in rows])
        for row, p_adjusted in zip(rows, adjusted):
            row["p_value_holm"] = p_adjusted
            row["significant_holm_0_05"] = int(p_adjusted < 0.05)
    return rows


def _plotting():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError as exc:
        raise RuntimeError("Matplotlib est requis : pip install -r requirements-analysis.txt") from exc


def _grid_for_runs(runs, points):
    common_min = max(run["curve"][0][0] for run in runs)
    common_max = min(run["curve"][-1][0] for run in runs)
    if common_min > common_max:
        raise ValueError("les courbes ne possèdent aucun intervalle d'évaluations commun")
    return sorted(set(int(value) for value in np.linspace(common_min, common_max, points, dtype=int)))


def create_figures(instance, data, output_dir, points=101):
    plt = _plotting()
    curves = data["curves"]
    problem = data["problem"]
    os.makedirs(output_dir, exist_ok=True)

    # 1) Convergence : moyenne et bande ± écart-type sur l'intervalle commun.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    convergence_rows = []
    all_runs = [run for runs in curves.values() for run in runs]
    shared_grid = _grid_for_runs(all_runs, points)
    for variant in VARIANTS_ORDER:
        runs = curves.get(variant, [])
        if not runs:
            continue
        grid = shared_grid
        run_values = []
        for run in runs:
            values = [objective_value(step_value(run["curve"], x), problem) for x in grid]
            run_values.append(values)
        matrix = np.asarray(run_values, dtype=float)
        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(means)
        ax.plot(grid, means, label=variant)
        ax.fill_between(grid, means - stds, means + stds, alpha=0.16)
        for x, mean, std in zip(grid, means, stds):
            convergence_rows.append({
                "instance": instance, "variant": variant, "evaluations": x,
                "mean_best": float(mean), "std_best_sample": float(std), "runs": len(runs)
            })
    ax.set_title("Convergence — %s" % instance)
    ax.set_xlabel("Évaluations imputées au budget")
    ax.set_ylabel("Longueur" if problem == "tsp" else "Valeur")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig_convergence_%s.png" % instance), dpi=160)
    plt.close(fig)
    if convergence_rows:
        write_csv(os.path.join(output_dir, "convergence_%s.csv" % instance), convergence_rows)

    # 2) Boxplot des objectifs finaux.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    labels, values = [], []
    for variant in VARIANTS_ORDER:
        runs = curves.get(variant, [])
        if runs:
            labels.append(variant)
            values.append([objective_value(run["curve"][-1][1], problem) for run in runs])
    if values:
        import matplotlib
        version = tuple(int(part) for part in matplotlib.__version__.split(".")[:2])
        label_parameter = "tick_labels" if version >= (3, 9) else "labels"
        ax.boxplot(values, showmeans=True, **{label_parameter: labels})
    ax.set_title("Valeurs finales — %s" % instance)
    ax.set_ylabel("Longueur finale" if problem == "tsp" else "Valeur finale")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig_boxplot_%s.png" % instance), dpi=160)
    plt.close(fig)

    # 3) W(t) = poids Shapley moyens ± écart-type entre les graines.
    weight_files = glob.glob(os.path.join(data["results_dir"], "shapley_%s_s*_shapley.csv" % instance))
    weight_runs = []
    for path in weight_files:
        rows = read_csv(path)
        series = {}
        for row in rows:
            try:
                step = int(float(row.get("step", 0)))
                series[step] = [float(row["poids_C%d" % index]) for index in range(1, 5)]
            except (KeyError, TypeError, ValueError):
                continue
        if series:
            weight_runs.append(series)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if weight_runs:
        all_steps = sorted(set.intersection(*(set(series) for series in weight_runs)))
        matrix = np.asarray([[series[step] for step in all_steps] for series in weight_runs])
        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=1) if len(weight_runs) > 1 else np.zeros_like(means)
        for index in range(4):
            ax.plot(all_steps, means[:, index], label="C%d" % (index + 1))
            ax.fill_between(all_steps, means[:, index] - stds[:, index],
                            means[:, index] + stds[:, index], alpha=0.15)
        write_csv(os.path.join(output_dir, "shapley_weights_%s.csv" % instance), [
            {"iteration": step, **{"mean_W_C%d" % (i + 1): float(means[pos, i])
                                   for i in range(4)},
             **{"std_W_C%d" % (i + 1): float(stds[pos, i]) for i in range(4)},
             "runs": len(weight_runs)}
            for pos, step in enumerate(all_steps)
        ])
    ax.set_title("Poids Shapley W(t) — %s" % instance)
    ax.set_xlabel("Itération de coopération")
    ax.set_ylabel("Poids")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    if weight_runs and ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig_weights_%s.png" % instance), dpi=160)
    plt.close(fig)

    # 4) Diversité des matrices/vecteurs de phéromones selon la variante.
    cycle_files = glob.glob(os.path.join(data["results_dir"], "*_%s_s*_cycles.csv" % instance))
    cycle_groups = defaultdict(list)
    cycle_re = re.compile(r"^(shapley_free|no_exchange|single|uniform|random|quality|shapley)_(.+)_s\d+_cycles\.csv$")
    for path in cycle_files:
        match = cycle_re.match(os.path.basename(path))
        if not match:
            continue
        variant, _ = match.groups()
        rows = read_csv(path)
        cycle_groups[variant].append({
            int(float(row["iteration"])): float(row["diversity"])
            for row in rows if row.get("diversity", "") != ""
        })
    fig, ax = plt.subplots(figsize=(9, 5.5))
    diversity_rows = []
    for variant in VARIANTS_ORDER:
        runs = cycle_groups.get(variant, [])
        if not runs:
            continue
        shared_steps = sorted(set.intersection(*(set(run) for run in runs)))
        if not shared_steps:
            continue
        matrix = np.asarray([[run[step] for step in shared_steps] for run in runs])
        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(means)
        ax.plot(shared_steps, means, label=variant)
        ax.fill_between(shared_steps, np.maximum(0, means - stds), means + stds, alpha=0.15)
        for pos, step in enumerate(shared_steps):
            diversity_rows.append({
                "variant": variant, "iteration": step, "mean_diversity": float(means[pos]),
                "std_diversity": float(stds[pos]), "runs": len(runs)
            })
    ax.set_title("Diversité des phéromones — %s" % instance)
    ax.set_xlabel("Itération de coopération")
    ax.set_ylabel("Différence absolue moyenne")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fig_diversity_%s.png" % instance), dpi=160)
    plt.close(fig)
    if diversity_rows:
        write_csv(os.path.join(output_dir, "pheromone_diversity_%s.csv" % instance), diversity_rows)


def analyze(results_dir="results", output_dir=None, problem_arg="auto", optimum_override=None,
            gap_target=2.0, points=101, do_wilcoxon=True, do_figures=True):
    output_dir = output_dir or results_dir
    os.makedirs(output_dir, exist_ok=True)
    curves_groups = load_curves(results_dir)
    if not curves_groups:
        raise ValueError("aucun fichier *_curve.csv reconnu dans %s" % results_dir)
    metadata = load_run_metadata(results_dir)

    instances = sorted({instance for instance, _ in curves_groups})
    if optimum_override is not None and len(instances) != 1:
        raise ValueError("--optimum manuel n'est autorisé que pour un seul ensemble d'instance")

    summary_rows = []
    gap_rows = []
    instance_metrics = {}
    plot_data = {}
    for instance in instances:
        variants_runs = {variant: curves_groups[(instance, variant)]
                         for variant in VARIANTS_ORDER if (instance, variant) in curves_groups}
        all_runs = [dict(run, variant=variant)
                    for variant, runs in variants_runs.items() for run in runs]
        detected_problem = infer_problem(instance, all_runs, metadata, problem_arg)
        metadata_optima = []
        for variant, runs in variants_runs.items():
            for run in runs:
                row = metadata.get((instance, variant, run["seed"]), {})
                try:
                    candidate = float(row.get("optimum", ""))
                    if candidate > 0:
                        metadata_optima.append(candidate)
                except (TypeError, ValueError):
                    pass
        if metadata_optima and not np.allclose(metadata_optima, metadata_optima[0]):
            raise ValueError("optimum incohérent entre les fichiers runs pour %s" % instance)
        key = instance.lower().replace(".tsp", "")
        optimum = (float(optimum_override) if optimum_override is not None else
                   metadata_optima[0] if metadata_optima else
                   KNOWN_OPTIMA.get(key) if detected_problem == "tsp" else None)

        values_by_variant = {}
        prepared_curves = {}
        for variant, runs in variants_runs.items():
            seed_values = {}
            final_values, gaps, target_eval_values = [], [], []
            for run in runs:
                final_score = run["curve"][-1][1]
                final_value = objective_value(final_score, detected_problem)
                seed_values[run["seed"]] = final_value
                final_values.append(final_value)
                run_gap = gap_percent(final_value, optimum, detected_problem) if optimum else None
                target_eval = evaluations_to_gap(run["curve"], optimum, detected_problem, gap_target)
                if run_gap is not None:
                    gaps.append(run_gap)
                if target_eval is not None:
                    target_eval_values.append(target_eval)
                gap_rows.append({
                    "instance": instance, "variant": variant, "seed": run["seed"],
                    "gap_target_percent": gap_target,
                    "evaluations_to_gap_target": "" if target_eval is None else target_eval,
                    "target_reached": "" if optimum is None else int(target_eval is not None),
                })
            values_by_variant[variant] = seed_values
            prepared_curves[variant] = runs
            run_meta = [metadata.get((instance, variant, run["seed"]), {}) for run in runs]
            seconds = []
            budget_evaluations = []
            actual_evaluations = []
            estimation_evaluations = []
            budget_overheads = []
            unbudgeted_estimations = []
            for meta in run_meta:
                try:
                    seconds.append(float(meta["seconds"]))
                except (KeyError, TypeError, ValueError):
                    pass
                try:
                    budget_evaluations.append(float(meta["evaluations"]))
                except (KeyError, TypeError, ValueError):
                    pass
                try:
                    if meta.get("actual_total_evaluations", "") != "":
                        actual_evaluations.append(float(meta["actual_total_evaluations"]))
                    elif meta.get("search_evaluations", "") != "":
                        actual_evaluations.append(
                            float(meta["search_evaluations"])
                            + float(meta.get("estimation_evaluations", 0))
                        )
                    else:
                        actual_evaluations.append(float(meta["evaluations"]))
                except (KeyError, TypeError, ValueError):
                    pass
                try:
                    estimation_evaluations.append(float(meta["estimation_evaluations"]))
                except (KeyError, TypeError, ValueError):
                    pass
                try:
                    budget_overheads.append(float(meta["budget_overhead"]))
                except (KeyError, TypeError, ValueError):
                    pass
                try:
                    unbudgeted_estimations.append(
                        float(meta.get("unbudgeted_estimation_evaluations", 0))
                    )
                except (TypeError, ValueError):
                    pass
            row = {
                "instance": instance, "problem": detected_problem, "variant": variant,
                "runs": len(runs), "seeds": ";".join(str(seed) for seed in sorted(seed_values)),
                "mean_final": float(np.mean(final_values)),
                "std_final_sample": sample_std(final_values),
                "median_final": float(np.median(final_values)),
                "best_final": float(min(final_values) if detected_problem == "tsp" else max(final_values)),
                "worst_final": float(max(final_values) if detected_problem == "tsp" else min(final_values)),
                "optimum": "" if optimum is None else optimum,
                "mean_gap_percent": float(np.mean(gaps)) if gaps else "",
                "median_gap_percent": float(np.median(gaps)) if gaps else "",
                "gap_target_percent": gap_target,
                "runs_reaching_gap_target": len(target_eval_values) if optimum is not None else "",
                "gap_target_reach_rate_percent": (100.0 * len(target_eval_values) / len(runs)
                                                   if optimum is not None else ""),
                "mean_evaluations_to_gap_target": float(np.mean(target_eval_values)) if target_eval_values else "",
                "mean_seconds": float(np.mean(seconds)) if seconds else "",
                "mean_budget_evaluations": float(np.mean(budget_evaluations)) if budget_evaluations else "",
                "mean_actual_evaluations": float(np.mean(actual_evaluations)) if actual_evaluations else "",
                "mean_estimation_evaluations": float(np.mean(estimation_evaluations)) if estimation_evaluations else "",
                "mean_budget_overhead": float(np.mean(budget_overheads)) if budget_overheads else "",
                "mean_unbudgeted_estimation_evaluations": float(np.mean(unbudgeted_estimations)) if unbudgeted_estimations else "",
            }
            summary_rows.append(row)

        instance_metrics[instance] = {"problem": detected_problem, "values": values_by_variant}
        plot_data[instance] = {
            "problem": detected_problem, "curves": prepared_curves, "results_dir": results_dir
        }

    write_csv(os.path.join(output_dir, "summary_experiments.csv"), summary_rows)
    write_csv(os.path.join(output_dir, "evaluations_to_gap_target.csv"), gap_rows)

    if do_wilcoxon:
        wilcoxon_rows = build_wilcoxon_rows(instance_metrics)
        if wilcoxon_rows:
            write_csv(os.path.join(output_dir, "wilcoxon_tests.csv"), wilcoxon_rows)
        else:
            print("Aucun ensemble apparié Shapley / variante de contrôle pour Wilcoxon.")
    if do_figures:
        for instance, data in plot_data.items():
            create_figures(instance, data, output_dir, points)

    print("\nRésumé expérimental :")
    print("%-24s %-12s %6s %12s %10s %12s" % (
        "instance", "variante", "runs", "moyenne", "écart-type", "gap moyen"
    ))
    for row in summary_rows:
        print("%-24s %-12s %6d %12.2f %10.2f %12s" % (
            row["instance"], row["variant"], row["runs"], row["mean_final"],
            row["std_final_sample"],
            "-" if row["mean_gap_percent"] == "" else "%.2f%%" % row["mean_gap_percent"]
        ))
    print("\nFichiers écrits dans : %s" % os.path.abspath(output_dir))
    if do_figures:
        print("Figures : convergence, boxplots, poids W(t), diversité des phéromones.")
    if do_wilcoxon:
        print("Wilcoxon apparié bilatéral avec correction de Holm : wilcoxon_tests.csv")
    return summary_rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--problem", choices=["auto", "tsp", "knapsack"], default="auto")
    parser.add_argument("--optimum", type=float, default=None,
                        help="surcharge manuelle permise seulement si une seule instance est analysée")
    parser.add_argument("--gap-target", type=float, default=2.0)
    parser.add_argument("--points", type=int, default=101)
    wilcoxon_group = parser.add_mutually_exclusive_group()
    wilcoxon_group.add_argument("--wilcoxon", dest="do_wilcoxon", action="store_true",
                                help="activer Wilcoxon apparié + correction de Holm (défaut)")
    wilcoxon_group.add_argument("--no-wilcoxon", dest="do_wilcoxon", action="store_false")
    figure_group = parser.add_mutually_exclusive_group()
    figure_group.add_argument("--figures", dest="do_figures", action="store_true",
                              help="générer les figures (défaut)")
    figure_group.add_argument("--no-figures", dest="do_figures", action="store_false")
    parser.set_defaults(do_wilcoxon=True, do_figures=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.gap_target < 0 or args.points < 2:
        raise SystemExit("--gap-target doit être positif ou nul et --points >= 2")
    analyze(
        results_dir=args.results_dir, output_dir=args.output_dir,
        problem_arg=args.problem, optimum_override=args.optimum,
        gap_target=args.gap_target, points=args.points,
        do_wilcoxon=args.do_wilcoxon, do_figures=args.do_figures,
    )


if __name__ == "__main__":
    main()
