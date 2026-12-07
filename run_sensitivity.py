"""Étude de sensibilité un facteur à la fois pour la variante Shapley (v1) ou fshap_* (v2).

Paramètres étudiés : mu, T, m_s, smoothing et w_min. Les autres paramètres restent
fixés à leur valeur de référence afin d'interpréter l'effet de chaque facteur.

Exemple (petite étude pour tester le script) :
    python run_sensitivity.py --problem tsp --file data/berlin52.tsp --budget 10000 \
        --runs 5 --workers 2 --mu-values 0.1,0.2 --T-values 10,20

Étude plus complète :
    python run_sensitivity.py --problem tsp --file data/berlin52.tsp --budget 10000 \
        --runs 30 --workers 4
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from main import build_problem, describe, run_variant
from problems.tsp import TSP

DEFAULTS = {
    "mu": [0.05, 0.10, 0.20, 0.30],
    "T": [5, 10, 20],
    "m_s": [5, 10, 30],
    "smoothing": [0.25, 0.50, 0.75, 1.0],
    "w_min": [0.0, 0.025, 0.05, 0.10],
    "lam": [0.0, 0.25, 0.5, 1.0, 2.0],
}


def parse_values(text, cast):
    try:
        return [cast(piece.strip()) for piece in text.split(",") if piece.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("liste de valeurs invalide : %s" % text) from exc


def worker(task):
    factor, value, problem, seed, config = task
    args = argparse.Namespace(**config)
    result = run_variant(args.variant, problem, seed, args)
    objective, gap = describe(problem, result.best_score)
    return {
        "factor": factor,
        "parameter_value": value,
        "instance": problem.name,
        "seed": seed,
        "budget": result.budget,
        "evaluations": result.evaluations,
        "search_evaluations": result.evaluations - result.overhead,
        "actual_total_evaluations": (result.evaluations - result.overhead
                                      + result.estimation_evaluations),
        "budget_overhead": result.overhead,
        "estimation_evaluations": result.estimation_evaluations,
        "k": args.k,
        "n_ants": args.n_ants,
        "T": args.T,
        "mu": args.mu,
        "m_s": args.m_s,
        "smoothing": args.smoothing,
        "w_min": args.w_min,
        "variant": args.variant,
        "lam": args.lam,
        "profile_set": args.profile_set,
        "objective_value": objective,
        "optimum": "" if problem.optimum is None else problem.optimum,
        "gap_percent": "" if gap is None else gap,
        "seconds": result.seconds,
    }


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=["tsp", "knapsack"], default="tsp")
    parser.add_argument("--file", help="fichier TSPLIB pour le TSP")
    parser.add_argument("--knapsack-file", help="instance Knapsack CSV fournie")
    parser.add_argument("--random-n", type=int, default=30)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--kind", choices=["uncorrelated", "correlated"], default="uncorrelated")
    parser.add_argument("--instance-seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=10000)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-ants", type=int, default=10)
    parser.add_argument("--mu-values", default=",".join(map(str, DEFAULTS["mu"])))
    parser.add_argument("--T-values", default=",".join(map(str, DEFAULTS["T"])))
    parser.add_argument("--m-s-values", default=",".join(map(str, DEFAULTS["m_s"])))
    parser.add_argument("--smoothing-values", default=",".join(map(str, DEFAULTS["smoothing"])))
    parser.add_argument("--w-min-values", default=",".join(map(str, DEFAULTS["w_min"])))
    parser.add_argument("--variant", default="shapley",
                        choices=["shapley", "fshap_mix", "fshap_alloc"],
                        help="variante étudiée (version 2 : fshap_mix ou fshap_alloc)")
    parser.add_argument("--lam-values", default=",".join(map(str, DEFAULTS["lam"])))
    parser.add_argument("--profile-set", choices=["standard", "moderate"], default="standard")
    parser.add_argument("--results-dir", default="results_sensitivity")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.workers < 1 or args.seed_start < 0 or args.budget < args.k * args.n_ants:
        parser.error("runs, workers, seed-start et budget doivent permettre au moins une itération")
    if not 1 <= args.k <= 4:
        parser.error("k doit être compris entre 1 et 4")
    if args.problem == "knapsack" and args.knapsack_file and not os.path.isfile(args.knapsack_file):
        parser.error("fichier Knapsack introuvable : %s" % args.knapsack_file)
    if args.problem == "tsp" and args.knapsack_file:
        parser.error("--knapsack-file ne peut être utilisé qu'avec --problem knapsack")
    if args.problem == "tsp" and args.file and not os.path.isfile(args.file):
        parser.error("fichier TSP introuvable : %s" % args.file)
    args.values_by_factor = {
        "mu": parse_values(args.mu_values, float),
        "T": parse_values(args.T_values, int),
        "m_s": parse_values(args.m_s_values, int),
        "smoothing": parse_values(args.smoothing_values, float),
        "w_min": parse_values(args.w_min_values, float),
        "lam": parse_values(args.lam_values, float),
    }
    # m_s n'existe que pour Shapley v1 ; lam n'existe que pour la version 2 (v(S) gratuite).
    if args.variant == "shapley":
        args.values_by_factor.pop("lam")
    else:
        args.values_by_factor.pop("m_s")
    if any(not values for values in args.values_by_factor.values()):
        parser.error("chaque liste de sensibilité doit contenir au moins une valeur")
    for value in args.values_by_factor["mu"]:
        if not 0 <= value <= 1:
            parser.error("toutes les valeurs de mu doivent être dans [0, 1]")
    if any(value < 1 for value in args.values_by_factor["T"] + args.values_by_factor.get("m_s", [])):
        parser.error("T et m_s doivent être positifs")
    if any(not 0 < value <= 1 for value in args.values_by_factor["smoothing"]):
        parser.error("smoothing doit être dans ]0, 1]")
    if any(value < 0 or not np.isfinite(value) for value in args.values_by_factor["w_min"]):
        parser.error("w_min doit être positif ou nul et fini")
    return args


def main(argv=None):
    args = parse_args(argv)
    problem = build_problem(args)
    seeds = range(args.seed_start, args.seed_start + args.runs)
    tasks = []
    base = {
        "budget": args.budget, "k": args.k, "n_ants": args.n_ants,
        "T": 10, "mu": 0.2, "m_s": 5, "smoothing": 0.5, "w_min": 0.05,
        "dirichlet_alpha": 1.0, "profile_set": args.profile_set,
        "variant": args.variant, "lam": 0.5,
    }
    for factor, values in args.values_by_factor.items():
        for value in values:
            config = dict(base)
            config[factor] = value
            for seed in seeds:
                tasks.append((factor, value, problem, seed, config))

    rows = []
    if args.workers == 1:
        for index, task in enumerate(tasks, start=1):
            rows.append(worker(task))
            if len(tasks) > 1:
                print("\rÉtude de sensibilité : %d/%d" % (index, len(tasks)), end="", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(worker, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                print("\rÉtude de sensibilité : %d/%d" % (index, len(tasks)), end="", flush=True)
    print()
    rows.sort(key=lambda row: (row["factor"], float(row["parameter_value"]), row["seed"]))
    os.makedirs(args.results_dir, exist_ok=True)
    write_csv(os.path.join(args.results_dir, "sensitivity_runs.csv"), rows)

    summary = []
    groups = {}
    for row in rows:
        groups.setdefault((row["factor"], row["parameter_value"]), []).append(row)
    for (factor, value), group in sorted(groups.items()):
        objectives = [row["objective_value"] for row in group]
        gaps = [float(row["gap_percent"]) for row in group if row["gap_percent"] != ""]
        summary.append({
            "instance": problem.name,
            "factor": factor,
            "parameter_value": value,
            "runs": len(group),
            "mean_objective": float(np.mean(objectives)),
            "std_objective_sample": float(np.std(objectives, ddof=1)) if len(objectives) > 1 else 0.0,
            "mean_gap_percent": float(np.mean(gaps)) if gaps else "",
            "mean_seconds": float(np.mean([row["seconds"] for row in group])),
            "mean_estimation_evaluations": float(np.mean([row["estimation_evaluations"] for row in group])),
        })
    write_csv(os.path.join(args.results_dir, "sensitivity_summary.csv"), summary)
    print("Résultats : %s" % os.path.abspath(args.results_dir))
    print("CSV : sensitivity_runs.csv et sensitivity_summary.csv")


if __name__ == "__main__":
    main()
