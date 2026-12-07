"""Lance les variantes ACO / ACO multi-colonies + politiques d'échange.

Exemples :
    python main.py --problem tsp --file data/berlin52.tsp --budget 10000 --runs 30 --workers 4 --save
    python main.py --problem tsp --file data/eil51.tsp --budget 10000 --runs 30 --workers 4 --save
    python main.py --problem knapsack --n 100 --kind correlated --budget 10000 --runs 30 --workers 4 --save

Les variantes `shapley` imputent les évaluations de coalition au budget ; `shapley_free`
exécute exactement les mêmes évaluations mais ne les déduit pas du budget. Cette dernière
sert uniquement de contrôle expérimental, pas de comparaison à coût de calcul égal.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from aco.multi import MODERATE_PROFILES, PROFILES, MultiColonyACO, run_single_colony, save_result
from aco.policies import (
    FreeShapleyPolicy,
    NoExchangePolicy,
    QualityAllocPolicy,
    QualityProportionalPolicy,
    RandomDirichletPolicy,
    ShapleyPolicy,
    UniformPolicy,
)
from problems.knapsack import Knapsack
from problems.tsp import TSP

VARIANTS = [
    "single", "no_exchange", "uniform", "random", "quality", "shapley", "shapley_free",
    "fshap_mix", "fshap_alloc", "quality_alloc",
]


def build_problem(args):
    if args.problem == "tsp":
        if args.file:
            return TSP.from_file(args.file)
        return TSP.random(args.random_n, seed=args.instance_seed)
    if getattr(args, "knapsack_file", None):
        return Knapsack.from_file(args.knapsack_file)
    return Knapsack(args.n, seed=args.instance_seed, kind=args.kind)


def get_profiles(profile_set):
    return PROFILES if profile_set == "standard" else MODERATE_PROFILES


def run_variant(variant, problem, seed, args):
    profiles = get_profiles(args.profile_set)
    if variant == "single":
        return run_single_colony(
            problem, args.budget, n_ants=args.k * args.n_ants, seed=seed,
            params=profiles[1]
        )

    if variant == "no_exchange":
        policy = NoExchangePolicy()
    elif variant == "uniform":
        policy = UniformPolicy()
    elif variant == "random":
        policy = RandomDirichletPolicy(concentration=args.dirichlet_alpha)
    elif variant == "quality":
        policy = QualityProportionalPolicy()
    elif variant == "shapley":
        policy = ShapleyPolicy(
            problem, k=args.k, m_s=args.m_s, w_min=args.w_min,
            smoothing=args.smoothing, charge_evaluations=True,
        )
    elif variant == "shapley_free":
        policy = ShapleyPolicy(
            problem, k=args.k, m_s=args.m_s, w_min=args.w_min,
            smoothing=args.smoothing, charge_evaluations=False,
        )
    elif variant == "fshap_mix":
        policy = FreeShapleyPolicy(k=args.k, lam=args.lam, w_min=args.w_min,
                                   smoothing=args.smoothing, allocate=False)
    elif variant == "fshap_alloc":
        policy = FreeShapleyPolicy(k=args.k, lam=args.lam, w_min=args.w_min,
                                   smoothing=args.smoothing, allocate=True)
    elif variant == "quality_alloc":
        policy = QualityAllocPolicy()
    else:
        raise ValueError("variante inconnue : %s" % variant)

    algo = MultiColonyACO(
        problem, policy, k=args.k, n_ants=args.n_ants, T=args.T,
        mu=args.mu, profiles=profiles, seed=seed
    )
    return algo.run(args.budget)


def describe(problem, score):
    if isinstance(problem, TSP):
        value = -float(score)
        return value, problem.gap(value)
    value = float(score)
    return value, problem.gap(value)


def is_success(problem, score):
    if problem.optimum is None:
        return None
    value = -float(score) if isinstance(problem, TSP) else float(score)
    return bool(np.isclose(value, problem.optimum, rtol=0.0, atol=1e-9))


def evaluations_to_gap(problem, curve, target_percent=2.0):
    """Première évaluation où la meilleure solution atteint le gap cible, sinon None."""
    if problem.optimum is None:
        return None
    for evaluations, score in curve:
        value = -float(score) if isinstance(problem, TSP) else float(score)
        gap = (100.0 * (value - problem.optimum) / problem.optimum
               if isinstance(problem, TSP)
               else 100.0 * (problem.optimum - value) / problem.optimum)
        if gap <= target_percent:
            return int(evaluations)
    return None


def write_rows(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def merge_run_rows(path, new_rows, fieldnames):
    """Fusionne les résumés par graine sans perdre les exécutions précédentes."""
    merged = {}
    if os.path.exists(path):
        with open(path, "r", newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                try:
                    key = (row.get("variant"), int(row.get("seed", -1)))
                except (TypeError, ValueError):
                    continue
                merged[key] = row
    for row in new_rows:
        merged[(row["variant"], int(row["seed"]))] = row
    ordered = [merged[key] for key in sorted(merged, key=lambda item: (item[0], item[1]))]
    write_rows(path, ordered, fieldnames)


def sample_std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def validate_args(args):
    if args.runs < 1:
        raise ValueError("--runs doit être supérieur ou égal à 1")
    if args.seed_start < 0:
        raise ValueError("--seed-start doit être positif ou nul")
    if args.budget < args.k * args.n_ants:
        raise ValueError("--budget doit permettre au moins une itération (%d évaluations)"
                         % (args.k * args.n_ants))
    if not 1 <= args.k <= 4:
        raise ValueError("--k doit être compris entre 1 et 4 (quatre profils disponibles)")
    if args.n_ants < 1 or args.T < 1 or args.m_s < 1 or args.workers < 1:
        raise ValueError("--n-ants, --T, --m-s et --workers doivent être positifs")
    if not 0.0 <= args.mu <= 1.0:
        raise ValueError("--mu doit être compris entre 0 et 1")
    if not 0.0 <= args.w_min or not np.isfinite(args.w_min):
        raise ValueError("--w-min doit être fini et positif ou nul")
    if not 0.0 < args.smoothing <= 1.0:
        raise ValueError("--smoothing doit être dans ]0, 1]")
    if not np.isfinite(args.dirichlet_alpha) or args.dirichlet_alpha <= 0:
        raise ValueError("--dirichlet-alpha doit être strictement positif")
    if not np.isfinite(args.gap_target) or args.gap_target < 0:
        raise ValueError("--gap-target doit être fini et positif ou nul")
    if args.problem == "tsp" and not args.file and args.random_n < 3:
        raise ValueError("--random-n doit être au moins égal à 3")
    if args.problem == "knapsack" and args.n < 1:
        raise ValueError("--n doit être positif")
    if args.problem == "knapsack" and args.knapsack_file and not os.path.isfile(args.knapsack_file):
        raise ValueError("fichier Knapsack introuvable : %s" % args.knapsack_file)
    if args.problem == "tsp" and args.knapsack_file:
        raise ValueError("--knapsack-file ne peut être utilisé qu'avec --problem knapsack")
    if args.problem == "tsp" and args.file and not os.path.isfile(args.file):
        raise ValueError("fichier TSP introuvable : %s" % args.file)


def _worker_run(payload):
    """Fonction au niveau module, nécessaire au multiprocessing Windows (spawn)."""
    variant, problem, seed, config = payload
    args = argparse.Namespace(**config)
    result = run_variant(variant, problem, seed, args)
    return variant, seed, result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--problem", choices=["tsp", "knapsack"], default="tsp")
    parser.add_argument("--file", help="fichier TSPLIB (.tsp)")
    parser.add_argument("--random-n", type=int, default=30, help="TSP aléatoire de n villes")
    parser.add_argument("--n", type=int, default=100, help="nombre d'objets du sac à dos (génération à la volée)")
    parser.add_argument("--knapsack-file", help="instance Knapsack CSV (colonnes item,weight,value,capacity,kind)")
    parser.add_argument("--kind", choices=["uncorrelated", "correlated"], default="uncorrelated")
    parser.add_argument("--instance-seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=10000, help="évaluations imputées au budget")
    parser.add_argument("--runs", type=int, default=3, help="nombre de graines")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-ants", type=int, default=10, help="fourmis par colonie")
    parser.add_argument("--T", type=int, default=10, help="période de coopération")
    parser.add_argument("--mu", type=float, default=0.2, help="intensité de partage")
    parser.add_argument("--m-s", type=int, default=5, help="fourmis d'évaluation par coalition")
    parser.add_argument("--smoothing", type=float, default=0.5)
    parser.add_argument("--w-min", type=float, default=0.05)
    parser.add_argument("--lam", type=float, default=0.5,
                        help="poids du terme de complémentarité dans v(S) (version 2)")
    parser.add_argument("--dirichlet-alpha", type=float, default=1.0)
    parser.add_argument("--profile-set", choices=["standard", "moderate"], default="standard")
    parser.add_argument("--gap-target", type=float, default=2.0,
                        help="gap cible en %% pour mesurer le nombre d'évaluations nécessaire")
    parser.add_argument("--workers", type=int, default=1,
                        help="processus parallèles (1 = séquentiel ; essayer 2 à 4 sous Windows)")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--save", action="store_true", help="écrire les CSV dans results/")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None):
    args = parse_args(argv)
    problem = build_problem(args)
    label = "longueur" if isinstance(problem, TSP) else "valeur"
    print(
        "Instance : %s | budget = %d | %d graines | graines = %d..%d | optimum = %s"
        % (problem.name, args.budget, args.runs, args.seed_start,
           args.seed_start + args.runs - 1,
           problem.optimum if problem.optimum is not None else "inconnu")
    )
    print("Profils : %s | workers : %d | gap cible : %.2f%%" % (
        args.profile_set, args.workers, args.gap_target
    ))

    config = {
        key: getattr(args, key) for key in (
            "budget", "k", "n_ants", "T", "mu", "m_s", "smoothing", "w_min",
            "dirichlet_alpha", "profile_set", "knapsack_file", "lam"
        )
    }
    seeds = list(range(args.seed_start, args.seed_start + args.runs))
    tasks = [(variant, problem, seed, config)
             for variant in args.variants for seed in seeds]

    completed = []
    if args.workers == 1:
        for index, task in enumerate(tasks, start=1):
            completed.append(_worker_run(task))
            if len(tasks) > 1:
                print("\rExécutions terminées : %d/%d" % (index, len(tasks)), end="", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(_worker_run, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                completed.append(future.result())
                print("\rExécutions terminées : %d/%d" % (index, len(tasks)), end="", flush=True)
    if len(tasks) > 1:
        print()

    by_variant = {variant: [] for variant in args.variants}
    for variant, seed, result in completed:
        by_variant[variant].append((seed, result))

    print("%-14s %12s %10s %10s %10s %12s %10s" % (
        "variante", "moy. " + label, "écart-type", "meilleur", "gap moyen", "éval. gap 2%", "temps(s)"
    ))
    for variant in args.variants:
        run_rows, values, gaps, secs, target_evals = [], [], [], [], []
        for seed, result in sorted(by_variant[variant], key=lambda item: item[0]):
            value, gap = describe(problem, result.best_score)
            success = is_success(problem, result.best_score)
            to_target = evaluations_to_gap(problem, result.curve, args.gap_target)
            values.append(value)
            secs.append(result.seconds)
            if gap is not None:
                gaps.append(gap)
            if to_target is not None:
                target_evals.append(to_target)
            search_evaluations = result.evaluations - result.overhead
            row = {
                "variant": variant,
                "problem": "tsp" if isinstance(problem, TSP) else "knapsack",
                "instance": problem.name,
                "seed": seed,
                "budget": result.budget,
                "evaluations": result.evaluations,
                "search_evaluations": search_evaluations,
                "actual_total_evaluations": search_evaluations + result.estimation_evaluations,
                "budget_overhead": result.overhead,
                "estimation_evaluations": result.estimation_evaluations,
                "unbudgeted_estimation_evaluations": result.estimation_evaluations - result.overhead,
                "k": args.k,
                "n_ants": args.n_ants,
                "T": args.T,
                "mu": args.mu,
                "m_s": args.m_s,
                "smoothing": args.smoothing,
                "w_min": args.w_min,
                "profile_set": args.profile_set,
                "instance_seed": "" if args.knapsack_file else args.instance_seed,
                "instance_file": args.knapsack_file or "",
                "objective_value": value,
                "optimum": "" if problem.optimum is None else problem.optimum,
                "gap_percent": "" if gap is None else gap,
                "success": "" if success is None else int(success),
                "gap_target_percent": args.gap_target,
                "evaluations_to_gap_target": "" if to_target is None else to_target,
                "seconds": result.seconds,
            }
            run_rows.append(row)
            if result.evaluations > args.budget:
                raise RuntimeError("budget dépassé pour %s, graine %d" % (variant, seed))
            if args.save:
                save_result(result, args.results_dir, problem.name)

        best_value = min(values) if isinstance(problem, TSP) else max(values)
        mean_gap = float(np.mean(gaps)) if gaps else None
        mean_to_target = float(np.mean(target_evals)) if target_evals else None
        print("%-14s %12.2f %10.2f %10.2f %9s%% %12s %10.2f" % (
            variant, np.mean(values), sample_std(values), best_value,
            "-" if mean_gap is None else "%.2f" % mean_gap,
            "-" if mean_to_target is None else "%.0f" % mean_to_target,
            np.mean(secs)
        ))
        if args.save and run_rows:
            safe_name = problem.name.replace(os.sep, "_")
            raw_path = os.path.join(args.results_dir, "runs_%s_%s.csv" % (safe_name, variant))
            merge_run_rows(raw_path, run_rows, list(run_rows[0].keys()))

    if args.save:
        print("CSV écrits dans %s/" % os.path.abspath(args.results_dir))
        print("Analyse : python analyze_results.py --results-dir %s --wilcoxon --figures" % args.results_dir)


if __name__ == "__main__":
    main()
