"""Génère les six instances Knapsack CSV fournies dans data/knapsack_instances.

Exemple : python generate_knapsack_instances.py --seed 7
Les tableaux produits sont les mêmes que Knapsack(n, seed=7, kind=...).
"""
import argparse
import csv
import os

from problems.knapsack import Knapsack


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7, help="graine fixant les données des instances")
    parser.add_argument("--output-dir", default="data/knapsack_instances")
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    for kind in ("uncorrelated", "correlated"):
        for n in (50, 100, 200):
            problem = Knapsack(n=n, seed=args.seed, kind=kind)
            name = "knap_%s_n%d_seed%d.csv" % (kind, n, args.seed)
            path = os.path.join(args.output_dir, name)
            with open(path, "w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["item", "weight", "value", "capacity", "kind", "instance_seed"])
                for item, (weight, value) in enumerate(zip(problem.w, problem.v)):
                    writer.writerow([item, int(weight), int(value), problem.cap, kind, args.seed])
            print("%s | n=%d | capacity=%d | optimum=%d" % (
                path, n, problem.cap, problem.optimum
            ))


if __name__ == "__main__":
    main()
