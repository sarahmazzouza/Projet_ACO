"""Micro-benchmark local de la construction d'une solution pour les sacs à dos.

Exemple : python benchmark_knapsack.py --sizes 50,100,200 --repetitions 500
Ce script mesure l'implémentation installée sur la machine de l'utilisateur ; les temps
varient selon le processeur, Python et NumPy.
"""
import argparse
import time

from aco.colony import AntColony
from problems.knapsack import Knapsack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="50,100,200")
    parser.add_argument("--repetitions", type=int, default=500)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    sizes = [int(value.strip()) for value in args.sizes.split(",") if value.strip()]
    if args.repetitions < 1 or not sizes or any(size < 1 for size in sizes):
        parser.error("tailles et répétitions doivent être strictement positives")

    print("Construction d'une solution Knapsack — %d répétitions" % args.repetitions)
    print("%8s %14s %18s" % ("objets", "ms/évaluation", "évaluations/s"))
    for size in sizes:
        problem = Knapsack(size, seed=args.seed)
        colony = AntColony(problem, n_ants=1, seed=args.seed)
        started = time.perf_counter()
        for _ in range(args.repetitions):
            colony._construct(colony.tau)
        elapsed = time.perf_counter() - started
        ms = 1000.0 * elapsed / args.repetitions
        print("%8d %14.3f %18.1f" % (size, ms, 1000.0 / ms))


if __name__ == "__main__":
    main()
