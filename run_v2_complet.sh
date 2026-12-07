#!/bin/bash
# Évaluation v2 complète : 30 graines fraîches (100..129), 6 variantes, 3 TSP + 6 sacs à dos.
cd "$(dirname "$0")"
V="no_exchange uniform quality shapley fshap_mix fshap_alloc quality_alloc"
C="--budget 10000 --runs 30 --seed-start 100 --workers 2 --variants $V --save --results-dir results_v2_all"
for f in berlin52 eil51 st70; do
  python3 main.py --problem tsp --file data/$f.tsp $C
done
for k in data/knapsack_instances/*.csv; do
  python3 main.py --problem knapsack --knapsack-file "$k" $C
done
python3 analyse_v2.py results_v2_all
