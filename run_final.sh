#!/bin/bash
# Évaluation finale v2 : graines fraîches 100..129 (non utilisées pour le réglage du pilote)
cd "$(dirname "$0")"
for f in berlin52 eil51 st70; do
  python3 main.py --problem tsp --file data/$f.tsp --budget 10000 --runs 30 --seed-start 100 --workers 2 \
    --variants no_exchange uniform quality shapley fshap_mix quality_alloc --save --results-dir results_v2 > final_$f.log 2>&1
done
echo done > final_done.flag
