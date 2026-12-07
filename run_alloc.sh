#!/bin/bash
cd "$(dirname "$0")"
for f in berlin52 eil51 st70; do
  python3 main.py --problem tsp --file data/$f.tsp --budget 10000 --runs 30 --seed-start 100 --workers 2 \
    --variants fshap_alloc --save --results-dir results_v2 > alloc_$f.log 2>&1
done
echo done > alloc_done.flag
