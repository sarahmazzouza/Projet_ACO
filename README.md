# Projet ACO multi-colonies + théorie des jeux de Shapley

Ce dépôt contient l'implémentation d'une métaheuristique ACO-MMAS multi-colonies, l'évaluation
des coalitions et le partage de phéromones pondéré par la valeur de Shapley, appliqués au TSP et
au sac à dos 0/1.

## Démarrage rapide

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-analysis.txt
python -m pytest tests/ -v
```

Exemple d'expérience TSP sur Berlin52 :

```bash
python main.py --problem tsp --file data/berlin52.tsp --budget 10000 --runs 30 --workers 4 --save --results-dir results
```

Exemple avec une instance Knapsack CSV fournie :

```bash
python main.py --problem knapsack --knapsack-file data/knapsack_instances/knap_uncorrelated_n100_seed7.csv --budget 10000 --runs 30 --workers 4 --save --results-dir results
```

Analyser ensuite les CSV et générer les tableaux/statistiques/figures :

```bash
python analyze_results.py --results-dir results --wilcoxon --figures --gap-target 2
```

Benchmark de vitesse pour le Knapsack (sur la machine locale) :

```bash
python benchmark_knapsack.py --sizes 50,100,200 --repetitions 500
```

Étude de sensibilité des paramètres Shapley :

```bash
python run_sensitivity.py --problem tsp --file data/berlin52.tsp --budget 10000 --runs 10 --workers 4
```

## Documentation complète

Lire **[README_MEMBRE3.md](README_MEMBRE3.md)** pour comprendre :

- l'architecture et le rôle de chaque module ;
- l'algorithme ACO-MMAS normalisé ;
- la fonction de coalition, le calcul de Shapley et l'échange des phéromones ;
- les variantes de contrôle, le budget et les évaluations supplémentaires ;
- les commandes TSP/Knapsack, le parallélisme, l'analyse statistique et l'étude de sensibilité ;
- les fichiers CSV et les quatre figures produites ;
- les six instances Knapsack fournies et leur génération reproductible.

## Variantes disponibles

`single`, `no_exchange`, `uniform`, `random`, `quality`, `shapley`, `shapley_free`.

`shapley` impute le coût des évaluations de coalition au budget. `shapley_free` exécute les mêmes
évaluations, mais ne les retire pas du budget ; ce dernier contrôle n'est donc pas à coût de calcul
égal.
