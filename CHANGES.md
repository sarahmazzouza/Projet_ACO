# Modifications de la version améliorée

## Performance et problèmes

- `aco/colony.py` : les actions et les composantes de transition sont exploitées via des tableaux NumPy ; les probabilités sont calculées par softmax en espace logarithmique. Les problèmes principaux proposent `transition_values()` pour éviter la boucle Python de calcul des poids.
- `problems/tsp.py` : génération vectorisée des villes non visitées, accès vectorisé aux phéromones/heuristiques, validation de la matrice symétrique et de la tournée complète avant de renforcer l'arête de retour ; retrait de `import math` inutilisé.
- `problems/knapsack.py` : actions admissibles calculées par masque NumPy ; `is_complete()` ne reconstruit plus la liste des actions ; `step()` rejette les indices, doublons et choix infaisables ; validation des données, poids/valeurs entiers et capacité ; optimum par programmation dynamique conservé.
- `data/eil51.tsp` et `data/st70.tsp` ajoutés ; les optima officiels correspondants sont présents dans `KNOWN_OPTIMA`.
- Six instances Knapsack CSV ajoutées (50/100/200 objets, corrélées et non corrélées), avec capacité stockée, ainsi qu’un chargeur `Knapsack.from_file()` et `--knapsack-file`.
- `generate_knapsack_instances.py` permet de régénérer les six jeux de données avec une graine fixe.

## Politiques et contrôles expérimentaux

- `aco/policies.py` : ajout d'une politique Dirichlet (`random`), d'une politique proportionnelle à la qualité des meilleures solutions (`quality`) et d'un mode Shapley sans coût imputé (`shapley_free`).
- `aco/multi.py` : séparation entre les évaluations d'estimation réellement réalisées et le surcoût déduit du budget ; le CSV de cycle expose ces deux compteurs. Le calcul de convergence est toujours enregistré après le coût imputé du cycle.
- `aco/multi.py` : ajout d'un jeu de profils `moderate` pour tester la sensibilité aux profils des colonies, notamment C3.
- `main.py` : ajout de `--workers`, `--knapsack-file`, `--profile-set`, `--w-min`, `--dirichlet-alpha`, des sept variantes, du suivi du coût réel et du coût imputé, des paramètres expérimentaux et du nombre d'évaluations nécessaire pour atteindre un gap cible.

## Analyse statistique et figures

- `analyze_results.py` : optimum déterminé par instance via `KNOWN_OPTIMA` ou les CSV `runs_*.csv`, et non par un unique `--optimum` appliqué à tout le dossier.
- `analyze_results.py` : calcul des gaps moyens et médians, des évaluations nécessaires pour atteindre le gap cible, et du temps/coût moyen quand les métadonnées sont disponibles.
- `analyze_results.py` : Wilcoxon apparié bilatéral, différence médiane, direction du résultat et correction de Holm-Bonferroni sur la famille de comparaisons.
- `analyze_results.py` : génération de courbes de convergence avec bande ± écart-type, boxplots des objectifs finaux, évolution des poids Shapley W(t) et diversité des phéromones.
- Suppression de l'ancien correctif des courbes Shapley historiques : les expériences doivent être relancées avec la nouvelle version pour éviter de mélanger deux conventions de comptage/diversité.
- `run_sensitivity.py` ajouté : étude un facteur à la fois pour `mu`, `T`, `m_s`, `smoothing` et `w_min`.
- `benchmark_knapsack.py` ajouté pour mesurer le temps moyen par solution sur l'ordinateur local.

## Documentation et tests

- `README.md` simplifié et lien vers `README_MEMBRE3.md`, qui décrit l'ensemble de la partie d'intégration et les commandes de reproduction.
- `requirements-analysis.txt` contient SciPy et Matplotlib.
- Tests ajoutés pour les politiques, le mode Shapley gratuit, l'agrégation multi-instance, Holm, les figures, les validations Knapsack/TSP, les options de ligne de commande et la fusion des CSV.
- Le test Berlin52 saute explicitement avec `pytest.skip()` si le fichier de données n'est pas fourni.
