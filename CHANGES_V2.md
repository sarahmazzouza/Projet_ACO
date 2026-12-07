# Version 2 : jeu coopératif gratuit + allocation des fourmis

## Pourquoi
La v1 (Shapley sur v(S) estimé par des fourmis fictives) coûte 15,75 % du budget, ne bat ni le partage
uniforme ni l'absence d'échange, et ne pilote que le mélange des phéromones.

## Ce qui change
- `game/free_value.py` (nouveau) : v(S) **gratuite**, calculée sur les meilleures solutions de la
  dernière fenêtre de T itérations de chaque colonie : v(S) = q(S) + lam * D(S), où q = meilleur score
  (échelle [0,1]) et D = distance de Jaccard moyenne entre les solutions des colonies de S
  (complémentarité). Coût : 0 évaluation. `allocate_ants()` répartit les fourmis (min 2 par colonie).
- `aco/policies.py` : `FreeShapleyPolicy` (variantes `fshap_mix` = poids pour le mélange seulement,
  `fshap_alloc` = poids aussi pour la répartition des fourmis) et `QualityAllocPolicy`
  (`quality_alloc`, contrôle : même allocation mais poids = qualité, sans théorie des jeux).
- `aco/colony.py` : suivi de `window_best` (aucun effet sur le générateur aléatoire : les résultats v1
  restent reproductibles). `aco/multi.py` : application de l'allocation après chaque cycle ; total de
  fourmis constant (40), colonne `ants_Ci` ajoutée au CSV de cycles.
- `main.py` : variantes `fshap_mix`, `fshap_alloc`, `quality_alloc`, option `--lam` (défaut 0,5).
- `tests/test_free_value.py` : 6 tests (les 68 tests existants passent toujours).
- `analyse_v2.py`, `run_final.sh`, `run_alloc.sh` : évaluation finale reproductible.

## Protocole
Réglage sur un pilote (graines 0-9, berlin52 et eil51), puis évaluation sur des **graines fraîches
100-129** (30 par variante, budget 10 000, mêmes graines pour toutes les variantes), Wilcoxon apparié,
Holm par instance. Résultats dans `results_v2/` (`resume_v2.csv`, `tests_v2.csv`).
