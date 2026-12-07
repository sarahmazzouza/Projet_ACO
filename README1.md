# ACO multi-colonies et valeur de Shapley : l'hybridation aide-t-elle ?

Projet IVM2 2026. Ce dépôt contient une métaheuristique **ACO-MMAS multi-colonies** dont les colonies
forment un **jeu coopératif** : la valeur de Shapley mesure la contribution de chaque colonie et sert à
pondérer le partage de phéromones. Les expériences portent sur le **TSP** (berlin52, eil51, st70) et le
**sac à dos 0/1** (6 instances).

## Question et réponse en bref

**Question.** Pondérer les échanges entre colonies par la valeur de Shapley améliore-t-il la recherche,
à budget d'évaluations égal ?

**Réponse.** Non, dans notre cadre.
- L'architecture **multi-colonies** aide nettement par rapport à une colonie seule.
- La **pondération de Shapley** n'apporte aucun gain mesurable par rapport au partage uniforme, à un
  critère de qualité ou à l'absence d'échange, et elle consomme 15,75 % du budget.
- Pour s'assurer que ce résultat négatif ne vient pas du protocole, nous avons ensuite essayé de
  « donner toutes ses chances » au jeu (coût supprimé, allocation des fourmis, valorisation de la
  complémentarité, nouveau réglage, nouvelles graines). Rien n'y fait : seul un critère de qualité simple
  gagne sur une instance (St70). La cause est structurelle (valeur de type « maximum », colonies qui
  convergent, poids presque uniformes). Les explications détaillées sont dans le rapport (Partie F, 4.5).

## Deux étapes d'un même projet

| Étape | Rôle | Graines | Dossiers de résultats |
|---|---|---|---|
| **Étude principale** | 7 variantes, 9 instances, tests statistiques, analyse du jeu | 0 à 29 | `results_v1`, `figures_v1`, `results_sens_v1_berlin52`, `results_sensitivity_v1_kp` |
| **Expériences de confirmation** | vérifier que le résultat négatif vient de la méthode et non du protocole | 100 à 129 (fraîches) | `results_v2`, `results_v2_kp`, `results_sens_v2_berlin52`, `results_sens_v2_kp` |

Le suffixe `v1` / `v2` ne désigne que ces deux étapes : le code est le même, la seconde étape ajoute
des variantes (voir `CHANGES_V2.md`) sans modifier le comportement des anciennes.

## Contenu du dossier

```
main.py                    lance une expérience (variantes, instance, graines) et écrit les CSV
analyze_results.py         tableaux, tests de Wilcoxon + Holm, figures (étude principale)
analyse_v2.py              analyse des expériences de confirmation (Wilcoxon apparié + Holm par instance)
analyse_sensitivity_v2.py  statistiques de la sensibilité (IC bootstrap, Wilcoxon contre la référence)
run_sensitivity.py         étude de sensibilité, un paramètre à la fois
plot_sensitivity.py        figures de sensibilité
holm_par_instance.py       correction de Holm par instance
benchmark_knapsack.py      mesure de vitesse du sac à dos
generate_knapsack_instances.py   régénère les 6 instances de sac à dos (graine fixe)
run_final.sh, run_alloc.sh, run_v2_complet.sh   scripts des expériences de confirmation
aco/                       colonie ACO-MMAS (colony.py), multi-colonies (multi.py), politiques (policies.py)
game/                      jeu coopératif : shapley.py, coalition_value.py, free_value.py
problems/                  TSP et sac à dos
data/                      berlin52, eil51, st70 (TSPLIB) et data/knapsack_instances/ (6 CSV)
tests/                     74 tests unitaires
Dashboard_Projet.ipynb     tableau de bord d'exploration des résultats
README_MEMBRE3.md          documentation détaillée de l'intégration ACO / jeu / expérimentation
CHANGES.md, CHANGES_V2.md  historique des modifications de chaque étape
analyse_kp.txt             sortie de analyse_v2.py pour le sac à dos (confirmation)
sens_berlin52.txt, sens_kp.txt   sorties de analyse_sensitivity_v2.py
results_v1/ figures_v1/ results_v2/ results_v2_kp/ results_sens_*/   résultats (voir le tableau ci-dessus)
```

## Installation et tests

Python 3.10 ou plus.

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-analysis.txt
python -m pytest tests/ -q          # 74 tests
```

## Variantes

| Variante | Description |
|---|---|
| `single` | une seule colonie, même budget |
| `no_exchange` | 4 colonies sans aucun échange |
| `uniform` | échange avec des poids égaux |
| `random` | échange avec des poids aléatoires |
| `quality` | poids proportionnels à la qualité de la meilleure solution |
| `shapley` | poids de Shapley, v(S) estimée par des fourmis fictives, **coût imputé au budget** |
| `shapley_free` | idem, mais le coût n'est pas imputé (contrôle) |
| `fshap_mix` | Shapley avec v(S) gratuite (meilleures solutions de la fenêtre + complémentarité), poids pour le mélange |
| `fshap_alloc` | idem, les poids pilotent aussi le nombre de fourmis par colonie |
| `quality_alloc` | contrôle : même allocation, poids de qualité (sans théorie des jeux) |

Paramètres par défaut : 4 colonies de 10 fourmis, budget de 10 000 évaluations, T = 10, μ = 0,2,
m_s = 5, lissage 0,5, w_min = 0,05, λ = 0,5.

## Reproduire les résultats

Les temps indiqués sont indicatifs. Les 30 exécutions par variante prennent de quelques minutes (TSP)
à plusieurs heures (toutes les instances), selon la machine. Utilisez `--workers` pour paralléliser.

**Étude principale** (graines 0 à 29) :

```bash
python main.py --problem tsp --file data/berlin52.tsp --budget 10000 --runs 30 --workers 4 --save --results-dir results_v1
python main.py --problem knapsack --knapsack-file data/knapsack_instances/knap_correlated_n200_seed7.csv --budget 10000 --runs 30 --workers 4 --save --results-dir results_v1
python analyze_results.py --results-dir results_v1 --wilcoxon --figures --gap-target 2
```

(répéter pour eil51, st70 et les autres instances de sac à dos.)

**Expériences de confirmation** (graines fraîches 100 à 129, 7 variantes) :

```bash
python main.py --problem tsp --file data/berlin52.tsp --budget 10000 --runs 30 --seed-start 100 --workers 4 \
  --variants no_exchange uniform quality shapley fshap_mix fshap_alloc quality_alloc --save --results-dir results_v2
python analyse_v2.py results_v2            # tableaux (resume_v2.csv) et tests (tests_v2.csv)
```

Le script `run_v2_complet.sh` enchaîne toutes les instances (3 TSP et 6 sacs à dos). Pour le sac à dos,
remplacer `--problem tsp --file ...` par `--problem knapsack --knapsack-file ...` et utiliser
`--results-dir results_v2_kp`.

**Sensibilité du jeu à valeur gratuite** (une variable à la fois, 30 graines) :

```bash
python run_sensitivity.py --problem tsp --file data/berlin52.tsp --variant fshap_alloc --budget 10000 \
  --runs 30 --seed-start 100 --workers 4 --results-dir results_sens_v2_berlin52
python analyse_sensitivity_v2.py results_sens_v2_berlin52
```

Les anciens résultats de sensibilité (`results_sens_v1_*`) ont été produits avec la variante `shapley` :
`python run_sensitivity.py --problem tsp --file data/berlin52.tsp --budget 10000 --runs 30 --workers 4`.

## Où trouver quoi dans le rapport

| Partie du rapport | Dossier(s) ou fichier(s) |
|---|---|
| E, sections 1 à 3.2 (protocole, résultats, tests, sensibilité de la première étude) | `results_v1`, `results_sens_v1_*`, `figures_v1/tableaux` |
| E, 1.4, 2.4 (expériences de confirmation : méthode, résultats) | `results_v2`, `results_v2_kp`, `analyse_kp.txt`, `tests_v2.csv`, `resume_v2.csv` |
| E, 3.3 (sensibilité du jeu à valeur gratuite) | `results_sens_v2_berlin52`, `results_sens_v2_kp`, `sens_*.txt` |
| F (analyse) | `figures_v1`, colonnes `W_C*`, `ants_C*` des fichiers `*_cycles.csv` |

## Reproductibilité et limites

- Toutes les exécutions sont déterministes à graine fixée ; les variantes sont comparées sur **les mêmes
  graines** (tests appariés).
- Les graines 100 à 129 n'ont servi à aucun réglage : un pilote sur les graines 0 à 9 a été utilisé pour
  choisir λ et écarter les pistes sans effet.
- Une seule instance par type et par taille de sac à dos ; 30 graines ne détectent que des effets
  d'environ un demi-point d'écart sur les TSP. L'absence de différence significative n'est pas une preuve
  d'équivalence (voir le rapport, Partie F, 4.5 f).
- Les résultats de temps de calcul dépendent de la machine.
