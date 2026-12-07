# Partie Membre 3 — Intégration ACO multi-colonies, coopération Shapley et expérimentation

Ce document explique la partie d'intégration du projet afin que les autres membres puissent
comprendre le rôle de chaque module, suivre le déroulement d'une exécution, lancer les tests,
reproduire les expériences et interpréter les fichiers générés.

---

## 1. Objectif de cette partie

Le projet étudie une métaheuristique d'optimisation par colonies de fourmis (ACO), basée sur
une variante normalisée de MAX-MIN Ant System (MMAS), à laquelle on ajoute un mécanisme de
coopération entre plusieurs colonies.

Chaque colonie possède sa propre matrice ou son propre vecteur de phéromones et ses propres
paramètres. Les colonies construisent leurs solutions indépendamment. À intervalles réguliers,
une politique calcule des poids de partage. Ces poids servent à déterminer l'influence de la
phéromone moyenne des colonies sur chacune d'elles.

La variante étudiée utilise la valeur de Shapley pour estimer la contribution marginale de
chaque colonie à la qualité des coalitions. Des politiques de contrôle sont également présentes
pour vérifier que l'intérêt éventuel de Shapley ne vient pas simplement du fait de partager des
phéromones avec des poids non uniformes.

## 2. Organisation des fichiers

```text
Projet_ACO_corrige/
│
├── aco/
│   ├── colony.py          # Une colonie ACO-MMAS et la construction des solutions
│   ├── multi.py           # Coordination de plusieurs colonies, échange et budget
│   └── policies.py        # Politiques d'échange : uniforme, aléatoire, qualité, Shapley
│
├── game/
│   ├── coalition_value.py # Évaluation des coalitions et normalisation de v(S)
│   └── shapley.py         # Calcul exact des valeurs de Shapley et poids lissés
│
├── problems/
│   ├── tsp.py             # Problème du voyageur de commerce
│   └── knapsack.py        # Problème du sac à dos 0/1
│
├── data/
│   ├── berlin52.tsp
│   ├── eil51.tsp
│   ├── st70.tsp
│   └── knapsack_instances/  # Six CSV Knapsack (50/100/200, deux types)
│
├── tests/                 # Tests unitaires et tests d'intégration
├── results/               # CSV produits par les expériences
│
├── main.py                # Point d'entrée des expériences comparatives
├── analyze_results.py     # Tableaux, statistiques et figures
├── run_sensitivity.py     # Étude de sensibilité des paramètres Shapley
├── generate_knapsack_instances.py # Régénération déterministe des six CSV Knapsack
├── benchmark_knapsack.py  # Mesure du temps par évaluation sur la machine locale
├── requirements.txt
└── requirements-analysis.txt
```

### Rôle des modules

| Fichier | Responsabilité |
|---|---|
| `aco/colony.py` | Construire une solution par fourmi, calculer les probabilités, mettre à jour les phéromones et exposer une solution d'évaluation sans modifier la colonie. |
| `aco/multi.py` | Créer les colonies, les exécuter, appeler la politique tous les `T` tours, échanger les phéromones et comptabiliser les évaluations. |
| `aco/policies.py` | Définir les différentes façons de calculer les poids de partage, derrière une interface commune. |
| `game/coalition_value.py` | Construire les 15 coalitions non vides (pour `k=4`), combiner leurs phéromones, évaluer `v(S)` et appeler le calcul Shapley. |
| `game/shapley.py` | Calculer exactement les valeurs de Shapley, les transformer en poids puis lisser ces poids entre les cycles. |
| `problems/tsp.py` | Fournir à ACO les actions, distances, heuristiques, scores et clés de phéromones du TSP. |
| `problems/knapsack.py` | Fournir la même interface pour le sac à dos 0/1 et calculer son optimum par programmation dynamique. |
| `main.py` | Lancer les variantes avec des graines et un budget définis, éventuellement en parallèle, et enregistrer les résultats. |
| `analyze_results.py` | Regrouper les résultats, calculer les gaps, Wilcoxon-Holm et produire les figures. |
| `run_sensitivity.py` | Faire varier un paramètre à la fois et enregistrer ses effets. |

Les modules `game/` ne dépendent pas des classes concrètes TSP ou Knapsack. Ils reçoivent les
phéromones et une fonction `sampler` ; cette séparation facilite les tests et la réutilisation.

### Contrat entre les parties du projet

- Le moteur de colonie fournit une interface de problème générique et la méthode `sample_one()`.
- Le module `game/` fournit `cycle_weights()`, qui attend un `sampler(tau, rng)` et retourne les
  poids Shapley ainsi que le nombre d'évaluations réellement consommées.
- Le coordinateur `aco/multi.py` fournit ce sampler via `ShapleyPolicy`, appelle le calcul aux
  itérations `T`, puis transmet les poids à `exchange_pheromones()`.
- `main.py` lance les méthodes avec les mêmes graines et budgets ; `analyze_results.py` exploite
  les CSV sans relancer l'optimisation.

En termes de collaboration, `aco/multi.py`, `aco/policies.py` et `main.py` sont la couche
principale d'intégration du membre 3 ; `game/` est le module de théorie des jeux ; `problems/`
contient les interfaces TSP et Knapsack ; les scripts d'analyse et les expériences servent à
valider le comportement de l'ensemble. Les contributions exactes des autres membres doivent
rester identifiées dans le rapport selon la répartition décidée par le groupe.

## 3. Interface commune des problèmes

Les deux problèmes exposent les opérations attendues par `AntColony` :

- `pheromone_shape()` : forme de la matrice ou du vecteur des phéromones ;
- `heuristic()` : information heuristique `eta` ;
- `initial_state(rng)` : état initial ;
- `feasible_actions(state)` : actions encore autorisées ;
- `transition_values(tau, eta, state, actions)` : accès vectorisé aux phéromones et heuristiques des actions ;
- `step(state, action)` : nouvel état après une action ;
- `is_complete(state)` : indique si aucune action admissible ne reste ;
- `pheromone_key(state, action)` : composante de phéromone à renforcer ;
- `score(state)` : qualité de la solution, avec la convention **plus grand = meilleur**.

Cette interface permet au même moteur ACO d'être utilisé sur les deux problèmes sans contenir
de conditions spécifiques au TSP ou au sac à dos.

### 3.1 TSP

- Une action consiste à choisir une ville non encore visitée.
- L'heuristique est `eta(i,j) = 1 / d(i,j)`.
- Les distances TSPLIB `EUC_2D` sont arrondies à l'entier le plus proche selon la convention TSPLIB.
- La phéromone est associée à une arête non orientée `{i,j}` et stockée une seule fois dans le triangle supérieur.
- La dernière arête (dernière ville vers la ville de départ) est ajoutée à la solution terminée afin qu'elle soit également renforcée.
- Le score interne vaut `-longueur` : une tournée plus courte donne donc un score plus élevé.

Les optima connus utilisés pour les gaps sont : Berlin52 = 7542, Eil51 = 426 et St70 = 675.
Les fichiers `.tsp` sont des instances de référence TSPLIB ; les liens de provenance des deux
fichiers ajoutés sont indiqués à la fin du document.

### 3.2 Sac à dos 0/1

- Une action consiste à sélectionner un objet encore disponible qui ne dépasse pas la capacité.
- L'heuristique est `valeur / poids`.
- Chaque objet correspond à une composante du vecteur de phéromones.
- Chaque objet peut être choisi au plus une fois.
- Une action infaisable est refusée par `step()` ; les poids et valeurs d'une instance doivent être positifs et entiers.
- L'optimum est calculé exactement par programmation dynamique.

Les six fichiers fixes sont dans `data/knapsack_instances/` : 50, 100 et 200 objets, chacun en
version `uncorrelated` et `correlated`. Ils ont été créés avec la graine d'instance 7 et incluent
la capacité exacte dans chaque ligne. Charge un fichier avec `--knapsack-file`.

Tu peux aussi générer une instance à la volée avec `--n`, `--kind` et `--instance-seed`. Pour
régénérer les six CSV à partir de la graine 7 :

```bash
python generate_knapsack_instances.py --seed 7
```

## 4. Construction d'une solution par une fourmi

À partir d'un état courant, la fourmi obtient les actions admissibles. Pour chaque action `j`,
la probabilité de transition est proportionnelle à :

\[
\tau_{ij}^{\alpha}\,\eta_{ij}^{\beta}
\]

Puis elle normalise ces valeurs pour obtenir une distribution de probabilité :

\[
p_{ij}=\frac{\tau_{ij}^{\alpha}\eta_{ij}^{\beta}}
{\sum_{l\in J_i}\tau_{il}^{\alpha}\eta_{il}^{\beta}}.
\]

Avec la probabilité `exploration`, la fourmi choisit plutôt une action admissible au hasard.
Cela donne un compromis entre exploration et exploitation.

### Optimisation du calcul

`_construct()` ne demande plus deux fois les actions admissibles à chaque étape. Les classes TSP
et Knapsack calculent les valeurs `tau` et `eta` des actions par indexation NumPy vectorisée.
La normalisation des probabilités est faite en espace logarithmique (softmax) pour éviter les
débordements dus aux puissances. Le sac à dos calcule séparément `is_complete()` sans reconstruire
la liste complète des actions.

## 5. Mise à jour des phéromones : convention MMAS utilisée

Le projet utilise une version **normalisée** de la mise à jour MMAS :

- `tau_max = 1` ;
- `tau_min = p_min * tau_max` ;
- évaporation `tau <- (1-rho) * tau` ;
- dépôt normalisé de `rho` sur chaque composante de la solution déposante ;
- bornage dans `[tau_min, tau_max]`.

La colonie dépose soit la meilleure solution globale (tous les `gb_period` tours), soit la meilleure
solution de l'itération. Cette convention n'est pas la formulation classique où le dépôt est
souvent proportionnel à `1 / longueur`. Il faut la présenter explicitement dans le rapport comme
un **choix de normalisation du modèle implémenté**, et ne pas écrire qu'il s'agit exactement de
la règle classique `1/(rho * L)`.

## 6. Coopération et théorie des jeux

### 6.1 Les colonies comme joueurs

Avec `k=4`, les joueurs sont `C1`, `C2`, `C3` et `C4`. Chaque colonie dispose de sa propre
phéromone `tau_C` et de son profil de paramètres.

### 6.2 Valeur d'une coalition

Il existe :

\[
2^k-1=2^4-1=15
\]

coalitions non vides. Pour une coalition `S`, on normalise d'abord l'échelle des phéromones de
chaque colonie, puis on calcule leur moyenne :

\[
\bar{\tau}^{S}=\frac{1}{|S|}\sum_{c\in S}
\frac{\tau^c}{\max(\tau^c)}.
\]

Une fourmi d'évaluation utilise cette phéromone moyenne. On répète l'évaluation `m_s` fois et
la fonction caractéristique est la qualité moyenne obtenue :

\[
v(S)=\frac{1}{m_s}\sum_{r=1}^{m_s} score_r(S),\qquad v(\varnothing)=0.
\]

Pour le calcul des coalitions, les fourmis utilisent les mêmes paramètres de référence
(`alpha=1`, `beta=2`, `exploration=0`) afin que la comparaison mesure principalement la qualité
des phéromones de la coalition et non des paramètres différents d'une colonie à l'autre.
Les nombres aléatoires communs sont utilisés par défaut pour réduire le bruit des comparaisons.

Les valeurs non vides sont normalisées par min-max dans `[0,1]` avant d'être fournies au calcul
de Shapley. Si toutes les coalitions ont la même valeur, la normalisation renvoie zéro partout.

### 6.3 Valeur de Shapley

La valeur de Shapley de la colonie `i` est sa contribution marginale moyenne dans les ordres
d'arrivée possibles :

\[
\phi_i(v)=\sum_{S\subseteq N\setminus\{i\}}
\frac{|S|!(k-|S|-1)!}{k!}
\left[v(S\cup\{i\})-v(S)\right].
\]

Le calcul est exact. Pour `k=4`, cela représente 32 termes marginaux, ce qui est peu coûteux
par rapport aux évaluations des coalitions.

Les contributions négatives sont ramenées à zéro pour construire les poids. La formule
implémentée est :

\[
\widehat{W}_i=\frac{\max(\phi_i,0)+w_{min}}
{\sum_j(\max(\phi_j,0)+w_{min})}.
\]

`w_min` est ici un terme additif qui évite un poids nul ; **ce n'est pas une borne inférieure
garantie après normalisation**. Les poids frais sont lissés avec les poids du cycle précédent :

\[
W_i^{(t)}=(1-s)W_i^{(t-1)}+s\widehat{W}_i^{(t)},
\]

où `s` est `smoothing`. `s=1` signifie aucun lissage.

### 6.4 Échange de phéromones

On forme d'abord la moyenne pondérée :

\[
\tau^{shared}=\sum_{c'=1}^{k}W_{c'}\tau^{c'}.
\]

Chaque colonie rapproche ensuite sa phéromone de cette moyenne :

\[
\tau^c\leftarrow(1-\mu)\tau^c+\mu\tau^{shared}.
\]

`mu=0` désactive l'effet de l'échange ; `mu=1` remplace la phéromone de chaque colonie par la
même moyenne pondérée. Les bornes MMAS sont réappliquées après l'import de la phéromone.
Toutes les anciennes matrices sont lues avant les mises à jour : l'ordre de parcours des colonies
ne change donc pas le résultat de l'échange.

## 7. Variantes expérimentales

La commande `main.py` peut exécuter les variantes suivantes :

| Nom | Description | Coût d'évaluation de la politique |
|---|---|---:|
| `single` | Une colonie MMAS avec le même nombre de fourmis par itération que les quatre colonies réunies. | 0 |
| `no_exchange` | Quatre colonies qui ne partagent pas leurs phéromones. | 0 |
| `uniform` | Échange avec `W_i = 1/k`. | 0 |
| `random` | Poids aléatoires tirés d'une loi Dirichlet. | 0 |
| `quality` | Poids proportionnels aux scores des meilleures solutions des colonies, après décalage pour obtenir des poids positifs. | 0 |
| `shapley` | Échange avec poids estimés par Shapley ; les évaluations des coalitions sont imputées au budget. | `(2^k-1) * m_s` par cycle |
| `shapley_free` | Même calcul Shapley, mais les évaluations de coalition ne sont pas imputées au budget. | 0 imputé, mais coût réel conservé dans les CSV |

Les contrôles `random` et `quality` répondent à deux objections possibles :

1. Est-ce que n'importe quels poids non uniformes pourraient produire le même effet ? La variante
   `random` répond à cette question avec des poids Dirichlet.
2. Est-ce que le simple fait de privilégier la colonie ayant le meilleur score suffit ? La variante
   `quality` répond à cette question sans évaluer les coalitions.

La variante `shapley_free` sépare l'effet des informations de Shapley de l'effet de leur coût.
Elle n'est **pas** une comparaison à budget de calcul égal : ses évaluations supplémentaires
sont comptabilisées comme coût réel, mais ne réduisent volontairement pas le budget de recherche.

### Comptage du budget

Avec `k=4`, `n_ants=10`, `T=10` et `m_s=5` :

- une itération multi-colonies coûte `4 * 10 = 40` évaluations de recherche ;
- un cycle Shapley coûte `15 * 5 = 75` évaluations de coalition ;
- dix itérations suivies d'un cycle Shapley représentent `400 + 75 = 475` évaluations imputées.

Dans les CSV de cycles :

- `search_evaluations` = évaluations des fourmis de recherche ;
- `estimation_evaluations` = évaluations réellement réalisées pour les coalitions ;
- `budget_overhead` = partie des évaluations d'estimation retirée du budget ;
- `evaluations` = `search_evaluations + budget_overhead`.

Pour `shapley_free`, `estimation_evaluations` est positif et `budget_overhead` reste nul.

## 8. Profils des colonies

Deux ensembles de profils sont proposés :

- `standard` : les profils de référence du projet ;
- `moderate` : profils moins éloignés les uns des autres pour contrôler l'effet d'une colonie trop
  exploratrice ou insuffisamment performante.

Dans le profil `standard`, C3 a un `beta` plus faible, un `rho` plus faible et une probabilité
d'exploration plus élevée que C1/C2. Il est donc plausible que son comportement soit différent,
mais il faut le confirmer par des expériences répétées, pas seulement par une graine.

Les observations préliminaires communiquées par le membre responsable (C3 parfois nettement moins
bonne et recevant un poids Shapley proche de `w_min`) doivent être présentées comme une piste
expérimentale à confirmer. Il faut comparer `standard` et `moderate` sur les mêmes instances,
graine par graine, avant de conclure que C3 dilue ou améliore la coopération.

Exemple avec les profils moins extrêmes :

```bash
python main.py --problem tsp --file data/berlin52.tsp --profile-set moderate --budget 10000 --runs 30 --workers 4 --save
```

## 9. Mesurer les performances locales

Pour mesurer le temps moyen de construction d'une solution sur le processeur local, lancer :

```bash
python benchmark_knapsack.py --sizes 50,100,200 --repetitions 500
```

Un micro-benchmark exécuté pendant la préparation de cette version (environnement Linux,
Python 3.13) a donné environ 1.24 / 3.87 / 14.07 ms par solution pour l'ancienne version et
0.93 / 1.89 / 4.21 ms après vectorisation, respectivement pour 50 / 100 / 200 objets. Ce résultat
est indicatif et ne prédit pas exactement les temps sur Windows ; le script permet de mesurer
les performances sur l'ordinateur utilisé pour les expériences.

## 10. Installation et tests

Depuis la racine du projet :

```bash
python -m venv .venv
```

Sous Windows PowerShell :

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-analysis.txt
```

Lancer les tests :

```bash
python -m pytest tests/ -v
```

Les tests couvrent les problèmes, les colonies, les politiques, Shapley, le partage, l'analyse,
les tests statistiques et la sauvegarde/reprise des résultats.

## 11. Lancer les expériences

### 11.1 TSP

Exécuter chaque instance dans le même dossier de résultats. Les noms des fichiers contiennent
le nom de l'instance, la variante et la graine, donc les ensembles restent séparés.

```bash
python main.py --problem tsp --file data/berlin52.tsp --budget 10000 --runs 30 --seed-start 0 --workers 4 --save --results-dir results
python main.py --problem tsp --file data/eil51.tsp --budget 10000 --runs 30 --seed-start 0 --workers 4 --save --results-dir results
python main.py --problem tsp --file data/st70.tsp --budget 10000 --runs 30 --seed-start 0 --workers 4 --save --results-dir results
```

### 11.2 Sac à dos

Exemples pour charger les tailles 50, 100 et 200, corrélées et non corrélées :

```bash
python main.py --problem knapsack --knapsack-file data/knapsack_instances/knap_uncorrelated_n50_seed7.csv --budget 10000 --runs 30 --workers 4 --save --results-dir results
python main.py --problem knapsack --knapsack-file data/knapsack_instances/knap_uncorrelated_n100_seed7.csv --budget 10000 --runs 30 --workers 4 --save --results-dir results
python main.py --problem knapsack --knapsack-file data/knapsack_instances/knap_uncorrelated_n200_seed7.csv --budget 10000 --runs 30 --workers 4 --save --results-dir results
python main.py --problem knapsack --knapsack-file data/knapsack_instances/knap_correlated_n50_seed7.csv --budget 10000 --runs 30 --workers 4 --save --results-dir results
python main.py --problem knapsack --knapsack-file data/knapsack_instances/knap_correlated_n100_seed7.csv --budget 10000 --runs 30 --workers 4 --save --results-dir results
python main.py --problem knapsack --knapsack-file data/knapsack_instances/knap_correlated_n200_seed7.csv --budget 10000 --runs 30 --workers 4 --save --results-dir results
```

Tu peux aussi générer des instances différentes à la volée avec `--n`, `--kind` et
`--instance-seed`. Dans tous les cas, garde la même instance et les mêmes paramètres pour
comparer les variantes ; `--seed-start` fixe les graines de l'algorithme et doit être identique
pour chaque variante afin de conserver la comparaison appariée.

### 11.3 Exécutions parallèles

`--workers` lance les tâches dans plusieurs processus, y compris sous Windows. Commencer avec
`--workers 2` ou `--workers 4`, puis comparer le temps observé. Éviter d'utiliser plus de processus
que les cœurs disponibles, car chaque processus possède ses propres données et calculs.

### 11.4 Compléter une série

Pour lancer les graines 0 à 2, puis les graines 3 à 29 :

```bash
python main.py ... --runs 3 --seed-start 0 --save
python main.py ... --runs 27 --seed-start 3 --save
```

Les fichiers `runs_<instance>_<variante>.csv` sont fusionnés par couple `(variante, graine)` ;
une graine relancée remplace son ancienne ligne au lieu de créer un doublon. Pour comparer deux
configurations différentes (par exemple `standard` et `moderate`), utilise deux dossiers de
résultats séparés afin de ne pas écraser les mêmes noms de fichiers.

## 12. Analyse des résultats

Après avoir généré les CSV des expériences, lancer :

```bash
python analyze_results.py --results-dir results --wilcoxon --figures --gap-target 2
```

Le script utilise l'optimum propre à chaque instance :

- TSP : il utilise `KNOWN_OPTIMA` pour Berlin52, Eil51 et St70 ;
- Knapsack : il lit l'optimum exact enregistré dans les fichiers `runs_*.csv` par `main.py`.

Il ne faut donc pas utiliser un optimum global pour un dossier contenant plusieurs instances.

### Fichiers produits

| Fichier | Contenu |
|---|---|
| `summary_experiments.csv` | Nombre de runs, moyenne, écart-type d'échantillon, médiane, meilleur/pire résultat, optimum, gaps et nombre de runs atteignant le gap cible. |
| `evaluations_to_gap_target.csv` | Pour chaque graine, nombre d'évaluations nécessaire pour atteindre le gap cible (2 % par défaut). |
| `wilcoxon_tests.csv` | Comparaisons appariées Shapley contre les variantes de contrôle, médianes, différence médiane, direction, p-value brute et p-value corrigée Holm. |
| `convergence_<instance>.csv` | Valeurs moyennes et écarts-types des courbes de convergence. |
| `shapley_weights_<instance>.csv` | Moyenne et écart-type de chaque poids Shapley `W_C1...W_C4` selon les cycles. |
| `pheromone_diversity_<instance>.csv` | Diversité moyenne et écart-type par variante et itération. |
| `fig_convergence_<instance>.png` | Courbes moyennes avec bande ± écart-type. |
| `fig_boxplot_<instance>.png` | Distribution des valeurs finales pour chaque variante. |
| `fig_weights_<instance>.png` | Évolution des poids Shapley `W(t)` avec bande d'écart-type. |
| `fig_diversity_<instance>.png` | Évolution de la diversité des phéromones avec bande d'écart-type. |

### Wilcoxon et correction de Holm

Le test de Wilcoxon est effectué sur les graines communes entre Shapley et chaque variante de
contrôle. Une différence est transformée en perte à minimiser : longueur pour le TSP, opposé de
la valeur pour Knapsack. Une différence médiane négative signifie donc que Shapley est meilleur.
Les trois comparaisons (et toutes les instances analysées dans le même lancement) sont corrigées
avec Holm-Bonferroni afin de contrôler le risque d'erreur familial.

Un résultat statistiquement significatif ne suffit pas seul : il faut également observer la taille
de l'effet, le gap moyen, les distributions et le temps de calcul. Avec moins de 30 graines, le
rapport doit signaler que la puissance statistique est limitée.

### Pourquoi privilégier le gap et le temps vers un gap cible ?

Sur Berlin52 et un budget limité, il est possible que peu ou aucune exécution n'atteigne exactement
l'optimum. Le taux de succès serait alors presque nul pour toutes les variantes et ne permettrait
pas de les distinguer. Le gap moyen mesure la proximité à l'optimum ; `evaluations_to_gap_target`
mesure combien d'évaluations sont nécessaires pour atteindre un gap inférieur ou égal à 2 %.
Si le gap n'est jamais atteint, la case reste vide et `target_reached=0`.

## 13. Étude de sensibilité

Le script `run_sensitivity.py` fait varier un seul facteur à la fois. Les autres paramètres restent
fixés à leur valeur de référence. Les facteurs étudiés sont :

- `mu` : intensité du partage ;
- `T` : fréquence des cycles de coopération ;
- `m_s` : nombre de fourmis d'évaluation par coalition ;
- `smoothing` : lissage temporel des poids ;
- `w_min` : terme additif utilisé lors de la conversion des valeurs de Shapley en poids.

Exemple de test rapide :

```bash
python run_sensitivity.py --problem tsp --file data/berlin52.tsp --budget 10000 --runs 5 --workers 2
```

Pour une étude finale plus stable, utiliser 30 graines et conserver les mêmes instances. Les
fichiers produits sont `sensitivity_runs.csv` et `sensitivity_summary.csv`.

## 14. Points à interpréter avec prudence

1. **Shapley à coût comptabilisé** est la comparaison principale à budget total d'évaluations égal.
2. **Shapley sans surcoût** est un contrôle informatif ; ses évaluations de coalition coûtent du
   temps même si elles ne sont pas déduites du budget.
3. **Le contrôle `quality`** utilise les meilleures solutions courantes, pas une valeur de Shapley.
   Ses poids sont calculés à partir des scores après décalage du minimum, car un score TSP est négatif.
4. **La diversité** est calculée uniquement sur les arêtes utiles du TSP (triangle supérieur hors
   diagonale). Elle n'est donc comparable qu'entre expériences utilisant cette même définition.
5. **Les anciens CSV Shapley** produits avant la correction du point de convergence ne doivent pas
   être mélangés aux nouvelles expériences. Il faut relancer les expériences avec la version
   actuelle ; le script d'analyse n'essaie volontairement plus de « réparer » les anciens fichiers.
6. **Les profils C3** doivent faire l'objet d'une analyse dédiée. Une amélioration de Shapley peut
   être due en partie au fait qu'il réduit l'influence d'une colonie faible ; il faut également
   tester les profils `moderate` pour vérifier que le résultat ne dépend pas d'un profil trop extrême.

## 15. Dépendances

- Exécution : NumPy.
- Tests : pytest.
- Analyse statistique : SciPy.
- Figures : Matplotlib.

Installation des dépendances d'analyse :

```bash
python -m pip install -r requirements-analysis.txt
```

## 16. Sources des instances TSPLIB ajoutées

- `eil51.tsp` : [mastqe/tsplib — eil51.tsp](https://github.com/mastqe/tsplib/blob/master/eil51.tsp)
- `st70.tsp` : [pdrozdowski/TSPLib.Net — st70.tsp](https://github.com/pdrozdowski/TSPLib.Net/blob/master/TSPLIB95/tsp/st70.tsp)

Les fichiers suivent `NODE_COORD_SECTION` et utilisent `EDGE_WEIGHT_TYPE: EUC_2D`. Le lecteur
local contrôle que le nombre de coordonnées correspond à `DIMENSION`.
