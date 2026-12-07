# Instances Knapsack fournies

Six instances 0/1 sont fournies :

| Fichier | Nombre d'objets | Type | Graine de génération |
|---|---:|---|---:|
| `knap_uncorrelated_n50_seed7.csv` | 50 | Non corrélé | 7 |
| `knap_uncorrelated_n100_seed7.csv` | 100 | Non corrélé | 7 |
| `knap_uncorrelated_n200_seed7.csv` | 200 | Non corrélé | 7 |
| `knap_correlated_n50_seed7.csv` | 50 | Corrélé (`value = weight + 10`) | 7 |
| `knap_correlated_n100_seed7.csv` | 100 | Corrélé (`value = weight + 10`) | 7 |
| `knap_correlated_n200_seed7.csv` | 200 | Corrélé (`value = weight + 10`) | 7 |

Chaque CSV contient `item`, `weight`, `value`, `capacity`, `kind` et `instance_seed`.
La capacité est répétée sur chaque ligne pour que le fichier contienne toutes les données
nécessaires à sa lecture. L'optimum exact est calculé par programmation dynamique au chargement.

Exemple :

```bash
python main.py --problem knapsack --knapsack-file data/knapsack_instances/knap_correlated_n100_seed7.csv --budget 10000 --runs 30 --workers 4 --save
```

Pour régénérer les fichiers :

```bash
python generate_knapsack_instances.py --seed 7
```
