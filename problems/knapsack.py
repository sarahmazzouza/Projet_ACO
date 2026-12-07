"""problems/knapsack.py : sac à dos 0/1 (instances générées avec une graine fixe).

Implémente l'interface de problème de aco/colony.py :
  - état  = (objets_pris: frozenset, poids_total: int, valeur_totale: int)
  - action = indice d'un objet pas encore pris et qui rentre dans la capacité
  - clé de phéromone = l'indice de l'objet (vecteur de phéromones de forme (n,))
  - heuristique = valeur / poids
  - score = valeur totale (plus élevé = meilleur)

L'optimum exact est calculé par programmation dynamique (poids entiers), ce qui donne le
taux de succès et l'écart à l'optimum dans la partie E.
"""
import csv
import os

import numpy as np


class Knapsack:
    def __init__(self, n=50, seed=0, kind="uncorrelated", capacity_ratio=0.4,
                 weights=None, values=None, capacity=None, name=None):
        """Crée une instance 0/1 reproductible ou valide des données fournies.

        kind : "uncorrelated" (valeurs indépendantes des poids) ou "correlated"
        (valeur = poids + 10). `weights` et `values` permettent d'injecter une instance
        externe ; ils doivent être fournis ensemble. `capacity` conserve une capacité exacte.
        """
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
            raise ValueError("n doit être un entier strictement positif")
        if kind not in ("uncorrelated", "correlated"):
            raise ValueError('kind doit valoir "uncorrelated" ou "correlated"')
        if not np.isfinite(capacity_ratio) or not 0.0 < capacity_ratio <= 1.0:
            raise ValueError("capacity_ratio doit être dans ]0, 1]")
        if (weights is None) != (values is None):
            raise ValueError("weights et values doivent être fournis ensemble")

        rng = np.random.default_rng(seed)
        self.n = int(n)
        if weights is None:
            self.w = rng.integers(5, 41, self.n).astype(np.int64)
            if kind == "correlated":
                self.v = self.w + 10
            else:
                self.v = rng.integers(10, 61, self.n).astype(np.int64)
            self.cap = int(self.w.sum() * capacity_ratio) if capacity is None else capacity
        else:
            raw_w = np.asarray(weights)
            raw_v = np.asarray(values)
            if raw_w.ndim != 1 or raw_v.ndim != 1 or len(raw_w) != len(raw_v):
                raise ValueError("weights et values doivent être deux vecteurs de même longueur")
            if len(raw_w) != self.n:
                raise ValueError("la longueur des données doit être égale à n")
            if not np.isfinite(raw_w.astype(float)).all() or not np.isfinite(raw_v.astype(float)).all():
                raise ValueError("les poids et valeurs doivent être finis")
            if (raw_w <= 0).any() or (raw_v <= 0).any():
                raise ValueError("les poids et valeurs doivent être strictement positifs")
            if not np.all(raw_w == np.floor(raw_w)) or not np.all(raw_v == np.floor(raw_v)):
                raise ValueError("les poids et valeurs doivent être entiers pour la programmation dynamique")
            self.w = raw_w.astype(np.int64)
            self.v = raw_v.astype(np.int64)
            self.cap = int(self.w.sum() * capacity_ratio) if capacity is None else capacity
        if not isinstance(self.cap, (int, np.integer)) or isinstance(self.cap, bool):
            raise ValueError("capacity doit être un entier")
        self.cap = int(self.cap)
        if self.cap < 1:
            raise ValueError("la capacité calculée doit être au moins égale à 1")
        if self.cap < int(self.w.min()):
            raise ValueError("aucun objet ne peut entrer dans la capacité calculée")
        if self.cap > int(self.w.sum()):
            raise ValueError("capacity ne peut pas dépasser le poids total des objets")
        self.kind = kind
        self.name = name or "knap_%s_%d_s%d" % (kind, self.n, seed)
        self._optimum = None


    @classmethod
    def from_file(cls, path):
        """Charge une instance CSV avec colonnes item, weight, value, capacity, kind.

        La colonne capacity doit être constante sur toutes les lignes. Les CSV fournis dans
        data/knapsack_instances sont reproductibles et conservent exactement cette capacité.
        """
        required = {"item", "weight", "value", "capacity", "kind"}
        with open(path, "r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError("CSV Knapsack : colonnes requises %s" % sorted(required))
            rows = list(reader)
        if not rows:
            raise ValueError("le fichier Knapsack est vide : %s" % path)
        try:
            weights = [int(row["weight"]) for row in rows]
            values = [int(row["value"]) for row in rows]
            capacities = {int(row["capacity"]) for row in rows}
            kinds = {row["kind"].strip() for row in rows}
        except (TypeError, ValueError) as exc:
            raise ValueError("données numériques invalides dans %s" % path) from exc
        if len(capacities) != 1 or len(kinds) != 1:
            raise ValueError("capacity et kind doivent être constants dans le CSV")
        kind = next(iter(kinds))
        if kind not in ("uncorrelated", "correlated"):
            raise ValueError("kind inconnu dans le CSV : %s" % kind)
        items = [int(row["item"]) for row in rows]
        if items != list(range(len(rows))):
            raise ValueError("les indices item doivent être 0, 1, ..., n-1")
        basename = os.path.splitext(os.path.basename(path))[0]
        return cls(
            n=len(rows), seed=0, kind=kind, weights=weights, values=values,
            capacity=next(iter(capacities)), name=basename,
        )

    # ----- interface de problème
    def pheromone_shape(self):
        return (self.n,)

    def heuristic(self):
        return self.v / self.w

    def initial_state(self, rng):
        return (frozenset(), 0, 0)

    def feasible_actions(self, state):
        taken, weight, _ = state
        remaining = self.w <= (self.cap - weight)
        if taken:
            remaining[np.fromiter(taken, dtype=np.int64)] = False
        return np.flatnonzero(remaining)

    def transition_values(self, tau, eta, state, actions):
        """Accès vectorisé aux composantes tau_i et eta_i des objets admissibles."""
        actions = np.asarray(actions, dtype=np.int64)
        return tau[actions], eta[actions]

    def step(self, state, action):
        taken, weight, value = state
        if not isinstance(action, (int, np.integer)) or isinstance(action, bool):
            raise ValueError("action doit être un indice d'objet entier")
        action = int(action)
        if not 0 <= action < self.n:
            raise ValueError("indice d'objet hors limites")
        if action in taken:
            raise ValueError("cet objet a déjà été sélectionné")
        if weight + int(self.w[action]) > self.cap:
            raise ValueError("action infaisable : la capacité serait dépassée")
        return (taken | {action}, weight + int(self.w[action]), value + int(self.v[action]))

    def is_complete(self, state):
        """Teste directement s'il reste un objet admissible sans construire la liste.

        La construction des fourmis utilise désormais feasible_actions() une seule fois
        par étape ; cette méthode reste O(n) lorsqu'elle est appelée par les tests ou
        par un autre client de l'interface.
        """
        taken, weight, _ = state
        if len(taken) >= self.n or weight >= self.cap:
            return True
        possible = self.w <= (self.cap - weight)
        if taken:
            possible[np.fromiter(taken, dtype=np.int64)] = False
        return not bool(np.any(possible))

    def pheromone_key(self, state, action):
        return int(action)

    def score(self, state):
        return float(state[2])

    # ----- optimum exact (programmation dynamique)
    @property
    def optimum(self):
        """Valeur optimale par programmation dynamique, O(n * capacité)."""
        if self._optimum is None:
            best = np.zeros(self.cap + 1, dtype=np.int64)
            for w, v in zip(self.w, self.v):
                w = int(w)
                if w <= self.cap:
                    best[w:] = np.maximum(best[w:], best[:self.cap + 1 - w] + int(v))
            self._optimum = int(best[self.cap])
        return self._optimum

    def gap(self, value):
        """Écart relatif (%) à l'optimum (positif = en dessous de l'optimum)."""
        return 100.0 * (self.optimum - value) / self.optimum
