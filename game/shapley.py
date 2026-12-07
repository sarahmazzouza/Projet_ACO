"""Composant « théorie des jeux » : valeur de Shapley exacte pour k colonies (rôle Membre 2).

Ce module ne dépend ni de l'ACO ni de NumPy : il reçoit les valeurs de coalition v(S)
et retourne les valeurs de Shapley et les poids de partage des phéromones.

Conventions (à garder identiques pour tout le groupe)
-----------------------------------------------------
* Les joueurs sont numérotés 0 .. k-1 et s'appellent C1 .. Ck dans les affichages.
* Une coalition est un entier « masque de bits » : le bit i vaut 1 si le joueur i en
  fait partie. Exemple avec k = 4 : 0b0101 = 5 = {C1, C3}. Les 15 coalitions non
  vides sont 1 .. 15.
* v(S) : un score plus élevé signifie une meilleure coalition, et v(vide) = 0.
  Les valeurs brutes sont normalisées entre 0 et 1 avec normalize_values().
* Format des valeurs de coalition : un dictionnaire {masque: valeur} avec les 2**k - 1
  masques non vides, ou une liste de longueur 2**k indexée par le masque (case 0 =
  coalition vide = 0).

Usage typique (côté coordinateur, Membre 3)
-------------------------------------------
    weighter = ShapleyWeighter(k=4, w_min=0.05, smoothing=0.5)
    ...
    v = normalize_values({mask: qualite_moyenne(mask) for mask in coalition_masks(4)}, 4)
    poids = weighter.update(v, step=iteration)   # liste de 4 poids, somme = 1
    weighter.save_csv("results/shapley_historique.csv")
"""
import csv
import os
from math import factorial, isfinite
from typing import Dict, List, Optional, Sequence, Tuple, Union

Values = Union[Dict[int, float], Sequence[float]]


# ---------------------------------------------------------------------------
# Joueurs et coalitions
# ---------------------------------------------------------------------------
def player_name(i: int) -> str:
    """Nom affiché du joueur i (0 -> « C1 »)."""
    return "C%d" % (i + 1)


def coalition_masks(k: int) -> List[int]:
    """Les 2**k - 1 coalitions non vides, sous forme de masques (1 .. 2**k - 1)."""
    return list(range(1, 1 << k))


def members(mask: int, k: int) -> Tuple[int, ...]:
    """Indices des joueurs de la coalition `mask`."""
    return tuple(i for i in range(k) if (mask >> i) & 1)


def mask_of(players: Sequence[int]) -> int:
    """Masque de la coalition formée par les joueurs donnés."""
    mask = 0
    for i in players:
        mask |= 1 << i
    return mask


def coalition_label(mask: int, k: int) -> str:
    """Texte lisible, par exemple 5 -> « C1+C3 »."""
    return "+".join(player_name(i) for i in members(mask, k))


# ---------------------------------------------------------------------------
# Valeurs de coalition
# ---------------------------------------------------------------------------
def _as_table(v: Values, k: int) -> List[float]:
    """Convertit les valeurs de coalition en liste indexée par le masque, en les vérifiant."""
    size = 1 << k
    if isinstance(v, dict):
        missing = [m for m in range(1, size) if m not in v]
        if missing:
            labels = ", ".join(coalition_label(m, k) for m in missing[:5])
            raise ValueError("valeurs de coalition manquantes : %s" % labels)
        table = [float(v.get(0, 0.0))] + [float(v[m]) for m in range(1, size)]
    else:
        if len(v) != size:
            raise ValueError("il faut %d valeurs (indexées par le masque), reçu %d" % (size, len(v)))
        table = [float(x) for x in v]
    if table[0] != 0.0:
        raise ValueError("v(coalition vide) doit valoir 0")
    if any(not isfinite(value) for value in table):
        raise ValueError("toutes les valeurs de coalition doivent être finies")
    return table


def normalize_values(v: Values, k: int, eps: float = 1e-12) -> Dict[int, float]:
    """Normalisation min-max des coalitions non vides vers [0, 1] (score élevé = meilleur).

    Si toutes les coalitions ont la même valeur, tout vaut 0 : aucune colonie n'apporte
    rien de plus qu'une autre, et les poids deviennent uniformes.
    """
    table = _as_table(v, k)
    values = table[1:]
    low, high = min(values), max(values)
    scale = (high - low) if high > low else 0.0
    return {m: ((table[m] - low) / (scale + eps) if scale > 0 else 0.0)
            for m in range(1, 1 << k)}


# ---------------------------------------------------------------------------
# Valeur de Shapley et poids
# ---------------------------------------------------------------------------
def shapley_values(v: Values, k: int) -> List[float]:
    """Valeur de Shapley exacte de chaque joueur.

    phi_i = somme sur S sans i de |S|! (k-|S|-1)! / k! * [ v(S + i) - v(S) ]
    Coût : k * 2**(k-1) termes (32 pour k = 4).
    """
    if k < 1:
        raise ValueError("k doit valoir au moins 1")
    table = _as_table(v, k)
    fact = [factorial(i) for i in range(k + 1)]
    phi = [0.0] * k
    for i in range(k):
        bit = 1 << i
        for s in range(1 << k):
            if s & bit:
                continue
            size = bin(s).count("1")
            coef = fact[size] * fact[k - size - 1] / fact[k]
            phi[i] += coef * (table[s | bit] - table[s])
    return phi


def weights_from_shapley(phi: Sequence[float], w_min: float = 0.05) -> List[float]:
    """Transforme les valeurs de Shapley en poids de partage normalisés.

    Formule conservée pour compatibilité avec les expériences existantes :
        w_i = (max(phi_i, 0) + w_min) / somme_j(max(phi_j, 0) + w_min)

    `w_min` est un petit terme additif qui évite un poids nul ; ce n'est PAS une borne
    inférieure garantie après normalisation. Les contributions négatives sont ramenées à 0.
    Si toutes les contributions sont nulles et w_min=0, les poids deviennent uniformes.
    """
    values = [float(p) for p in phi]
    if not values:
        raise ValueError("phi doit contenir au moins un joueur")
    if any(not isfinite(p) for p in values):
        raise ValueError("les valeurs de Shapley doivent être finies")
    if not isfinite(w_min) or w_min < 0:
        raise ValueError("w_min doit être fini et positif ou nul")
    raw = [max(p, 0.0) + w_min for p in values]
    total = sum(raw)
    if total <= 0:
        return [1.0 / len(raw)] * len(raw)
    return [r / total for r in raw]


class ShapleyWeighter:
    """Calcule les poids à chaque cycle de coopération, les lisse dans le temps et garde
    l'historique.

    smoothing = 1 : pas de lissage (poids du cycle courant) ; smoothing proche de 0 : poids
    très stables. Les valeurs estimées étant bruitées, un lissage de 0,3 à 0,7 est un bon
    point de départ (à ajuster dans l'étude de sensibilité).
    """

    def __init__(self, k: int = 4, w_min: float = 0.05, smoothing: float = 0.5) -> None:
        if not isinstance(k, int) or k < 1:
            raise ValueError("k doit être un entier supérieur ou égal à 1")
        if not 0.0 < smoothing <= 1.0:
            raise ValueError("smoothing doit être dans ]0, 1]")
        if not 0.0 <= w_min or not isfinite(w_min):
            raise ValueError("w_min doit être fini et positif ou nul")
        self.k = k
        self.w_min = w_min
        self.smoothing = smoothing
        self.weights = [1.0 / k] * k       # poids lissés courants
        self.last_phi = [0.0] * k          # dernières valeurs de Shapley
        self.history = []                  # une ligne par appel à update()
        self._first = True

    def update(self, v: Values, step: Optional[int] = None) -> List[float]:
        """Reçoit les valeurs de coalition du cycle et retourne les poids lissés (somme = 1)."""
        table = _as_table(v, self.k)
        phi = shapley_values(table, self.k)
        fresh = weights_from_shapley(phi, self.w_min)
        if self._first:
            self.weights = fresh
            self._first = False
        else:
            a = self.smoothing
            self.weights = [(1 - a) * old + a * new for old, new in zip(self.weights, fresh)]
        self.last_phi = phi
        row = {"step": len(self.history) if step is None else step,
               "v_grande_coalition": table[-1]}
        for i in range(self.k):
            row["phi_%s" % player_name(i)] = phi[i]
        for i in range(self.k):
            row["poids_%s" % player_name(i)] = self.weights[i]
        self.history.append(row)
        return list(self.weights)

    def save_csv(self, path: str) -> None:
        """Écrit l'historique (valeurs de Shapley et poids à chaque calcul) pour la partie F."""
        if not self.history:
            raise ValueError("historique vide : appelez update() d'abord")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
            writer.writeheader()
            writer.writerows(self.history)
