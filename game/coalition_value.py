"""Définition de la fonction caractéristique v(S) pour le jeu entre colonies (rôle Membre 2).

Définition retenue
------------------
Pour une coalition S de colonies :
1. on calcule la phéromone moyenne des colonies de S (chaque colonie est d'abord remise
   à la même échelle, voir plus bas) ;
2. on construit m_s fourmis « d'évaluation » avec cette phéromone ;
3. v(S) = qualité moyenne de ces m_s solutions (score élevé = meilleur) ;
4. on normalise les 2**k - 1 valeurs entre 0 et 1 (game.shapley.normalize_values).

Quatre choix qui rendent cette définition fiable
------------------------------------------------
* Mêmes paramètres de construction pour toutes les coalitions (alpha, beta, q0...).
* Remise à l'échelle des phéromones avant la moyenne (scale="max").
* Mêmes nombres aléatoires pour toutes les coalitions d'un cycle (common_random_numbers=True).
* Budget : un cycle coûte (2**k - 1) * m_s évaluations (75 pour k = 4 et m_s = 5). Le nombre
  est retourné dans CoalitionValues.n_evaluations et doit être retiré du budget total.

Ce que le Membre 3 doit fournir : un « sampler »
------------------------------------------------
    def sampler(pheromone: np.ndarray, rng: np.random.Generator) -> float:
        '''Construit UNE fourmi avec cette phéromone (paramètres de référence) et retourne
        son score. Score élevé = meilleur (TSP : moins la longueur ; sac à dos : valeur).'''

Usage typique, une fois par cycle de coopération
------------------------------------------------
    weighter = ShapleyWeighter(k=4, w_min=0.05, smoothing=0.5)   # créé une seule fois
    poids, n_eval = cycle_weights(weighter, [c.tau for c in colonies], sampler,
                                  m_s=5, seed=graine_du_cycle, step=iteration)
    budget_restant -= n_eval
"""
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

try:
    from game.shapley import ShapleyWeighter, coalition_masks, members, normalize_values
except ImportError:  # exécution directe depuis le dossier game/
    from shapley import ShapleyWeighter, coalition_masks, members, normalize_values

Sampler = Callable[[np.ndarray, np.random.Generator], float]


class CoalitionValues(NamedTuple):
    raw: Dict[int, float]         # qualité moyenne brute de chaque coalition (masque -> score)
    normalized: Dict[int, float]  # v(S) normalisée entre 0 et 1, à donner à ShapleyWeighter.update
    n_evaluations: int            # nombre d'évaluations consommées par ce cycle


def evaluations_per_cycle(k: int, m_s: int) -> int:
    """Coût d'un cycle : (2**k - 1) coalitions, m_s fourmis chacune."""
    return ((1 << k) - 1) * m_s


def scale_pheromone(tau: np.ndarray, scale: Optional[str] = "max") -> np.ndarray:
    """Remet une phéromone à une échelle commune. scale="max" : division par le maximum ;
    None : rien."""
    tau = np.asarray(tau, dtype=float)
    if scale is None:
        return tau
    if scale != "max":
        raise ValueError('scale doit valoir "max" ou None')
    top = tau.max()
    return tau / top if top > 0 else tau


def mean_pheromone(pheromones: Sequence[np.ndarray], mask: int,
                   scale: Optional[str] = "max") -> np.ndarray:
    """Phéromone moyenne des colonies de la coalition `mask` (après remise à l'échelle
    de chacune)."""
    k = len(pheromones)
    chosen = members(mask, k)
    if not chosen:
        raise ValueError("la coalition vide n'a pas de phéromone")
    return np.mean([scale_pheromone(pheromones[i], scale) for i in chosen], axis=0)


def coalition_values(
    pheromones: Sequence[np.ndarray],
    sampler: Sampler,
    m_s: int = 5,
    seed: int = 0,
    scale: Optional[str] = "max",
    common_random_numbers: bool = True,
) -> CoalitionValues:
    """Calcule v(S) pour les 2**k - 1 coalitions de k colonies (voir la définition en tête
    de fichier)."""
    k = len(pheromones)
    if k < 1:
        raise ValueError("il faut au moins une colonie")
    if m_s < 1:
        raise ValueError("m_s doit valoir au moins 1")
    shape = np.shape(pheromones[0])
    if any(np.shape(p) != shape for p in pheromones):
        raise ValueError("toutes les phéromones doivent avoir la même forme")
    raw = {}  # type: Dict[int, float]
    for mask in coalition_masks(k):
        tau = mean_pheromone(pheromones, mask, scale)
        rng = np.random.default_rng(seed) if common_random_numbers \
            else np.random.default_rng([seed, mask])
        scores = [float(sampler(tau, rng)) for _ in range(m_s)]
        raw[mask] = float(np.mean(scores))
    return CoalitionValues(raw, normalize_values(raw, k), evaluations_per_cycle(k, m_s))


def cycle_weights(
    weighter: ShapleyWeighter,
    pheromones: Sequence[np.ndarray],
    sampler: Sampler,
    m_s: int = 5,
    seed: int = 0,
    step: Optional[int] = None,
    scale: Optional[str] = "max",
    common_random_numbers: bool = True,
) -> Tuple[List[float], int]:
    """Un cycle complet : v(S) -> valeurs de Shapley -> poids lissés.
    Retourne (poids, n_evaluations)."""
    if len(pheromones) != weighter.k:
        raise ValueError("le nombre de phéromones (%d) doit valoir k = %d"
                         % (len(pheromones), weighter.k))
    cv = coalition_values(pheromones, sampler, m_s, seed, scale, common_random_numbers)
    return weighter.update(cv.normalized, step=step), cv.n_evaluations
