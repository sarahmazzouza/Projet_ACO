"""game/free_value.py : fonction caractéristique v(S) « gratuite » (version 2).

Idée : au lieu de dépenser des évaluations pour mesurer des coalitions fictives, on réutilise
les solutions que les colonies ont DÉJÀ trouvées pendant la dernière fenêtre de T itérations.

Pour une coalition S :
    q(S) = meilleur score de fenêtre parmi les colonies de S, mis à l'échelle [0, 1]
           entre la pire et la meilleure colonie ;
    D(S) = distance moyenne de Jaccard entre les meilleures solutions de fenêtre des colonies
           de S (0 pour une colonie seule) : mesure la complémentarité structurelle ;
    v(S) = q(S) + lam * D(S).

Une colonie reçoit une valeur de Shapley élevée si elle apporte une bonne solution (q) ou une
solution bonne ET différente de celle des autres (D). Coût en évaluations : 0.
"""
from typing import Dict, List, Sequence

import numpy as np

from game.shapley import coalition_masks, members, normalize_values


def jaccard_distance(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / len(a | b)


def free_coalition_values(scores: Sequence[float], keysets: Sequence[set],
                          lam: float = 0.5) -> Dict[int, float]:
    """v(S) pour les 2**k - 1 coalitions, à partir des meilleurs scores/ensembles de clés de
    fenêtre de chaque colonie. Retourne un dict masque -> valeur normalisée dans [0, 1]."""
    k = len(scores)
    if len(keysets) != k:
        raise ValueError("un ensemble de clés par colonie est attendu")
    s = np.asarray(scores, dtype=float)
    if not np.isfinite(s).all():
        raise ValueError("scores de fenêtre non finis")
    lo, hi = float(s.min()), float(s.max())
    unit = (s - lo) / (hi - lo) if hi > lo else np.zeros(k)
    dist = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            dist[i, j] = dist[j, i] = jaccard_distance(keysets[i], keysets[j])
    raw = {}
    for mask in coalition_masks(k):
        chosen = members(mask, k)
        q = max(unit[i] for i in chosen)
        if len(chosen) > 1:
            pairs = [dist[i, j] for a, i in enumerate(chosen) for j in chosen[a + 1:]]
            d = float(np.mean(pairs))
        else:
            d = 0.0
        raw[mask] = q + lam * d
    return normalize_values(raw, k)


def allocate_ants(weights: Sequence[float], total: int, min_ants: int = 2) -> List[int]:
    """Répartit `total` fourmis proportionnellement aux poids, avec au moins `min_ants` par
    colonie (méthode du plus grand reste). La somme vaut toujours `total`."""
    k = len(weights)
    if total < min_ants * k:
        raise ValueError("total de fourmis insuffisant pour le minimum par colonie")
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    free = total - min_ants * k
    ideal = w * free
    base = np.floor(ideal).astype(int)
    rest = free - int(base.sum())
    order = np.argsort(-(ideal - base))
    for i in order[:rest]:
        base[i] += 1
    return [int(min_ants + b) for b in base]
