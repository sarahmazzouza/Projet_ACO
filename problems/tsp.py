"""problems/tsp.py : TSP symétrique (instances TSPLIB ou aléatoires).

Implémente l'interface de problème de aco/colony.py :
  - état  = (tournée_partielle: tuple, villes_visitées: frozenset)
  - action = ville suivante
  - clé de phéromone = arête NON ORIENTÉE (min(i, j), max(i, j)) : le TSP est symétrique,
    donc (i, j) et (j, i) partagent la même phéromone.
  - terminal_pheromone_keys = arête de retour (dernière ville -> première), qui fait partie
    de la longueur de la tournée mais que la construction pas à pas ne voit pas.
  - score = -longueur (plus élevé = meilleur).

Distances TSPLIB : EUC_2D arrondi à l'entier le plus proche (nint), sinon on ne retrouve
jamais les optima officiels (berlin52 = 7542, eil51 = 426, st70 = 675).
"""
import os

import numpy as np

# Optima connus (à vérifier sur TSPLIB, comme dans l'énoncé)
KNOWN_OPTIMA = {"berlin52": 7542, "eil51": 426, "st70": 675}


# ---------------------------------------------------------------------------
# Lecture TSPLIB
# ---------------------------------------------------------------------------
def parse_tsplib(path):
    """Lit un fichier .tsp (NODE_COORD_SECTION). Retourne (nom, coords (n,2), type_distance)."""
    name, wtype, coords, in_coords, dimension = os.path.basename(path), "EUC_2D", [], False, None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.upper().startswith("EOF"):
                break
            if in_coords:
                parts = line.split()
                if len(parts) >= 3:
                    coords.append((float(parts[1]), float(parts[2])))
                continue
            if line.upper().startswith("NODE_COORD_SECTION"):
                in_coords = True
                continue
            if ":" in line:
                key, val = [s.strip() for s in line.split(":", 1)]
                key = key.upper()
                if key == "NAME":
                    name = val
                elif key == "EDGE_WEIGHT_TYPE":
                    wtype = val.upper()
                elif key == "DIMENSION":
                    dimension = int(val)
    if not coords:
        raise ValueError("aucune coordonnée trouvée dans %s (NODE_COORD_SECTION attendu)" % path)
    if dimension is not None and len(coords) != dimension:
        raise ValueError("DIMENSION annoncée (%d) différente du nombre de coordonnées (%d)"
                         % (dimension, len(coords)))
    return name, np.array(coords, dtype=float), wtype


def distance_matrix(coords, wtype="EUC_2D"):
    """Matrice des distances selon la convention TSPLIB."""
    diff = coords[:, None, :] - coords[None, :, :]
    if wtype == "EUC_2D":
        return np.floor(np.sqrt((diff ** 2).sum(axis=2)) + 0.5)          # nint
    if wtype == "CEIL_2D":
        return np.ceil(np.sqrt((diff ** 2).sum(axis=2)))
    if wtype == "ATT":
        r = np.sqrt((diff ** 2).sum(axis=2) / 10.0)
        t = np.floor(r + 0.5)
        return np.where(t < r, t + 1, t)
    raise ValueError("EDGE_WEIGHT_TYPE non géré : %s (EUC_2D, CEIL_2D, ATT)" % wtype)


# ---------------------------------------------------------------------------
# Problème
# ---------------------------------------------------------------------------
class TSP:
    def __init__(self, dist, name="tsp", optimum=None):
        dist = np.asarray(dist, dtype=float)
        if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
            raise ValueError("la matrice de distances doit être carrée")
        if dist.shape[0] < 3:
            raise ValueError("un TSP doit contenir au moins trois villes")
        if not np.isfinite(dist).all() or (dist < 0).any():
            raise ValueError("les distances doivent être finies et positives ou nulles")
        if not np.allclose(dist, dist.T):
            raise ValueError("cette implémentation attend un TSP symétrique")
        if not np.allclose(np.diag(dist), 0.0):
            raise ValueError("la diagonale de la matrice de distances doit être nulle")
        self.d = dist
        self.n = dist.shape[0]
        self.name = name
        self.optimum = optimum   # longueur optimale connue (ou None)

    # ----- constructeurs
    @classmethod
    def from_file(cls, path):
        name, coords, wtype = parse_tsplib(path)
        key = name.lower().replace(".tsp", "")
        return cls(distance_matrix(coords, wtype), name=name, optimum=KNOWN_OPTIMA.get(key))

    @classmethod
    def random(cls, n=30, seed=0, scale=100.0):
        """Instance euclidienne aléatoire (graine fixe), distances arrondies comme TSPLIB."""
        coords = np.random.default_rng(seed).random((n, 2)) * scale
        return cls(distance_matrix(coords), name="random%d_s%d" % (n, seed))

    # ----- interface de problème
    def pheromone_shape(self):
        return (self.n, self.n)

    def pheromone_mask(self):
        """Cases représentant les arêtes non orientées réellement utilisées.

        Chaque arête {i, j} est stockée une seule fois avec i < j ; la diagonale et le
        triangle inférieur ne participent donc pas à la diversité des colonies.
        """
        return np.triu(np.ones((self.n, self.n), dtype=bool), k=1)

    def heuristic(self):
        with np.errstate(divide="ignore"):
            eta = 1.0 / self.d
        eta[~np.isfinite(eta)] = 0.0   # diagonale (et villes confondues) ; colony.py impose un plancher
        return eta

    def initial_state(self, rng):
        start = int(rng.integers(self.n))
        return ((start,), frozenset((start,)))

    def feasible_actions(self, state):
        """Retourne les villes non visitées avec un masque NumPy (sans boucle Python)."""
        visited = np.zeros(self.n, dtype=bool)
        if state[1]:
            visited[np.fromiter(state[1], dtype=np.int64)] = True
        return np.flatnonzero(~visited)

    def transition_values(self, tau, eta, state, actions):
        """Lit en une opération vectorisée les phéromones et heuristiques des actions."""
        current = int(state[0][-1])
        actions = np.asarray(actions, dtype=np.int64)
        low = np.minimum(current, actions)
        high = np.maximum(current, actions)
        return tau[low, high], eta[low, high]

    def step(self, state, action):
        return (state[0] + (action,), state[1] | {action})

    def is_complete(self, state):
        return len(state[0]) == self.n

    def pheromone_key(self, state, action):
        a, b = state[0][-1], action
        return (a, b) if a < b else (b, a)

    def terminal_pheromone_keys(self, state):
        """Retourne l'arête de fermeture uniquement pour une tournée complète valide."""
        tour, visited = state
        if len(tour) != self.n or len(visited) != self.n or len(set(tour)) != self.n:
            raise ValueError("terminal_pheromone_keys exige une tournée complète sans répétition")
        if set(tour) != set(range(self.n)):
            raise ValueError("la tournée doit contenir exactement les villes 0..n-1")
        a, b = tour[-1], tour[0]
        return [(a, b) if a < b else (b, a)]

    def score(self, state):
        return -self.length(state)

    # ----- utilitaires
    @staticmethod
    def tour_of(state):
        """Tournée (liste de villes) à partir d'un état final."""
        return list(state[0])

    def length(self, state):
        """Longueur de la tournée FERMÉE (retour à la ville de départ inclus)."""
        t = list(state[0])
        return float(sum(self.d[a, b] for a, b in zip(t, t[1:] + t[:1])))

    def gap(self, length):
        """Écart relatif (%) à l'optimum connu, ou None si inconnu."""
        if self.optimum is None:
            return None
        return 100.0 * (length - self.optimum) / self.optimum
