"""Problèmes jouets implémentant l'interface de problème (pour tester la colonie
sans dépendre des vrais problèmes)."""
import numpy as np


class ToyTSP:
    def __init__(self, n=12, seed=0):
        self.n = n
        pts = np.random.default_rng(seed).random((n, 2))
        self.d = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)

    def pheromone_shape(self):
        return (self.n, self.n)

    def heuristic(self):
        with np.errstate(divide="ignore"):
            eta = 1.0 / self.d
        eta[~np.isfinite(eta)] = 0.0
        return eta

    def initial_state(self, rng):
        return (int(rng.integers(self.n)),)  # tournée partielle

    def feasible_actions(self, state):
        return [c for c in range(self.n) if c not in state]

    def step(self, state, action):
        return state + (action,)

    def is_complete(self, state):
        return len(state) == self.n

    def pheromone_key(self, state, action):
        return (state[-1], action)

    def length(self, state):
        t = list(state) + [state[0]]
        return float(sum(self.d[a, b] for a, b in zip(t, t[1:])))

    def score(self, state):
        return -self.length(state)


class ToyKnapsack:
    def __init__(self, n=20, seed=0):
        rng = np.random.default_rng(seed)
        self.n = n
        self.w = rng.integers(5, 40, n).astype(float)
        self.v = rng.integers(10, 60, n).astype(float)
        self.cap = self.w.sum() * 0.4

    def pheromone_shape(self):
        return (self.n,)

    def heuristic(self):
        return self.v / self.w

    def initial_state(self, rng):
        return (frozenset(), 0.0)  # (objets pris, poids)

    def feasible_actions(self, state):
        taken, weight = state
        return [i for i in range(self.n)
                if i not in taken and weight + self.w[i] <= self.cap]

    def step(self, state, action):
        return (state[0] | {action}, state[1] + self.w[action])

    def is_complete(self, state):
        return not self.feasible_actions(state)

    def pheromone_key(self, state, action):
        return action

    def score(self, state):
        return float(sum(self.v[i] for i in state[0]))
