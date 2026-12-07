"""Politiques d'échange entre colonies.

Chaque politique fournit :
    cycle_cost() -> coût imputé au budget expérimental ;
    actual_cycle_evaluations() -> évaluations réellement exécutées pour calculer les poids ;
    weights(colonies, rng, step) -> (poids, évaluations réellement exécutées).

La séparation entre coût imputé et coût réel permet de comparer :
- Shapley avec coût comptabilisé (comparaison à budget total égal) ;
- Shapley sans coût imputé (contrôle qui isole l'effet de l'information Shapley de son coût).
"""
import numpy as np

from aco.colony import AntColony
from game.coalition_value import cycle_weights, evaluations_per_cycle
from game.free_value import allocate_ants, free_coalition_values
from game.shapley import ShapleyWeighter

REF_PARAMS = dict(alpha=1.0, beta=2.0, exploration=0.0)


class NoExchangePolicy:
    name = "no_exchange"

    def cycle_cost(self):
        return 0

    def actual_cycle_evaluations(self):
        return 0

    def weights(self, colonies, rng, step=None):
        return None, 0


class UniformPolicy:
    name = "uniform"

    def cycle_cost(self):
        return 0

    def actual_cycle_evaluations(self):
        return 0

    def weights(self, colonies, rng, step=None):
        k = len(colonies)
        return [1.0 / k] * k, 0


class RandomDirichletPolicy:
    """Contrôle sans évaluation : nouveaux poids tirés d'une loi Dirichlet uniforme."""
    name = "random"

    def __init__(self, concentration=1.0):
        if not np.isfinite(concentration) or concentration <= 0:
            raise ValueError("concentration Dirichlet doit être strictement positive")
        self.concentration = float(concentration)

    def cycle_cost(self):
        return 0

    def actual_cycle_evaluations(self):
        return 0

    def weights(self, colonies, rng, step=None):
        return rng.dirichlet(np.full(len(colonies), self.concentration)).tolist(), 0


class QualityProportionalPolicy:
    """Contrôle gratuit : poids proportionnels à la qualité courante des meilleures solutions.

    Comme les scores TSP sont négatifs (score = -longueur), les scores sont décalés par
    leur minimum avant normalisation. Cela conserve l'ordre (meilleur = poids supérieur)
    et donne des poids non négatifs. Si toutes les colonies sont à égalité, poids uniformes.
    """
    name = "quality"

    def cycle_cost(self):
        return 0

    def actual_cycle_evaluations(self):
        return 0

    def weights(self, colonies, rng, step=None):
        scores = np.asarray([c.best_score for c in colonies], dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("chaque colonie doit posséder un meilleur score fini")
        shifted = scores - scores.min()
        # Petite constante pour éviter qu'une colonie soit totalement exclue de l'échange.
        raw = shifted + 1e-12
        if not np.isfinite(raw.sum()) or raw.sum() <= 0:
            return [1.0 / len(colonies)] * len(colonies), 0
        return (raw / raw.sum()).tolist(), 0


class ShapleyPolicy:
    name = "shapley"

    def __init__(self, problem, k=4, m_s=5, w_min=0.05, smoothing=0.5,
                 ref_params=None, charge_evaluations=True, name=None):
        if not isinstance(k, int) or k < 1:
            raise ValueError("k doit être un entier strictement positif")
        if not isinstance(m_s, int) or m_s < 1:
            raise ValueError("m_s doit être un entier strictement positif")
        self.k, self.m_s = k, m_s
        self.charge_evaluations = bool(charge_evaluations)
        self.name = name or ("shapley" if self.charge_evaluations else "shapley_free")
        self.weighter = ShapleyWeighter(k=k, w_min=w_min, smoothing=smoothing)
        self.ref_params = dict(REF_PARAMS if ref_params is None else ref_params)
        self._evaluator = AntColony(problem, n_ants=1, seed=0, name="eval")

    def actual_cycle_evaluations(self):
        return evaluations_per_cycle(self.k, self.m_s)

    def cycle_cost(self):
        actual = self.actual_cycle_evaluations()
        return actual if self.charge_evaluations else 0

    def sampler(self, tau, rng):
        return self._evaluator.sample_one(tau, rng, **self.ref_params)

    def weights(self, colonies, rng, step=None):
        if len(colonies) != self.k:
            raise ValueError("le nombre de colonies doit correspondre à k")
        seed = int(rng.integers(2 ** 31 - 1))
        return cycle_weights(self.weighter, [c.export_pheromones() for c in colonies],
                             self.sampler, m_s=self.m_s, seed=seed, step=step)

    @property
    def history(self):
        return self.weighter.history


class FreeShapleyPolicy:
    """Version 2 : Shapley avec v(S) gratuite (solutions déjà trouvées, voir game/free_value.py).

    Coût en évaluations : 0. Si allocate=True, le jeu pilote aussi la répartition des fourmis
    (total constant, minimum min_ants par colonie), en plus du mélange des phéromones.
    """

    def __init__(self, k=4, lam=0.5, w_min=0.05, smoothing=0.5, allocate=False,
                 min_ants=2, name=None):
        self.k, self.lam, self.allocate, self.min_ants = k, lam, bool(allocate), min_ants
        self.allocates_ants = self.allocate
        self.name = name or ("fshap_alloc" if allocate else "fshap_mix")
        self.weighter = ShapleyWeighter(k=k, w_min=w_min, smoothing=smoothing)

    def cycle_cost(self):
        return 0

    def actual_cycle_evaluations(self):
        return 0

    def allocation(self, weights, total):
        return allocate_ants(weights, total, self.min_ants)

    def weights(self, colonies, rng, step=None):
        if len(colonies) != self.k:
            raise ValueError("le nombre de colonies doit correspondre à k")
        sols = [c.window_best if c.window_best is not None else c.best for c in colonies]
        scores = [s.score for s in sols]
        keysets = [set(s.keys) for s in sols]
        v = free_coalition_values(scores, keysets, self.lam)
        w = self.weighter.update(v, step=step)
        for c in colonies:
            c.reset_window()
        return w, 0

    @property
    def history(self):
        return self.weighter.history


class QualityAllocPolicy(QualityProportionalPolicy):
    """Contrôle de la version 2 : mêmes poids que `quality`, mais appliqués aussi à la
    répartition des fourmis. Isole l'effet de l'allocation de celui du jeu."""
    name = "quality_alloc"
    allocates_ants = True

    def __init__(self, min_ants=2):
        self.min_ants = min_ants

    def allocation(self, weights, total):
        return allocate_ants(weights, total, self.min_ants)
