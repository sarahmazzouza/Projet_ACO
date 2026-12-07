"""aco/multi.py : boucle multi-colonies, échange de phéromones, budget et sauvegarde CSV.

Ce module est le chef d'orchestre :
    colonies MMAS (aco/colony.py)  +  politique d'échange (aco/policies.py)
Toutes les T itérations :
    1. la politique calcule les poids W (Shapley, uniformes, ou pas d'échange) ;
    2. si W n'est pas None : tau_c <- (1 - mu) * tau_c + mu * somme_c'(W_c' * tau_c').

Budget ÉQUITABLE : pour la variante Shapley standard, les évaluations de coalition sont
imputées au budget. La variante de contrôle Shapley sans coût imputé suit volontairement une
autre convention ; son coût réel est enregistré séparément.
"""
import csv
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from aco.colony import AntColony

# Quatre profils de colonies (exploration / exploitation différentes), comme demandé par
# l'énoncé : on fait varier beta, rho (et un peu alpha / exploration) d'une colonie à l'autre.
PROFILES = [
    dict(alpha=1.0, beta=4.0, rho=0.20, exploration=0.02),   # C1 : forte pondération heuristique
    dict(alpha=1.0, beta=2.0, rho=0.10, exploration=0.05),   # C2 : profil équilibré
    dict(alpha=1.0, beta=1.0, rho=0.05, exploration=0.10),   # C3 : exploration plus élevée
    dict(alpha=1.5, beta=3.0, rho=0.15, exploration=0.03),   # C4 : phéromones plus influentes
]

# Jeu de profils moins extrêmes pour contrôler l'effet du profil C3.
# Cette configuration est une variante expérimentale, pas un remplacement automatique
# des profils de référence : les deux doivent être comparés avec les mêmes graines.
MODERATE_PROFILES = [
    dict(alpha=1.0, beta=3.0, rho=0.15, exploration=0.03),
    dict(alpha=1.0, beta=2.0, rho=0.10, exploration=0.05),
    dict(alpha=1.0, beta=1.5, rho=0.08, exploration=0.07),
    dict(alpha=1.2, beta=2.5, rho=0.12, exploration=0.04),
]


# ---------------------------------------------------------------------------
# Échange de phéromones
# ---------------------------------------------------------------------------
def exchange_pheromones(colonies, weights, mu=0.2):
    """Chaque colonie rapproche sa matrice de la moyenne pondérée de toutes les colonies :
        tau_c <- (1 - mu) * tau_c + mu * sum_c' W_c' * tau_c'
    mu = 0 : colonies isolées ; mu = 1 : toutes les colonies ont la même matrice.
    Les matrices sont toutes lues AVANT toute modification (l'ordre ne compte donc pas) ;
    les bornes MMAS sont réappliquées par import_pheromones."""
    if not colonies:
        raise ValueError("il faut au moins une colonie")
    if len(colonies) != len(weights):
        raise ValueError("nombre de poids (%d) != nombre de colonies (%d)"
                         % (len(weights), len(colonies)))
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("les poids doivent être des nombres finis et positifs ou nuls")
    if not np.isclose(float(weights.sum()), 1.0):
        raise ValueError("les poids doivent sommer à 1 (somme = %g)" % weights.sum())
    if not np.isfinite(mu) or not 0.0 <= mu <= 1.0:
        raise ValueError("mu doit être dans [0, 1]")
    taus = [c.export_pheromones() for c in colonies]
    if any(tau.shape != taus[0].shape for tau in taus[1:]):
        raise ValueError("toutes les matrices/vecteurs de phéromones doivent avoir la même forme")
    shared = np.zeros_like(taus[0])
    for w, tau in zip(weights, taus):
        shared += w * tau
    for colony, tau in zip(colonies, taus):
        colony.import_pheromones((1.0 - mu) * tau + mu * shared)


def pheromone_diversity(taus, mask=None):
    """Diversité moyenne entre toutes les paires de colonies.

    `mask` permet de ne comparer que les composantes réellement utilisées par le problème.
    Par exemple, le TSP symétrique ne stocke chaque arête qu'une fois (triangle supérieur,
    hors diagonale). Sans masque, toutes les cases sont prises en compte.
    """
    k = len(taus)
    if k < 2:
        return 0.0
    arrays = [np.asarray(t, dtype=float) for t in taus]
    shape = arrays[0].shape
    if any(t.shape != shape for t in arrays[1:]):
        raise ValueError("toutes les phéromones doivent avoir la même forme")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != shape:
            raise ValueError("le masque de diversité doit avoir la forme %s" % (shape,))
        if not mask.any():
            raise ValueError("le masque de diversité ne doit pas être vide")
    dists = []
    for i in range(k):
        for j in range(i + 1, k):
            delta = np.abs(arrays[i] - arrays[j])
            if mask is not None:
                delta = delta[mask]
            dists.append(float(np.mean(delta)))
    return float(np.mean(dists))


# ---------------------------------------------------------------------------
# Résultat d'une exécution
# ---------------------------------------------------------------------------
@dataclass
class RunResult:
    variant: str
    seed: int
    budget: int
    evaluations: int = 0            # évaluations imputées au budget (recherche + overhead chargé)
    overhead: int = 0               # évaluations d'estimation imputées au budget
    estimation_evaluations: int = 0  # évaluations réellement exécutées pour v(S)
    best_score: Optional[float] = None
    best_state: object = None
    curve: List[tuple] = field(default_factory=list)    # (evaluations, meilleur score)
    cycles: List[dict] = field(default_factory=list)    # un dict par cycle de coopération
    shapley_history: List[dict] = field(default_factory=list)
    seconds: float = 0.0


# ---------------------------------------------------------------------------
# Boucle multi-colonies
# ---------------------------------------------------------------------------
class MultiColonyACO:
    def __init__(self, problem, policy, k=4, n_ants=10, T=10, mu=0.2, profiles=None, seed=0):
        profiles = PROFILES if profiles is None else profiles
        if not isinstance(k, int) or k < 1:
            raise ValueError("k doit être un entier supérieur ou égal à 1")
        if not isinstance(n_ants, int) or n_ants < 1:
            raise ValueError("n_ants doit être un entier supérieur ou égal à 1")
        if not isinstance(T, int) or T < 1:
            raise ValueError("T doit être un entier supérieur ou égal à 1")
        if not np.isfinite(mu) or not 0.0 <= mu <= 1.0:
            raise ValueError("mu doit être dans [0, 1]")
        if len(profiles) < k:
            raise ValueError("il faut au moins k = %d profils de colonies" % k)
        policy_k = getattr(policy, "k", k)
        if policy_k != k:
            raise ValueError("k de la politique (%d) doit correspondre à k des colonies (%d)"
                             % (policy_k, k))
        self.problem, self.policy = problem, policy
        self.k, self.n_ants, self.T, self.mu, self.seed = k, n_ants, T, mu, seed
        # Une graine indépendante par colonie + une pour la politique. Les colonies reçoivent
        # les MÊMES graines quelle que soit la variante : comparaison appariée.
        children = np.random.SeedSequence(seed).spawn(k + 1)
        self.colonies = [AntColony(problem, n_ants=n_ants, seed=children[i],
                                   name="C%d" % (i + 1), **profiles[i]) for i in range(k)]
        self.policy_rng = np.random.default_rng(children[k])

    def run(self, budget):
        """Exécute jusqu'à `budget` évaluations imputées au budget (jamais dépassé)."""
        import time
        if not isinstance(budget, int) or budget < self.k * self.n_ants:
            raise ValueError("le budget doit permettre au moins une itération (%d évaluations)"
                             % (self.k * self.n_ants))
        t0 = time.perf_counter()
        res = RunResult(variant=getattr(self.policy, "name", "?"), seed=self.seed, budget=budget)
        iter_cost = self.k * self.n_ants
        diversity_mask = (self.problem.pheromone_mask()
                          if hasattr(self.problem, "pheromone_mask") else None)
        it = 0
        while res.evaluations + iter_cost <= budget:
            for c in self.colonies:
                c.run_iteration()
            it += 1
            res.evaluations = sum(c.evaluations for c in self.colonies) + res.overhead
            best = max(c.best_score for c in self.colonies)

            # Le cycle n'a lieu que s'il tient dans le budget restant (sinon on le saute :
            # un échange tout à la fin de l'exécution ne servirait à rien).
            cycle_cost = self.policy.cycle_cost()  # coût imputé au budget
            if it % self.T == 0 and res.evaluations + cycle_cost <= budget:
                W, n_eval = self.policy.weights(self.colonies, self.policy_rng, step=it)
                expected_actual = (self.policy.actual_cycle_evaluations()
                                   if hasattr(self.policy, "actual_cycle_evaluations")
                                   else cycle_cost)
                if n_eval != expected_actual:
                    raise RuntimeError(
                        "évaluations annoncées (%d) différentes du coût réel attendu (%d)"
                        % (n_eval, expected_actual)
                    )
                res.estimation_evaluations += n_eval
                res.overhead += cycle_cost
                # En mode Shapley à budget gratuit, les échantillons sont exécutés mais
                # volontairement non déduits du budget : ils restent tracés séparément.
                res.evaluations = sum(c.evaluations for c in self.colonies) + res.overhead
                if W is not None:
                    exchange_pheromones(self.colonies, W, self.mu)
                    if getattr(self.policy, "allocates_ants", False):
                        # Le jeu pilote aussi la répartition des fourmis (total constant).
                        alloc = self.policy.allocation(W, self.k * self.n_ants)
                        for c, a in zip(self.colonies, alloc):
                            c.n_ants = a
                search_evaluations = sum(c.evaluations for c in self.colonies)
                row = {
                    "iteration": it,
                    "evaluations": res.evaluations,
                    "best": best,
                    "diversity": pheromone_diversity(
                        [c.export_pheromones() for c in self.colonies], diversity_mask),
                    "search_evaluations": search_evaluations,
                    "budget_overhead": res.overhead,
                    "estimation_evaluations": res.estimation_evaluations,
                }
                for i in range(self.k):
                    row["W_C%d" % (i + 1)] = "" if W is None else W[i]
                    row["ants_C%d" % (i + 1)] = self.colonies[i].n_ants
                res.cycles.append(row)

            # IMPORTANT : enregistrer le point APRÈS l'éventuel coût d'évaluation Shapley.
            # Ainsi l'axe x des courbes représente toujours le nombre total d'évaluations.
            res.curve.append((res.evaluations, best))

        winner = max(self.colonies, key=lambda c: c.best_score)
        res.best_score, res.best_state = winner.best_score, winner.best.state
        res.shapley_history = list(getattr(self.policy, "history", []))
        res.seconds = time.perf_counter() - t0
        return res


def run_single_colony(problem, budget, n_ants=40, seed=0, params=None):
    """Variante 1 : MMAS mono-colonie avec le même nombre total de fourmis (k * n_ants).
    Même budget total d'évaluations que les variantes multi-colonies."""
    import time
    t0 = time.perf_counter()
    if not isinstance(n_ants, int) or n_ants < 1:
        raise ValueError("n_ants doit être un entier supérieur ou égal à 1")
    if not isinstance(budget, int) or budget < n_ants:
        raise ValueError("le budget doit permettre au moins une itération (%d évaluations)" % n_ants)
    params = dict(PROFILES[1] if params is None else params)
    colony = AntColony(problem, n_ants=n_ants, seed=np.random.SeedSequence(seed).spawn(1)[0],
                       name="C1", **params)
    res = RunResult(variant="single", seed=seed, budget=budget)
    while colony.evaluations + n_ants <= budget:
        colony.run_iteration()
        res.curve.append((colony.evaluations, colony.best_score))
    res.evaluations = colony.evaluations
    res.best_score, res.best_state = colony.best_score, colony.best.state
    res.seconds = time.perf_counter() - t0
    return res


# ---------------------------------------------------------------------------
# Sauvegarde CSV (pour refaire l'analyse sans relancer les calculs : parties E et F)
# ---------------------------------------------------------------------------
def _write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_result(res, directory, instance="instance"):
    """Écrit <variante>_<instance>_s<graine>_curve.csv (convergence) et _cycles.csv
    (poids W(t) et diversité à chaque cycle). Retourne la liste des chemins écrits."""
    base = os.path.join(directory, "%s_%s_s%d" % (res.variant, instance, res.seed))
    written = []
    curve_path = base + "_curve.csv"
    _write_csv(curve_path, [{"evaluations": e, "best": b} for e, b in res.curve],
               ["evaluations", "best"])
    written.append(curve_path)
    if res.cycles:
        cyc_path = base + "_cycles.csv"
        _write_csv(cyc_path, res.cycles, list(res.cycles[0].keys()))
        written.append(cyc_path)
    if res.shapley_history:
        sh_path = base + "_shapley.csv"
        _write_csv(sh_path, res.shapley_history, list(res.shapley_history[0].keys()))
        written.append(sh_path)
    return written
