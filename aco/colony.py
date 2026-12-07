"""aco/colony.py : colonie ACO indépendante (MAX-MIN Ant System).

Code du Membre 1, avec deux ajouts du Membre 3 (repérés par "[M3]") :
  1. sample_one(tau, rng, ...) : UNE fourmi d'évaluation, compatible avec le
     "sampler" attendu par game/coalition_value.py (paramètres de référence,
     rng transmis, aucun effet de bord sur la colonie).
  2. Arête de retour du TSP : si le problème fournit
     terminal_pheromone_keys(state), ces clés sont ajoutées à la solution
     (sinon la dernière arête de la tournée n'était jamais renforcée).

INTERFACE DE PROBLEME ATTENDUE
------------------------------
    problem.pheromone_shape() -> tuple (n, n) pour le TSP, (n,) pour le sac à dos
    problem.heuristic()       -> ndarray de même forme (information heuristique eta > 0)
    problem.initial_state(rng)-> état de départ (rng = numpy Generator)
    problem.feasible_actions(state) -> liste d'actions possibles
    problem.step(state, action)     -> nouvel état (ne modifie pas l'ancien)
    problem.is_complete(state)      -> bool
    problem.pheromone_key(state, action) -> indice dans le tableau de phéromones
    problem.score(state)            -> float, PLUS ELEVE = MEILLEUR
    problem.terminal_pheromone_keys(state) -> (optionnel) clés supplémentaires
                                              une fois la solution terminée

Convention phéromones (MMAS normalisé) : tau_max = 1, tau_min = p_min.
Mise à jour : tau <- (1 - rho) * tau, puis +rho sur les composantes de la
solution déposante, puis bornage dans [tau_min, tau_max].
"""
from dataclasses import dataclass
from typing import Any, List

import numpy as np


@dataclass
class Solution:
    score: float        # score (plus élevé = meilleur)
    keys: List[Any]     # composantes de phéromones utilisées
    state: Any          # état final fourni par le problème


class AntColony:
    def __init__(self, problem, n_ants=10, alpha=1.0, beta=2.0, rho=0.1,
                 exploration=0.05, p_min=0.01, gb_period=5, seed=None,
                 name="C"):
        """
        beta : poids de l'information heuristique
        rho : taux d'évaporation (0 < rho <= 1)
        exploration : probabilité de choisir une action uniformément au hasard
        p_min : tau_min / tau_max (borne MMAS)
        gb_period : le meilleur global dépose toutes les gb_period itérations,
                    sinon le meilleur de l'itération
        """
        if not isinstance(n_ants, (int, np.integer)) or isinstance(n_ants, bool) or n_ants < 1:
            raise ValueError("n_ants doit être un entier strictement positif")
        if not np.isfinite(alpha) or alpha < 0 or not np.isfinite(beta) or beta < 0:
            raise ValueError("alpha et beta doivent être finis et positifs ou nuls")
        if not 0 < rho <= 1:
            raise ValueError("rho doit être dans ]0, 1]")
        if not 0 <= exploration <= 1:
            raise ValueError("exploration doit être dans [0, 1]")
        if not np.isfinite(p_min) or not 0 < p_min <= 1:
            raise ValueError("p_min doit être dans ]0, 1]")
        if not isinstance(gb_period, (int, np.integer)) or gb_period < 0:
            raise ValueError("gb_period doit être un entier positif ou nul")
        self.problem = problem
        self.n_ants, self.alpha, self.beta = int(n_ants), float(alpha), float(beta)
        self.rho, self.exploration = rho, exploration
        self.gb_period, self.name = gb_period, name
        self.rng = np.random.default_rng(seed)
        self.shape = tuple(problem.pheromone_shape())
        eta = np.asarray(problem.heuristic(), dtype=float)
        if eta.shape != self.shape:
            raise ValueError("heuristic() et pheromone_shape() incompatibles")
        if not np.isfinite(eta).all() or (eta < 0).any():
            raise ValueError("les valeurs heuristiques doivent être finies et positives ou nulles")
        self.eta = np.maximum(eta, 1e-12)
        self.tau_max = 1.0
        self.tau_min = p_min * self.tau_max
        self.tau = np.full(self.shape, self.tau_max)
        self.best = None                  # meilleure Solution trouvée
        self.iteration = 0
        self.evaluations = 0              # solutions évaluées par la recherche
        self.estimation_evaluations = 0   # solutions évaluées via sample_scores
        self.window_best = None           # meilleure Solution depuis le dernier cycle (jeu v2)

    # ------------------------------------------------------------ construction
    def _construct(self, tau, rng=None, alpha=None, beta=None, exploration=None):
        """Construit UNE solution. Les arguments optionnels [M3] permettent
        d'utiliser d'autres paramètres / un autre rng que ceux de la colonie."""
        pb = self.problem
        rng = self.rng if rng is None else rng
        alpha = self.alpha if alpha is None else alpha
        beta = self.beta if beta is None else beta
        exploration = self.exploration if exploration is None else exploration
        state, keys = pb.initial_state(rng), []
        # On demande les actions faisables une seule fois par étape. L'ancienne boucle
        # appelait is_complete(), qui recalculait souvent la même liste avant
        # feasible_actions() : cela doublait le parcours du sac à dos.
        while True:
            actions = np.asarray(pb.feasible_actions(state), dtype=np.int64)
            if actions.size == 0:
                break

            if rng.random() < exploration:
                action = int(actions[int(rng.integers(actions.size))])
            else:
                # Les problèmes principaux fournissent un calcul vectorisé des valeurs
                # tau(a) et eta(a). Le fallback conserve l'interface générique.
                if hasattr(pb, "transition_values"):
                    tau_values, eta_values = pb.transition_values(
                        tau, self.eta, state, actions
                    )
                else:
                    action_keys = [pb.pheromone_key(state, int(a)) for a in actions]
                    tau_values = np.asarray([tau[key] for key in action_keys], dtype=float)
                    eta_values = np.asarray([self.eta[key] for key in action_keys], dtype=float)

                # Softmax en espace logarithmique : plus stable qu'une puissance directe,
                # notamment lorsque alpha ou beta sont élevés.
                log_weights = (
                    alpha * np.log(np.maximum(tau_values, 1e-300))
                    + beta * np.log(np.maximum(eta_values, 1e-300))
                )
                log_weights -= np.max(log_weights)
                probabilities = np.exp(log_weights)
                total = probabilities.sum()
                probabilities = (probabilities / total if np.isfinite(total) and total > 0
                                 else np.full(actions.size, 1.0 / actions.size))
                action = int(rng.choice(actions, p=probabilities))

            keys.append(pb.pheromone_key(state, action))
            state = pb.step(state, action)
        # [M3] arête de retour du TSP (ou toute clé "de fin" du problème)
        if hasattr(pb, "terminal_pheromone_keys") and pb.is_complete(state):
            keys.extend(pb.terminal_pheromone_keys(state))
        return Solution(float(pb.score(state)), keys, state)

    # --------------------------------------------------------------- itération
    def run_iteration(self):
        """Une itération : n_ants solutions, évaporation, dépôt, bornes MMAS."""
        ants = [self._construct(self.tau) for _ in range(self.n_ants)]
        self.evaluations += len(ants)
        it_best = max(ants, key=lambda s: s.score)
        if self.best is None or it_best.score > self.best.score:
            self.best = it_best
        if self.window_best is None or it_best.score > self.window_best.score:
            self.window_best = it_best
        use_global = self.gb_period > 0 and self.iteration % self.gb_period == 0
        depositor = self.best if use_global else it_best
        self.tau *= (1.0 - self.rho)
        for k in depositor.keys:
            self.tau[k] += self.rho
        np.clip(self.tau, self.tau_min, self.tau_max, out=self.tau)
        self.iteration += 1
        return {"evaluations": len(ants), "iteration_best": it_best.score,
                "best": self.best.score}

    # ----------------------------------------------------------------- partage
    def export_pheromones(self):
        """Copie des phéromones (matrice TSP / vecteur sac à dos)."""
        return self.tau.copy()

    def import_pheromones(self, tau):
        """Remplace les phéromones (même forme obligatoire) et réapplique les bornes."""
        tau = np.asarray(tau, dtype=float)
        if tau.shape != self.shape:
            raise ValueError(f"forme {tau.shape} != {self.shape}")
        self.tau = np.clip(tau, self.tau_min, self.tau_max)

    # --------------------------------------------------- estimation de v(S)
    def sample_scores(self, tau, n_ants):
        """Scores de n_ants fourmis construites avec des phéromones `tau` donnés.
        N'altère pas l'état de la colonie ; compté dans estimation_evaluations."""
        tau = np.clip(np.asarray(tau, dtype=float), self.tau_min, self.tau_max)
        scores = [self._construct(tau).score for _ in range(n_ants)]
        self.estimation_evaluations += n_ants
        return scores

    def sample_one(self, tau, rng, alpha=None, beta=None, exploration=None):
        """[M3] UNE fourmi d'évaluation : c'est le "sampler" attendu par
        game/coalition_value.py. Utilise les paramètres de référence donnés
        (par défaut ceux de cette colonie) et le rng transmis. Aucun effet de
        bord : ni phéromones, ni meilleure solution, ni compteurs (le coût est
        compté par coalition_value : n_evaluations)."""
        tau = np.clip(np.asarray(tau, dtype=float), self.tau_min, self.tau_max)
        return self._construct(tau, rng, alpha, beta, exploration).score

    def reset_window(self):
        """Remet à zéro la meilleure solution de la fenêtre (appelé après chaque cycle)."""
        self.window_best = None

    @property
    def best_score(self):
        return None if self.best is None else self.best.score
