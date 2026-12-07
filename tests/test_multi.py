"""Tests de aco/multi.py et aco/policies.py (intégration colonies + Shapley)."""
import os

import numpy as np
import pytest

from aco.colony import AntColony
from aco.multi import (MultiColonyACO, exchange_pheromones, pheromone_diversity,
                       run_single_colony, save_result)
from aco.policies import NoExchangePolicy, ShapleyPolicy, UniformPolicy
from problems.knapsack import Knapsack
from problems.tsp import TSP


def _colonies(pb, k=4):
    cols = [AntColony(pb, n_ants=5, seed=i, name="C%d" % (i + 1)) for i in range(k)]
    for c in cols:
        c.run_iteration()
    return cols


# ------------------------------------------------------------------ échange
def test_mu_zero_ne_change_rien_et_mu_un_uniformise():
    pb = TSP.random(10, seed=1)
    cols = _colonies(pb)
    avant = [c.export_pheromones() for c in cols]
    exchange_pheromones(cols, [0.25] * 4, mu=0.0)
    for c, t in zip(cols, avant):
        np.testing.assert_allclose(c.tau, t)
    exchange_pheromones(cols, [0.25] * 4, mu=1.0)
    for c in cols[1:]:
        np.testing.assert_allclose(c.tau, cols[0].tau)
    assert pheromone_diversity([c.tau for c in cols]) < 1e-12


def test_l_echange_reduit_la_diversite_et_respecte_les_bornes():
    pb = TSP.random(12, seed=2)
    cols = _colonies(pb)
    d0 = pheromone_diversity([c.tau for c in cols])
    exchange_pheromones(cols, [0.4, 0.3, 0.2, 0.1], mu=0.5)
    assert pheromone_diversity([c.tau for c in cols]) < d0
    for c in cols:
        assert (c.tau >= c.tau_min - 1e-12).all() and (c.tau <= c.tau_max + 1e-12).all()


def test_l_ordre_des_colonies_ne_compte_pas():
    pb = TSP.random(10, seed=3)
    a, b = _colonies(pb), _colonies(pb)
    w = [0.4, 0.3, 0.2, 0.1]
    exchange_pheromones(a, w, 0.3)
    exchange_pheromones(b[::-1], w[::-1], 0.3)
    for x, y in zip(a, b):   # même colonie, même poids, ordre de traitement inversé
        np.testing.assert_allclose(x.tau, y.tau)


def test_exchange_entrees_invalides():
    cols = _colonies(TSP.random(8, seed=4))
    for bad_w in ([0.5, 0.5], [0.5, 0.5, 0.5, 0.5],
                  [-0.1, 0.4, 0.3, 0.4], [float("nan"), 0.3, 0.3, 0.4]):
        with pytest.raises(ValueError):
            exchange_pheromones(cols, bad_w)
    with pytest.raises(ValueError):
        exchange_pheromones(cols, [0.25] * 4, mu=1.5)
    with pytest.raises(ValueError):
        exchange_pheromones([], [])


def test_diversite_tsp_ne_consider_que_les_aretes_utilisees():
    pb = TSP.random(8, seed=40)
    a = np.ones((8, 8), dtype=float)
    b = a.copy()
    # Modification du triangle inférieur et de la diagonale seulement : aucune arête
    # effectivement utilisée ne change puisque le TSP symétrique stocke i<j.
    b[np.tril_indices(8, k=0)] = 7.0
    assert pheromone_diversity([a, b], mask=pb.pheromone_mask()) == 0.0
    assert pheromone_diversity([a, b]) > 0.0


# ------------------------------------------------------------------ politiques
def test_politiques_interface_commune():
    pb = TSP.random(10, seed=5)
    cols, rng = _colonies(pb), np.random.default_rng(0)
    assert NoExchangePolicy().weights(cols, rng) == (None, 0)
    assert UniformPolicy().weights(cols, rng) == ([0.25] * 4, 0)
    W, n_eval = ShapleyPolicy(pb, m_s=5).weights(cols, rng, step=10)
    assert abs(sum(W) - 1.0) < 1e-12 and n_eval == 75 and min(W) > 0


def test_le_sampler_shapley_n_a_pas_d_effet_de_bord():
    pb = TSP.random(10, seed=6)
    cols = _colonies(pb)
    before = [(c.evaluations, c.estimation_evaluations, c.export_pheromones(), c.best_score)
              for c in cols]
    ShapleyPolicy(pb).weights(cols, np.random.default_rng(1))
    for c, (ev, est, tau, best) in zip(cols, before):
        assert (c.evaluations, c.estimation_evaluations, c.best_score) == (ev, est, best)
        np.testing.assert_allclose(c.tau, tau)


# ------------------------------------------------------------------ boucle complète
def _run(pb, policy, seed=0, budget=1200, **kw):
    return MultiColonyACO(pb, policy, n_ants=5, T=5, seed=seed, **kw).run(budget)


def test_budget_jamais_depasse_et_cout_shapley_compte():
    pb = TSP.random(12, seed=7)
    budget = 1200
    results = {"none": _run(pb, NoExchangePolicy(), budget=budget),
               "uniform": _run(pb, UniformPolicy(), budget=budget),
               "shapley": _run(pb, ShapleyPolicy(pb), budget=budget)}
    for r in results.values():
        assert r.evaluations <= budget
        assert r.curve[-1][0] == r.evaluations
        assert r.curve == sorted(r.curve)        # évaluations croissantes
        bests = [b for _, b in r.curve]
        assert all(b2 >= b1 for b1, b2 in zip(bests, bests[1:]))   # meilleur score monotone
    sh = results["shapley"]
    assert sh.overhead > 0 and sh.overhead % 75 == 0
    assert len(sh.cycles) == sh.overhead // 75
    # Après le correctif, le point de convergence de chaque cycle inclut le coût Shapley.
    for cycle in sh.cycles:
        assert (cycle["evaluations"], cycle["best"]) in sh.curve
    assert results["uniform"].overhead == 0
    # Budget identique : Shapley a fait moins d'itérations de recherche que l'échange uniforme
    assert len(sh.curve) < len(results["uniform"].curve)


def test_parametres_et_budget_invalides():
    pb = TSP.random(10, seed=55)
    with pytest.raises(ValueError):
        MultiColonyACO(pb, NoExchangePolicy(), k=0)
    with pytest.raises(ValueError):
        MultiColonyACO(pb, NoExchangePolicy(), T=0)
    with pytest.raises(ValueError):
        MultiColonyACO(pb, NoExchangePolicy(), n_ants=0)
    with pytest.raises(ValueError):
        MultiColonyACO(pb, ShapleyPolicy(pb, k=3), k=4)
    algo = MultiColonyACO(pb, NoExchangePolicy(), n_ants=5)
    with pytest.raises(ValueError):
        algo.run(19)  # 4 colonies * 5 fourmis = 20 évaluations minimum


def test_reproductible_avec_la_meme_graine():
    pb = TSP.random(12, seed=8)
    a = _run(pb, ShapleyPolicy(pb), seed=3)
    b = _run(pb, ShapleyPolicy(pb), seed=3)
    assert a.best_score == b.best_score and a.curve == b.curve
    assert [r["W_C1"] for r in a.cycles] == [r["W_C1"] for r in b.cycles]


def test_memes_colonies_pour_toutes_les_variantes():
    """Avant le 1er cycle de coopération, les 3 variantes multi-colonies sont identiques."""
    pb = TSP.random(12, seed=9)
    kw = dict(n_ants=5, T=1000, seed=4)
    runs = [MultiColonyACO(pb, p, **kw).run(400) for p in
            (NoExchangePolicy(), UniformPolicy(), ShapleyPolicy(pb))]
    assert runs[0].curve == runs[1].curve == runs[2].curve


def test_sac_a_dos_et_variante_mono_colonie():
    pb = Knapsack(40, seed=1)
    r = _run(pb, ShapleyPolicy(pb), budget=1000)
    assert 0 < r.best_score <= pb.optimum and r.evaluations <= 1000
    s = run_single_colony(pb, 1000, n_ants=20, seed=0)
    assert 0 < s.best_score <= pb.optimum and s.evaluations <= 1000


def test_sauvegarde_csv(tmp_path):
    pb = TSP.random(10, seed=10)
    r = _run(pb, ShapleyPolicy(pb), budget=800)
    paths = save_result(r, str(tmp_path), pb.name)
    assert len(paths) == 3 and all(os.path.getsize(p) > 0 for p in paths)
    header = open(paths[1]).readline().strip().split(",")
    assert header[:4] == ["iteration", "evaluations", "best", "diversity"]
    assert "W_C1" in header and "W_C4" in header
