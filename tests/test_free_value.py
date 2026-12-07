import numpy as np
import pytest

from aco.multi import MultiColonyACO
from aco.policies import FreeShapleyPolicy, QualityAllocPolicy
from game.free_value import allocate_ants, free_coalition_values, jaccard_distance
from game.shapley import shapley_values


def test_jaccard_basic():
    assert jaccard_distance({1, 2}, {1, 2}) == 0.0
    assert jaccard_distance({1}, {2}) == 1.0
    assert jaccard_distance(set(), set()) == 0.0


def test_allocate_ants_sum_and_minimum():
    for w in ([0.25] * 4, [0.7, 0.1, 0.05, 0.15], [1, 0, 0, 0]):
        a = allocate_ants(w, 40, 2)
        assert sum(a) == 40 and min(a) >= 2 and len(a) == 4
    assert allocate_ants([1, 0, 0, 0], 40, 2) == [34, 2, 2, 2]
    with pytest.raises(ValueError):
        allocate_ants([0.5, 0.5], 3, 2)


def test_free_values_efficiency_and_ordering():
    keys = [{1, 2, 3}, {4, 5, 6}, {1, 2, 3}, {7, 8, 9}]
    v = free_coalition_values([-10.0, -12.0, -20.0, -11.0], keys, lam=0.5)
    assert set(v) == set(range(1, 16))
    assert all(0.0 <= x <= 1.0 for x in v.values())
    phi = shapley_values(v, 4)
    # la colonie 3 (pire score, solution identique à la 1) apporte le moins
    assert phi[2] == min(phi)
    # efficience : la somme des phi vaut v(grande coalition) - v(vide) = v(15)
    assert sum(phi) == pytest.approx(v[15], abs=1e-9)


def test_free_values_all_equal_gives_zero_quality():
    v = free_coalition_values([-5.0] * 4, [{1}, {1}, {1}, {1}], lam=0.5)
    assert all(x == 0.0 for x in v.values())


def test_policy_weights_sum_to_one_and_zero_cost():
    from problems.tsp import TSP
    pb = TSP.random(12, seed=1)
    pol = FreeShapleyPolicy(k=4, allocate=True)
    algo = MultiColonyACO(pb, pol, k=4, n_ants=4, T=3, seed=2)
    res = algo.run(240)
    assert res.overhead == 0 and res.estimation_evaluations == 0
    assert res.evaluations <= 240
    assert res.cycles and abs(sum(res.cycles[-1]["W_C%d" % i] for i in range(1, 5)) - 1) < 1e-9
    assert sum(c.n_ants for c in algo.colonies) == 16
    assert min(c.n_ants for c in algo.colonies) >= 2


def test_budget_never_exceeded_with_allocation():
    from problems.tsp import TSP
    pb = TSP.random(10, seed=3)
    for pol in (FreeShapleyPolicy(k=4, allocate=True), QualityAllocPolicy()):
        res = MultiColonyACO(pb, pol, k=4, n_ants=3, T=2, seed=0).run(100)
        assert res.evaluations <= 100
