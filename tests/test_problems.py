"""Tests de problems/tsp.py et problems/knapsack.py."""
import itertools
import os

import numpy as np
import pytest

from aco.colony import AntColony
from problems.knapsack import Knapsack
from problems.tsp import TSP, distance_matrix, parse_tsplib


def _write_tsp(tmp_path, coords, wtype="EUC_2D", name="mini"):
    lines = ["NAME: %s" % name, "TYPE: TSP", "DIMENSION: %d" % len(coords),
             "EDGE_WEIGHT_TYPE: %s" % wtype, "NODE_COORD_SECTION"]
    lines += ["%d %s %s" % (i + 1, x, y) for i, (x, y) in enumerate(coords)]
    lines.append("EOF")
    path = os.path.join(str(tmp_path), name + ".tsp")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


# ------------------------------------------------------------------ TSP
def test_parse_tsplib_et_longueur_fermee(tmp_path):
    path = _write_tsp(tmp_path, [(0, 0), (3, 0), (3, 4), (0, 4)])
    name, coords, wtype = parse_tsplib(path)
    assert name == "mini" and coords.shape == (4, 2) and wtype == "EUC_2D"
    pb = TSP.from_file(path)
    tour = (0, 1, 2, 3)
    # 3 + 4 + 3 + 4 : le retour 3 -> 0 est COMPTÉ
    assert pb.length((tour, frozenset(tour))) == 14.0


def test_arrondi_nint():
    coords = np.array([[0.0, 0.0], [1.5, 2.0]])      # distance exacte 2.5 -> nint = 3
    assert distance_matrix(coords)[0, 1] == 3.0


def test_berlin52_si_present():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "berlin52.tsp")
    if not os.path.exists(path):
        pytest.skip("instance berlin52.tsp non fournie dans data/")
    pb = TSP.from_file(path)
    opt = [1, 49, 32, 45, 19, 41, 8, 9, 10, 43, 33, 51, 11, 52, 14, 13, 47, 26, 27, 28, 12,
           25, 4, 6, 15, 5, 24, 48, 38, 37, 40, 39, 36, 35, 34, 44, 46, 16, 29, 50, 20, 23,
           30, 2, 7, 42, 21, 17, 3, 18, 31, 22]
    tour = tuple(i - 1 for i in opt)
    assert pb.length((tour, frozenset(tour))) == 7542 == pb.optimum


def test_cle_symetrique_et_arete_de_retour():
    pb = TSP.random(8, seed=1)
    st = ((3, 5), frozenset((3, 5)))
    assert pb.pheromone_key(st, 2) == pb.pheromone_key(((3, 2), frozenset((3, 2))), 5)
    assert pb.pheromone_key(st, 2) == (2, 5)
    assert pb.pheromone_key(((5,), frozenset((5,))), 2) == (2, 5)
    assert pb.pheromone_key(((2,), frozenset((2,))), 5) == (2, 5)
    mask = pb.pheromone_mask()
    assert mask.shape == (8, 8)
    assert int(mask.sum()) == 8 * 7 // 2
    assert mask[2, 5] and not mask[5, 2] and not mask[2, 2]
    full = (tuple(range(8)), frozenset(range(8)))
    assert pb.terminal_pheromone_keys(full) == [(0, 7)]


def test_la_colonie_renforce_toute_la_tournee_y_compris_le_retour():
    """Les clés d'une solution = exactement les n arêtes de la tournée fermée."""
    pb = TSP.random(10, seed=2)
    c = AntColony(pb, n_ants=3, seed=0)
    sol = c._construct(c.tau)
    tour = pb.tour_of(sol.state)
    edges = {tuple(sorted((a, b))) for a, b in zip(tour, tour[1:] + tour[:1])}
    assert len(sol.keys) == 10 and set(sol.keys) == edges
    assert sol.score == -pb.length(sol.state)


def test_solution_est_une_permutation():
    pb = TSP.random(12, seed=3)
    c = AntColony(pb, n_ants=5, seed=1)
    for _ in range(5):
        c.run_iteration()
    assert sorted(pb.tour_of(c.best.state)) == list(range(12))


# ------------------------------------------------------------------ Sac à dos
def _brute_force(pb):
    best = 0
    for r in range(pb.n + 1):
        for combo in itertools.combinations(range(pb.n), r):
            if sum(pb.w[i] for i in combo) <= pb.cap:
                best = max(best, sum(pb.v[i] for i in combo))
    return best


def test_optimum_dp_egal_force_brute():
    for kind in ("uncorrelated", "correlated"):
        pb = Knapsack(12, seed=4, kind=kind)
        assert pb.optimum == _brute_force(pb)


def test_knapsack_respecte_la_capacite_et_reste_sous_l_optimum():
    pb = Knapsack(30, seed=5)
    c = AntColony(pb, n_ants=8, seed=2)
    for _ in range(15):
        c.run_iteration()
    taken, weight, value = c.best.state
    assert weight <= pb.cap and value == sum(int(pb.v[i]) for i in taken)
    assert 0 < c.best_score <= pb.optimum


def test_instances_reproductibles():
    a, b = Knapsack(20, seed=9), Knapsack(20, seed=9)
    assert (a.w == b.w).all() and (a.v == b.v).all() and a.cap == b.cap


def test_instances_tsplib_eil51_et_st70_si_present():
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    expected = {"eil51.tsp": (51, 426), "st70.tsp": (70, 675)}
    for filename, (dimension, optimum) in expected.items():
        path = os.path.join(root, filename)
        if not os.path.exists(path):
            pytest.skip("instance %s non fournie dans data/" % filename)
        pb = TSP.from_file(path)
        assert pb.n == dimension
        assert pb.optimum == optimum
        assert pb.d.shape == (dimension, dimension)


def test_terminal_pheromone_keys_refuse_tour_incomplete():
    pb = TSP.random(5, seed=1)
    with pytest.raises(ValueError):
        pb.terminal_pheromone_keys(((0, 1), frozenset((0, 1))))


def test_knapsack_valide_les_donnees_et_refuse_action_infeasible():
    with pytest.raises(ValueError):
        Knapsack(0)
    with pytest.raises(ValueError):
        Knapsack(5, capacity_ratio=0)
    with pytest.raises(ValueError):
        Knapsack(3, weights=[2, 3, 4], values=[10, 20])
    pb = Knapsack(3, weights=[2, 3, 4], values=[10, 20, 30], capacity_ratio=0.34)
    state = pb.initial_state(np.random.default_rng(0))
    with pytest.raises(ValueError):
        pb.step(state, 2)  # poids 4 > capacité 3



def test_instances_knapsack_csv_fournies_et_chargees():
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "knapsack_instances")
    for kind in ("uncorrelated", "correlated"):
        for n in (50, 100, 200):
            path = os.path.join(root, "knap_%s_n%d_seed7.csv" % (kind, n))
            assert os.path.isfile(path)
            loaded = Knapsack.from_file(path)
            generated = Knapsack(n=n, seed=7, kind=kind)
            assert loaded.n == n
            assert loaded.kind == kind
            assert np.array_equal(loaded.w, generated.w)
            assert np.array_equal(loaded.v, generated.v)
            assert loaded.cap == generated.cap
            assert loaded.optimum == generated.optimum
