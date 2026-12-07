"""Tests de game/coalition_value.py avec un sampler jouet (pas d'ACO nécessaire).

Lancer depuis la racine du projet : python -m pytest tests/ (ou : python tests/test_coalition_value.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from game.coalition_value import (coalition_values, cycle_weights, evaluations_per_cycle,
                                  mean_pheromone, scale_pheromone)
from game.shapley import ShapleyWeighter, shapley_values


def toy_sampler(tau, rng):
    """Score jouet : meilleur quand la phéromone est concentrée, plus un bruit gaussien."""
    return float(tau.max() / tau.sum() + 0.05 * rng.normal())


def toy_pheromones():
    out = []
    for peak in (4.0, 3.0, 2.0, 1.0):
        tau = np.ones((6, 6))
        tau[0, 1] = peak
        out.append(tau)
    return out


def test_nombre_d_evaluations():
    assert evaluations_per_cycle(4, 5) == 75
    cv = coalition_values(toy_pheromones(), toy_sampler, m_s=5, seed=1)
    assert cv.n_evaluations == 75 and len(cv.raw) == 15 and len(cv.normalized) == 15


def test_reproductible_avec_meme_graine():
    a = coalition_values(toy_pheromones(), toy_sampler, 5, seed=7).raw
    b = coalition_values(toy_pheromones(), toy_sampler, 5, seed=7).raw
    assert a == b


def test_remise_a_l_echelle():
    big, small = np.full((3, 3), 100.0), np.full((3, 3), 1.0)
    assert scale_pheromone(big).max() == 1.0
    assert np.allclose(mean_pheromone([big, small], mask=0b11), 1.0)


def test_cycle_weights():
    weighter = ShapleyWeighter(k=4, w_min=0.05, smoothing=0.5)
    poids, n_eval = cycle_weights(weighter, toy_pheromones(), toy_sampler, m_s=5, seed=3, step=0)
    assert abs(sum(poids) - 1.0) < 1e-12 and n_eval == 75 and min(poids) >= 0.05 / 1.2


def test_nombre_de_pheromones_incoherent():
    weighter = ShapleyWeighter(k=3)
    try:
        cycle_weights(weighter, toy_pheromones(), toy_sampler)
    except ValueError:
        return
    raise AssertionError("ValueError attendue")


def test_nombres_aleatoires_communs_reduisent_le_bruit():
    """Vérifie sur le problème jouet l'affirmation du docstring (à revérifier avec le vrai ACO)."""
    pher = toy_pheromones()

    def phi_std(common):
        phis = []
        for seed in range(60):
            cv = coalition_values(pher, toy_sampler, m_s=5, seed=seed,
                                  common_random_numbers=common)
            phis.append(shapley_values(cv.normalized, 4))
        return float(np.mean(np.std(np.array(phis), axis=0)))

    assert phi_std(True) < phi_std(False)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
