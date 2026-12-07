"""Tests des politiques d'échange et des deux contrôles expérimentaux."""
import numpy as np

from aco.multi import MultiColonyACO
from aco.policies import (
    QualityProportionalPolicy,
    RandomDirichletPolicy,
    ShapleyPolicy,
)
from problems.tsp import TSP


def test_random_dirichlet_weights_are_positive_and_normalized():
    policy = RandomDirichletPolicy()
    weights, evaluations = policy.weights([object(), object(), object()],
                                          np.random.default_rng(12))
    assert evaluations == 0
    assert len(weights) == 3
    assert all(weight > 0 for weight in weights)
    assert np.isclose(sum(weights), 1.0)


def test_quality_weights_favor_highest_best_score():
    class Colony:
        def __init__(self, score):
            self.best_score = score

    weights, evaluations = QualityProportionalPolicy().weights(
        [Colony(-100), Colony(-80), Colony(-90)], np.random.default_rng(0)
    )
    assert evaluations == 0
    assert weights[1] > weights[2] > weights[0]
    assert np.isclose(sum(weights), 1.0)


def test_shapley_free_separates_actual_and_budgeted_evaluations():
    problem = TSP.random(5, seed=7)
    policy = ShapleyPolicy(problem, k=2, m_s=2, charge_evaluations=False)
    algorithm = MultiColonyACO(problem, policy, k=2, n_ants=1, T=1, seed=4)
    result = algorithm.run(budget=20)
    assert result.evaluations == 20
    assert result.overhead == 0
    assert result.estimation_evaluations > 0
    assert result.estimation_evaluations > result.overhead


def test_shapley_budgeted_counts_actual_estimation_cost():
    problem = TSP.random(5, seed=8)
    policy = ShapleyPolicy(problem, k=2, m_s=2, charge_evaluations=True)
    algorithm = MultiColonyACO(problem, policy, k=2, n_ants=1, T=1, seed=5)
    result = algorithm.run(budget=20)
    assert result.evaluations <= 20
    assert result.overhead == result.estimation_evaluations
