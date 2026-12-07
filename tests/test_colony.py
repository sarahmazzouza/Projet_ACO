import unittest

import numpy as np

from aco.colony import AntColony
from tests.toy_problems import ToyKnapsack, ToyTSP


class TestColony(unittest.TestCase):
    def test_tsp_solution_valide(self):
        pb = ToyTSP(12)
        c = AntColony(pb, n_ants=8, seed=1)
        for _ in range(10):
            c.run_iteration()
        state = c.best.state
        self.assertEqual(sorted(state), list(range(12)))  # permutation
        self.assertAlmostEqual(c.best_score, pb.score(state))

    def test_knapsack_capacite(self):
        pb = ToyKnapsack(20)
        c = AntColony(pb, n_ants=8, seed=1)
        for _ in range(10):
            c.run_iteration()
        self.assertLessEqual(c.best.state[1], pb.cap)
        self.assertGreater(c.best_score, 0)

    def test_pheromones_bornes_et_mise_a_jour(self):
        c = AntColony(ToyTSP(10), n_ants=5, rho=0.3, seed=2)
        avant = c.export_pheromones()
        c.run_iteration()
        apres = c.export_pheromones()
        self.assertFalse(np.allclose(avant, apres))
        self.assertTrue((apres >= c.tau_min - 1e-12).all())
        self.assertTrue((apres <= c.tau_max + 1e-12).all())
        for _ in range(50):
            c.run_iteration()
        self.assertTrue((c.tau >= c.tau_min - 1e-12).all())
        self.assertTrue((c.tau <= c.tau_max + 1e-12).all())

    def test_meilleur_score_monotone(self):
        c = AntColony(ToyTSP(10), n_ants=5, seed=3)
        bests = [c.run_iteration()["best"] for _ in range(20)]
        self.assertTrue(all(b2 >= b1 for b1, b2 in zip(bests, bests[1:])))

    def test_export_import(self):
        a = AntColony(ToyTSP(10), seed=4)
        b = AntColony(ToyTSP(10), seed=5)
        a.run_iteration()
        exp = a.export_pheromones()
        exp[0, 0] = 99  # export = copie
        self.assertNotEqual(a.tau[0, 0], 99)
        b.import_pheromones(a.export_pheromones())
        np.testing.assert_allclose(a.tau, b.tau)
        b.import_pheromones(np.full((10, 10), 5.0))  # bornes réappliquées
        self.assertTrue((b.tau <= b.tau_max).all())
        with self.assertRaises(ValueError):
            b.import_pheromones(np.ones((3, 3)))

    def test_reproductible(self):
        r = []
        for _ in range(2):
            c = AntColony(ToyTSP(10), seed=7)
            for _ in range(10):
                c.run_iteration()
            r.append(c.best_score)
        self.assertEqual(r[0], r[1])

    def test_apprentissage_vs_aleatoire(self):
        pb = ToyTSP(15, seed=1)
        rng = np.random.default_rng(0)
        alea = np.mean([pb.score(tuple(rng.permutation(15))) for _ in range(200)])
        c = AntColony(pb, n_ants=10, seed=0)
        for _ in range(40):
            c.run_iteration()
        self.assertGreater(c.best_score, alea)

    def test_sample_scores_sans_effet(self):
        c = AntColony(ToyKnapsack(15), n_ants=5, seed=8)
        c.run_iteration()
        tau, best, ev = c.export_pheromones(), c.best_score, c.evaluations
        s = c.sample_scores(np.full(c.shape, 0.5), 6)
        self.assertEqual(len(s), 6)
        np.testing.assert_allclose(tau, c.tau)
        self.assertEqual((best, ev), (c.best_score, c.evaluations))
        self.assertEqual(c.estimation_evaluations, 6)

    def test_sample_one_sans_effet_et_reproductible(self):
        """[M3] sample_one : un seul score, aucun effet de bord, rng transmis."""
        c = AntColony(ToyTSP(10), n_ants=5, seed=9)
        c.run_iteration()
        tau, best = c.export_pheromones(), c.best_score
        ev, est = c.evaluations, c.estimation_evaluations
        s1 = c.sample_one(tau, np.random.default_rng(1), alpha=1.0, beta=2.0, exploration=0.0)
        s2 = c.sample_one(tau, np.random.default_rng(1), alpha=1.0, beta=2.0, exploration=0.0)
        self.assertIsInstance(s1, float)
        self.assertEqual(s1, s2)
        np.testing.assert_allclose(tau, c.tau)
        self.assertEqual((best, ev, est), (c.best_score, c.evaluations, c.estimation_evaluations))


if __name__ == "__main__":
    unittest.main()
