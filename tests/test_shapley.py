"""Tests de game/shapley.py avec des jeux artificiels dont les résultats sont connus.

Lancer depuis la racine du projet : python -m pytest tests/ (ou : python tests/test_shapley.py)
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from game.shapley import (ShapleyWeighter, coalition_masks, members, normalize_values,
                          shapley_values, weights_from_shapley)

K = 4


def close(a, b, tol=1e-9):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def test_jeu_additif():
    w = [1.0, 2.0, 3.0, 4.0]
    v = {m: sum(w[i] for i in members(m, K)) for m in coalition_masks(K)}
    assert close(shapley_values(v, K), w)


def test_jeu_symetrique():
    v = {m: float(len(members(m, K)) ** 2) for m in coalition_masks(K)}
    phi = shapley_values(v, K)
    assert close(phi, [4.0] * K)


def test_joueur_nul():
    v = {m: float(len(members(m & 0b0111, K))) for m in coalition_masks(K)}
    assert abs(shapley_values(v, K)[3]) < 1e-12


def test_efficience():
    v = {m: (m * 37 % 11) / 10.0 for m in coalition_masks(K)}
    assert abs(sum(shapley_values(v, K)) - v[(1 << K) - 1]) < 1e-12


def test_jeu_de_gants():
    # v(S) = 1 si S contient le joueur 0 et au moins un autre joueur
    v = {m: (1.0 if (m & 1 and m > 1) else 0.0) for m in coalition_masks(K)}
    assert close(shapley_values(v, K), [0.75, 1 / 12, 1 / 12, 1 / 12])


def test_liste_et_dictionnaire_equivalents():
    table = [0.0] + [float(x) for x in range(1, 1 << K)]
    d = {m: table[m] for m in range(1, 1 << K)}
    assert close(shapley_values(table, K), shapley_values(d, K))


def test_entrees_invalides():
    for bad in ({1: 1.0}, [1.0] * 16, [0.0] * 15):
        try:
            shapley_values(bad, K)
        except ValueError:
            continue
        raise AssertionError("ValueError attendue")


def test_normalisation():
    n = normalize_values({m: -3.0 * m for m in coalition_masks(K)}, K)
    assert min(n.values()) == 0.0 and abs(max(n.values()) - 1.0) < 1e-9
    constant = normalize_values({m: 5.0 for m in coalition_masks(K)}, K)
    assert set(constant.values()) == {0.0}


def test_poids():
    w = weights_from_shapley([0.5, -0.2, 0.0, 0.1], w_min=0.05)
    assert abs(sum(w) - 1.0) < 1e-12 and min(w) > 0
    assert weights_from_shapley([0, 0, 0, 0], w_min=0.0) == [0.25] * 4


def test_poids_rejettent_entrees_vides_ou_non_finies():
    for values in ([], [float("nan"), 0.2], [float("inf"), 0.1]):
        try:
            weights_from_shapley(values)
        except ValueError:
            continue
        raise AssertionError("ValueError attendue")


def test_weighter_rejette_k_invalide():
    try:
        ShapleyWeighter(k=0)
    except ValueError:
        return
    raise AssertionError("ValueError attendue")


def test_weighter_lissage_et_historique():
    weighter = ShapleyWeighter(k=K, w_min=0.05, smoothing=0.5)
    v = {m: m / 15.0 for m in coalition_masks(K)}
    w1 = weighter.update(v, step=0)
    w2 = weighter.update({m: 1.0 - x for m, x in v.items()}, step=10)
    assert abs(sum(w1) - 1.0) < 1e-12 and abs(sum(w2) - 1.0) < 1e-12
    assert len(weighter.history) == 2 and weighter.history[1]["step"] == 10


def test_save_csv_cree_le_dossier():
    weighter = ShapleyWeighter(k=K)
    weighter.update({m: m / 15.0 for m in coalition_masks(K)})
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "results", "shapley_historique.csv")
        weighter.save_csv(path)
        assert os.path.getsize(path) > 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
