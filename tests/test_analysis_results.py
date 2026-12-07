"""Tests de l'agrégation, des statistiques appariées et des figures."""
import csv

from analyze_results import analyze, build_wilcoxon_rows, holm_adjust


def _write(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_holm_adjust_preserve_order_and_controls_familywise_error():
    assert holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_analyze_uses_optimum_per_instance_and_creates_statistical_outputs(tmp_path):
    # Deux instances TSP avec deux optima distincts : pas de valeur globale partagée.
    fixtures = {
        "berlin52": 7542,
        "eil51": 426,
    }
    variants = ("shapley", "shapley_free", "uniform", "single", "no_exchange")
    for instance, optimum in fixtures.items():
        for variant in variants:
            run_rows = []
            for seed in range(6):
                if variant == "shapley":
                    final = optimum * 1.01 + seed * 0.1
                else:
                    final = optimum * 1.03 + seed * 0.1
                # TSP score = -longueur ; deux points, évaluations strictement croissantes.
                _write(tmp_path / (f"{variant}_{instance}_s{seed}_curve.csv"), [
                    {"evaluations": 40, "best": -final - 100},
                    {"evaluations": 80, "best": -final},
                ])
                run_rows.append({
                    "variant": variant, "problem": "tsp", "instance": instance,
                    "seed": seed, "optimum": optimum, "objective_value": final,
                })
            _write(tmp_path / (f"runs_{instance}_{variant}.csv"), run_rows)

    output = tmp_path / "analysis"
    summary = analyze(str(tmp_path), str(output), do_wilcoxon=True, do_figures=True)
    gaps = {row["instance"]: row["mean_gap_percent"] for row in summary
            if row["variant"] == "shapley"}
    assert abs(gaps["berlin52"] - 1.0033) < 0.001
    assert abs(gaps["eil51"] - 1.0587) < 0.001
    assert (output / "wilcoxon_tests.csv").exists()
    assert (output / "fig_convergence_berlin52.png").exists()
    assert (output / "fig_boxplot_eil51.png").exists()


def test_wilcoxon_indique_direction_et_medianes():
    metrics = {
        "mini": {
            "problem": "tsp",
            "values": {
                "shapley": {0: 95, 1: 94, 2: 93, 3: 96, 4: 92},
                "uniform": {0: 100, 1: 100, 2: 100, 3: 100, 4: 100},
            },
        }
    }
    rows = build_wilcoxon_rows(metrics)
    assert len(rows) == 1
    assert rows[0]["direction"] == "shapley_better"
    assert rows[0]["median_difference_shapley_minus_baseline"] < 0
    assert "p_value_holm" in rows[0]
