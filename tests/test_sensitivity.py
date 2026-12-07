"""Tests du script d'étude de sensibilité."""
import os

import pytest

from main import build_problem
from run_sensitivity import parse_args


def test_sensitivity_accepte_une_instance_knapsack_csv():
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "knapsack_instances", "knap_uncorrelated_n50_seed7.csv"
    )
    args = parse_args([
        "--problem", "knapsack", "--knapsack-file", path,
        "--runs", "1", "--budget", "1000", "--mu-values", "0.2",
        "--T-values", "10", "--m-s-values", "5", "--smoothing-values", "0.5",
        "--w-min-values", "0.05",
    ])
    problem = build_problem(args)
    assert problem.n == 50
    assert problem.name == "knap_uncorrelated_n50_seed7"


def test_sensitivity_refuse_fichier_inexistant():
    with pytest.raises(SystemExit):
        parse_args([
            "--problem", "knapsack", "--knapsack-file", "missing.csv",
            "--mu-values", "0.2", "--T-values", "10", "--m-s-values", "5",
            "--smoothing-values", "0.5", "--w-min-values", "0.05",
        ])
