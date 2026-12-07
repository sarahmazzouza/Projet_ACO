"""Tests des validations et de la reprise des résultats dans main.py."""
import csv

import pytest

from main import merge_run_rows, parse_args, validate_args


def test_validate_args_accepts_parallel_and_profile_options():
    args = parse_args([
        "--problem", "knapsack", "--n", "50", "--runs", "2",
        "--workers", "2", "--profile-set", "moderate",
    ])
    validate_args(args)
    assert args.workers == 2
    assert args.profile_set == "moderate"


def test_validate_args_rejects_invalid_workers():
    with pytest.raises(SystemExit):
        parse_args(["--workers", "0"])


def test_merge_run_rows_keeps_old_seeds_and_replaces_same_seed(tmp_path):
    path = tmp_path / "runs_mini_shapley.csv"
    fields = ["variant", "seed", "objective_value"]
    merge_run_rows(str(path), [
        {"variant": "shapley", "seed": 0, "objective_value": 10},
        {"variant": "shapley", "seed": 1, "objective_value": 11},
    ], fields)
    merge_run_rows(str(path), [
        {"variant": "shapley", "seed": 1, "objective_value": 9},
        {"variant": "shapley", "seed": 2, "objective_value": 8},
    ], fields)
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["seed"]) for row in rows] == [0, 1, 2]
    assert float(rows[1]["objective_value"]) == 9


def test_parse_args_accepts_knapsack_file(tmp_path):
    csv_path = tmp_path / "knapsack.csv"
    csv_path.write_text(
        "item,weight,value,capacity,kind,instance_seed\n"
        "0,2,10,3,uncorrelated,7\n"
        "1,3,15,3,uncorrelated,7\n",
        encoding="utf-8"
    )
    from main import build_problem
    args = parse_args(["--problem", "knapsack", "--knapsack-file", str(csv_path)])
    pb = build_problem(args)
    assert pb.n == 2 and pb.cap == 3 and pb.optimum == 15


def test_validate_args_rejects_knapsack_file_for_tsp(tmp_path):
    csv_path = tmp_path / "knapsack.csv"
    csv_path.write_text("item,weight,value,capacity,kind\n0,2,10,2,uncorrelated\n")
    with pytest.raises(SystemExit):
        parse_args(["--problem", "tsp", "--knapsack-file", str(csv_path)])
