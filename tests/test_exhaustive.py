"""Tests de src/exhaustive.py (M1e) sur un problème synthétique à 6 variables."""

import itertools
import json

import numpy as np
import pytest

from src import exhaustive
from src.exhaustive import best_row, enumerate_subsets, mask_to_vector, summarize, write_outputs
from tests.conftest import make_problem


def test_mask_to_vector():
    assert mask_to_vector(0b000101, 6).tolist() == [1, 0, 1, 0, 0, 0]
    assert len({tuple(mask_to_vector(m, 6)) for m in range(1, 64)}) == 63


def test_finds_the_true_minimum(tmp_path):
    p, reference = make_problem(), make_problem()
    table, elapsed = enumerate_subsets(p, tmp_path)
    assert len(table) == 63 == p.unique_evaluations and elapsed > 0
    costs = {x: reference.evaluate(x) for x in itertools.product((0, 1), repeat=6) if any(x)}
    assert best_row(table)["cost"] == min(costs.values())
    for row in table.itertuples():                           # aller-retour exact par le CSV
        assert row.cost == costs[tuple(map(int, row.vector))]

    s = summarize(p, table, elapsed, compare=[["a", "b"]])
    assert s["f_star"] == min(costs.values()) and s["total_evaluated_subsets"] == 63
    assert s["best_features"] == p.selected_names(s["best_vector"])
    compared = s["compared_solutions"][0]
    assert compared["cost"] == costs[(1, 1, 0, 0, 0, 0)]
    assert compared["rank"] == 1 + sum(c < compared["cost"] for c in costs.values())
    write_outputs(s, table, p.feature_names, tmp_path)
    assert json.loads((tmp_path / "fstar.json").read_text()) == {"synthetic": s["f_star"]}


def test_interrupted_run_resumes_to_the_same_file(tmp_path, monkeypatch):
    enumerate_subsets(make_problem(), tmp_path / "full", chunk_size=10)
    full = (tmp_path / "full" / "evaluations.csv").read_text()

    compute = exhaustive.evaluate_range

    def fails_at_30(problem, start, stop):
        if start > 30:
            raise KeyboardInterrupt
        return compute(problem, start, stop)

    monkeypatch.setattr(exhaustive, "evaluate_range", fails_at_30)
    with pytest.raises(KeyboardInterrupt):
        enumerate_subsets(make_problem(), tmp_path / "cut", chunk_size=10)
    monkeypatch.setattr(exhaustive, "evaluate_range", compute)
    path = tmp_path / "cut" / "evaluations.csv"
    path.write_text(path.read_text() + "31,1111")            # dernière ligne tronquée

    resumed = make_problem()
    enumerate_subsets(resumed, tmp_path / "cut", chunk_size=10)
    assert resumed.unique_evaluations == 33                  # 63 - 30 déjà écrits
    assert path.read_text() == full


def test_parallel_run_is_identical(tmp_path):
    enumerate_subsets(make_problem(), tmp_path / "1", jobs=1)
    enumerate_subsets(make_problem(), tmp_path / "2", jobs=2, chunk_size=7)
    a, b = ((tmp_path / d / "evaluations.csv").read_text() for d in "12")
    assert a == b


def test_other_configuration_is_not_mixed(tmp_path):
    enumerate_subsets(make_problem(), tmp_path)
    with pytest.raises(RuntimeError, match="--restart"):
        enumerate_subsets(make_problem(metric="f1_macro"), tmp_path)
    table, _ = enumerate_subsets(make_problem(metric="f1_macro"), tmp_path, restart=True)
    assert len(table) == 63


def test_partial_or_budgeted_runs_are_refused(tmp_path):
    p = make_problem()
    table, elapsed = enumerate_subsets(p, tmp_path)
    with pytest.raises(ValueError, match="incomplète"):
        summarize(p, table.iloc[:-1], elapsed)
    with pytest.raises(ValueError, match="budget"):
        enumerate_subsets(make_problem(max_unique_evaluations=10), tmp_path / "b")


def test_large_instances_are_refused(tmp_path, data_dir):
    from src.problem import load_problem
    with pytest.raises(ValueError, match="refusée"):
        enumerate_subsets(load_problem("cervical_sb"), tmp_path)


def test_ties_prefer_fewer_features(tmp_path):
    table, _ = enumerate_subsets(make_problem(), tmp_path)
    table["cost"] = np.where(table["mask"].isin([3, 4, 8]), 0.0, 1.0)
    assert best_row(table)["mask"] == 4
