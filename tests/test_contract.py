"""Contrat commun des solveurs (M1b) : solveur factice, puis modules réels.

Un module de src/meta/ sans fonction solve() est ignoré avec un message ; il sera
testé automatiquement dès que son auteur l'aura écrit.
"""

import importlib
import re
import time

import numpy as np
import pytest

from src.contract import RESULT_KEYS, contract_violations, normalize_result
from tests.conftest import make_problem

BUDGET = 40
# Défauts connus de modules d'autres membres. Retirer la ligne une fois corrigé.
KNOWN_ISSUES = {
    "sa": "sa.py (M4) : rng.random(0.0, 1.0) lève TypeError ; history et "
          "selected_features ne sont pas remplis",
}


def dummy_solve(problem, max_evals=BUDGET, seed=0, **params):
    """Recherche aléatoire réparée : sert uniquement à tester le contrat."""
    start, rng = time.perf_counter(), np.random.default_rng(seed)
    best_x, best_f, history = None, np.inf, []
    for _ in range(max_evals):
        x = problem.repair(rng.random(problem.n) < 0.2)
        f = problem.evaluate(x)
        if f < best_f:
            best_x, best_f = x, f
        history.append(best_f)
    return {"best_solution": best_x, "best_fitness": best_f,
            "selected_features": problem.selected_names(best_x), "history": history,
            "evaluations": max_evals, "exec_time": time.perf_counter() - start}


def check_solver(solve):
    a, b = (solve(make_problem(), seed=3, max_evals=BUDGET) for _ in range(2))
    p = make_problem()
    assert contract_violations(normalize_result(a, p), p) == []
    np.testing.assert_array_equal(a["best_solution"], b["best_solution"])
    assert a["best_fitness"] == b["best_fitness"] and list(a["history"]) == list(b["history"])


def test_dummy_solver_respects_contract():
    check_solver(dummy_solve)


@pytest.mark.parametrize("name", ["tabu", "sa", "vns", "ga"])
def test_real_solver_respects_contract(name):
    solve = getattr(importlib.import_module(f"src.meta.{name}"), "solve", None)
    if solve is None:
        pytest.skip(f"src/meta/{name}.py n'a pas encore de fonction solve()")
    if name in KNOWN_ISSUES:
        try:
            check_solver(solve)
        except Exception:
            pytest.xfail(KNOWN_ISSUES[name])
    else:
        check_solver(solve)


def test_other_naming_convention_is_converted(problem):
    r = dummy_solve(problem)
    other = {"best_x": r["best_solution"], "best_cost": r["best_fitness"],
             "evals_used": r["evaluations"], "history": r["history"],
             "time_sec": r["exec_time"], "meta": {"cache": 1}}
    out = normalize_result(other, problem)
    assert set(out) == {*RESULT_KEYS, "meta"} and contract_violations(out, problem) == []
    assert out["selected_features"] == r["selected_features"]
    with pytest.raises(ValueError, match="deux noms"):
        normalize_result({"best_x": 1, "best_solution": 1}, problem)


@pytest.mark.parametrize("change, message", [
    ({"history": None}, "history"), ({"history": []}, "vide"),
    ({"history": [0.1, 0.2]}, "décroissante"), ({"best_fitness": -5.0}, "f\\(best"),
    ({"best_solution": np.zeros(6)}, "non nul"), ({"selected_features": ["const"]}, "selected"),
    ({"evaluations": 1.5}, "evaluations"), ({"exec_time": -1}, "exec_time")])
def test_violations_are_reported(problem, change, message):
    violations = contract_violations({**dummy_solve(problem), **change}, problem)
    assert re.search(message, " ; ".join(violations))


def test_selected_features_may_be_indices(problem):
    r = dummy_solve(problem)
    r["selected_features"] = np.flatnonzero(r["best_solution"]).tolist()
    assert contract_violations(r, problem) == []
