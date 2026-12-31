"""Test d'exécution de la recherche tabou sur le problème synthétique du projet."""

import numpy as np

from src.contract import contract_violations
from src.meta.tabu import solve
from tests.conftest import make_problem


def test_tabu_runs_and_returns_valid_result():
    problem = make_problem()
    result = solve(problem, max_evals=100, seed=3)

    assert result["evaluations"] <= 100
    assert result["best_solution"] is not None
    assert contract_violations(result, problem) == []

    print("Fitness :", result["best_fitness"])
    print("Variables de départ :", problem.feature_names)
    print("Variables retenues :", result["selected_features"])
    print("Évaluations :", result["evaluations"])
