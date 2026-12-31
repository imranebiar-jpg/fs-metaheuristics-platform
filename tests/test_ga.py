import numpy as np
import pytest

from src.contract import contract_violations
from src.meta.ga import mutate, solve, tournament, two_point_crossover
from tests.conftest import make_problem


def test_tournament_favours_lowest_fitness():
    rng = np.random.default_rng(0)
    fitness = [0.9, 0.1, 0.5]
    picks = np.bincount([tournament(fitness, rng) for _ in range(3000)], minlength=3)
    assert picks[1] > picks[2] > picks[0]


def test_mutation_extremes():
    rng = np.random.default_rng(0)
    x = np.array([1, 0, 1, 0], dtype=np.int8)
    assert np.array_equal(mutate(x, 0.0, rng), x)
    assert np.array_equal(mutate(x, 1.0, rng), 1 - x)
    assert np.array_equal(x, [1, 0, 1, 0])      # l'entrée n'est pas modifiée


def test_mutation_rate():
    rng = np.random.default_rng(0)
    x = np.zeros(10_000, dtype=np.int8)
    assert 0.09 < mutate(x, 0.1, rng).mean() < 0.11


def test_crossover_preserves_parents_and_swaps_segment():
    rng = np.random.default_rng(42)
    p = np.zeros(10, dtype=np.int8)
    q = np.ones(10, dtype=np.int8)
    c1, c2 = two_point_crossover(p, q, rng)

    assert np.array_equal(p, np.zeros(10, dtype=np.int8))
    assert np.array_equal(q, np.ones(10, dtype=np.int8))
    assert c1.dtype == np.int8 and c2.dtype == np.int8
    assert np.array_equal(c1 + c2, np.ones(10, dtype=np.int8))
    assert 1 <= c1.sum() <= 9
    # Un seul bloc contigu de 1 dans c1 ( issu du segment [a:b] de q )
    transitions = np.count_nonzero(np.diff(np.concatenate(([0], c1, [0]))))
    assert transitions == 2


def test_crossover_small_lengths():
    rng = np.random.default_rng(0)
    c1, c2 = two_point_crossover([1], [0], rng)
    assert np.array_equal(c1, [1]) and np.array_equal(c2, [0])

    c1, c2 = two_point_crossover([1, 0], [0, 1], rng)
    assert np.array_equal(c1, [1, 1]) and np.array_equal(c2, [0, 0])

    with pytest.raises(ValueError, match="même taille"):
        two_point_crossover([1, 0], [1], rng)


def test_solve_respects_contract_and_budget():
    problem = make_problem()
    result = solve(problem, seed=7, max_evals=50, pop_size=12)

    assert contract_violations(result, problem) == []
    assert result["evaluations"] == 50
    assert len(result["history"]) == 50
    assert result["history"][-1] <= result["history"][0]


def test_solve_budget_smaller_than_population():
    problem = make_problem()
    result = solve(problem, seed=3, max_evals=8, pop_size=30)

    assert contract_violations(result, problem) == []
    assert result["evaluations"] == 8
    assert len(result["history"]) == 8


def test_solve_is_reproducible():
    a = solve(make_problem(), seed=12, max_evals=45)
    b = solve(make_problem(), seed=12, max_evals=45)

    np.testing.assert_array_equal(a["best_solution"], b["best_solution"])
    assert a["best_fitness"] == b["best_fitness"]
    assert a["history"] == b["history"]


def test_solve_repairs_empty_offspring():
    problem = make_problem()
    # pm=1.0 inverse systématiquement chaque bit sans jamais lever EmptySolutionError
    result = solve(problem, seed=0, max_evals=30, pop_size=10, pm=1.0)
    assert contract_violations(result, problem) == []


@pytest.mark.parametrize("kwargs", [
    {"max_evals": 0},
    {"pop_size": 0},
    {"tournament_size": 0},
    {"pc": 1.5},
    {"pm": -0.1},
    {"elitism": 1.0},
])
def test_solve_validates_parameters(kwargs):
    with pytest.raises(ValueError):
        solve(make_problem(), seed=0, **kwargs)
