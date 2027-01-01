import itertools

import numpy as np
import pytest

from src.meta.vns import shake, solve
from tests.conftest import make_problem


def test_shake_flips_exactly_k_bits():
    x = np.array([1, 0, 1, 0, 0], dtype=np.int8)
    y = shake(x, 3, np.random.default_rng(0))
    assert np.sum(x != y) == 3
    assert np.array_equal(x, [1, 0, 1, 0, 0])      # l'entrée n'est pas modifiée


@pytest.mark.parametrize("init", ["greedy", "random"])
@pytest.mark.parametrize("budget", [1, 7, 200])
def test_budget_is_respected(init, budget):
    result = solve(make_problem(), seed=1, max_evals=budget, init=init)
    assert result["evaluations"] == budget == len(result["history"])


def test_finds_optimum_on_small_problem():
    problem = make_problem()                       # 6 variables : 63 solutions
    optimum = min(problem.evaluate(np.array(bits))
                  for bits in itertools.product((0, 1), repeat=problem.n) if any(bits))
    assert solve(make_problem(), seed=0)["best_fitness"] == pytest.approx(optimum)
