import numpy as np

from src.meta.ga import mutate, tournament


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
