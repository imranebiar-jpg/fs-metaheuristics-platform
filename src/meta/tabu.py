"""Recherche tabou avec aspiration et diversification après stagnation."""

import time
from collections import deque

import numpy as np

from src.constructive import greedy_forward, random_controlled


def solve(problem, max_evals=500, seed=0, tabu_size=None, init="greedy",
          stagnation=None):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = problem.n
    tabu_size = tabu_size if tabu_size is not None else max(5, n // 4)
    stagnation = stagnation if stagnation is not None else max(10, n // 2)
    if max_evals < 1:
        raise ValueError("max_evals doit être supérieur ou égal à 1.")
    if tabu_size < 1:
        raise ValueError("tabu_size doit être supérieur ou égal à 1.")
    if stagnation < 1:
        raise ValueError("stagnation doit être supérieur ou égal à 1.")

    evals = 0
    history = []
    best_f, best_x = float("inf"), None

    def evaluate(x):
        nonlocal evals, best_f, best_x
        f = problem.evaluate(x)
        evals += 1
        if f < best_f:
            best_f, best_x = f, x.copy()
        history.append(best_f)
        return f

    if init == "greedy":
        x = greedy_forward(problem, evaluate=evaluate, max_evals=max_evals).astype(int)
    elif init == "random":
        x = random_controlled(problem, rng).astype(int)
        evaluate(x)
    else:
        raise ValueError(f"init doit valoir 'greedy' ou 'random', pas {init!r}.")

    tabu = deque(maxlen=tabu_size)
    cycles_without_improvement = 0

    while evals < max_evals:
        previous_best = best_f
        move_i, move_f = None, float("inf")
        for i in range(n):
            if evals >= max_evals:
                break
            y = x.copy()
            y[i] = 1 - y[i]
            if y.sum() == 0:
                continue
            f = evaluate(y)
            # Un mouvement tabou reste admissible s'il bat le record global.
            if i in tabu and f >= best_f:
                continue
            if f < move_f:
                move_i, move_f = i, f

        if move_i is None:
            break

        x[move_i] = 1 - x[move_i]
        tabu.append(move_i)
        if best_f < previous_best:
            cycles_without_improvement = 0
        else:
            cycles_without_improvement += 1

        if cycles_without_improvement >= stagnation and evals < max_evals:
            # Redémarrage depuis un sous-ensemble aléatoire contrôlé.
            x = random_controlled(problem, rng).astype(int)
            tabu.clear()
            cycles_without_improvement = 0
            evaluate(x)

    names = problem.feature_names
    selected = ([names[i] for i in np.flatnonzero(best_x)] if names is not None
                else [int(i) for i in np.flatnonzero(best_x)])
    return {
        "best_solution": best_x,
        "best_fitness": float(best_f),
        "selected_features": selected,
        "history": history,
        "evaluations": evals,
        "exec_time": time.perf_counter() - t0,
    }
