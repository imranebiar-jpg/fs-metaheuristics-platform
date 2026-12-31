"""Heuristiques constructives : solutions de départ pour les solveurs (tâche C2).
"""

import numpy as np

DENSITY_MIN = 0.2
DENSITY_MAX = 0.5


def random_controlled(problem, rng, p_min=DENSITY_MIN, p_max=DENSITY_MAX):
    p = rng.uniform(p_min, p_max)
    x = (rng.random(problem.n) < p).astype(np.int8)
    return problem.repair(x)


def greedy_forward(problem, evaluate=None, max_evals=None, patience=1):
    if patience < 1:
        raise ValueError("patience doit être supérieur ou égal à 1.")
    evaluate = evaluate or problem.evaluate
    order = np.argsort(-np.asarray(problem.relevance), kind="stable")

    x = np.zeros(problem.n, dtype=np.int8)
    x[order[0]] = 1
    best_f = evaluate(x)
    used, failures = 1, 0

    for j in order[1:]:
        if max_evals is not None and used >= max_evals:
            break
        candidate = x.copy()
        candidate[j] = 1
        f = evaluate(candidate)
        used += 1
        if f < best_f:
            x, best_f, failures = candidate, f, 0
        else:
            failures += 1
            if failures >= patience:
                break
    return x