"""Recherche à Voisinage Variable (VNS / RVV).

Voisinage N_k : les solutions obtenues en inversant k bits.
À chaque itération :
1. perturbation (shaking) : un voisin aléatoire dans N_k ;
2. recherche locale 1-flip (première amélioration) à partir de ce voisin ;
3. si le résultat est meilleur, on s'y déplace et k revient à 1,
   sinon k augmente (puis revient à 1 après k_max).
"""

import time

import numpy as np

from src.constructive import greedy_forward, random_controlled


def shake(x, k, rng):
    """Copie de x avec k bits distincts, tirés au hasard, inversés."""
    y = x.copy()
    flipped = rng.choice(len(x), size=k, replace=False)
    y[flipped] = 1 - y[flipped]
    return y


def solve(problem, seed=0, max_evals=500, k_max=3, init="greedy"):
    """Minimise problem.evaluate(x) en au plus `max_evals` appels."""
    if max_evals < 1:
        raise ValueError("max_evals doit être supérieur ou égal à 1.")
    if k_max < 1:
        raise ValueError("k_max doit être supérieur ou égal à 1.")
    if init not in ("greedy", "random"):
        raise ValueError(f"init doit valoir 'greedy' ou 'random', pas {init!r}.")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = problem.n
    k_max = min(k_max, n)

    evals = 0
    history = []
    best_x, best_f = None, float("inf")

    def evaluate(x):
        nonlocal evals, best_x, best_f
        f = float(problem.evaluate(x))
        evals += 1
        if f < best_f:
            best_x, best_f = x.copy(), f
        history.append(best_f)
        return f

    def local_search(x, f):
        improved = True
        while improved and evals < max_evals:
            improved = False
            for i in rng.permutation(n):          # ordre aléatoire
                if evals >= max_evals:
                    break
                y = x.copy()
                y[i] = 1 - y[i]
                if not y.any():                   # solution vide interdite
                    continue
                f_y = evaluate(y)
                if f_y < f:                       # première amélioration
                    x, f, improved = y, f_y, True
                    break
        return x, f

    if init == "greedy":
        x = greedy_forward(problem, evaluate=evaluate, max_evals=max_evals)
        f = best_f
    else:
        x = random_controlled(problem, rng)
        f = evaluate(x)
    x, f = local_search(x, f)

    k = 1
    while evals < max_evals:
        y = problem.repair(shake(x, k, rng))
        f_y = evaluate(y)
        y, f_y = local_search(y, f_y)
        if f_y < f:
            x, f, k = y, f_y, 1
        else:
            k = k % k_max + 1

    return {
        "best_solution": best_x,
        "best_fitness": best_f,
        "selected_features": problem.selected_names(best_x),
        "history": history,
        "evaluations": evals,
        "exec_time": time.perf_counter() - t0,
    }
