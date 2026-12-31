import time
from collections import deque

import numpy as np
from src.constructive import greedy_forward, random_controlled

def solve(problem, max_evals=500, seed=0, tabu_size=None, init="greedy",stagnation=None):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = problem.n

    # Hyperparamètres
    L = tabu_size if tabu_size is not None else max(5, n // 4)
    stagnation = stagnation if stagnation is not None else max(10, n // 2) 

    evals = 0
    history = []                 #best fitness at each evaluation
    best_f = float("inf")
    best_x = None

    def evaluate(x):
        nonlocal evals, best_f, best_x
        f = problem.evaluate(x)
        evals += 1
        if f < best_f:
            best_f, best_x = f, x.copy()
        history.append(best_f)
        return f

    # 1.( heuristique constructive)
    if init == "greedy":
        x = greedy_forward(problem, evaluate=evaluate, max_evals=max_evals).astype(int)
    elif init == "random":
        x = random_controlled(problem, rng).astype(int)
        evaluate(x)
    else:
        raise ValueError(f"init doit valoir 'greedy' ou 'random', pas {init!r}.")

    # 2. Liste tabou : mémoire à court terme 
    tabu = deque(maxlen=L)       # les plus anciens sortent automatiquement

    # 3. Boucle principale
    while evals < max_evals:
        move_i, move_f = None, float("inf")

        for i in range(n):                       # voisinage 1-flip complet
            if i in tabu:                        
                continue
            if evals >= max_evals:
                break
            y = x.copy()
            y[i] = 1 - y[i]
            if y.sum() == 0:                     # solution vide interdite
                continue
            f = evaluate(y)
            if f < move_f:
                move_i, move_f = i, f

        if move_i is None:                       # tout tabou ou budget fini
            break

        x[move_i] = 1 - x[move_i]                # on se déplace
        tabu.append(move_i)                      # l'indice devient tabou

    names = problem.feature_names #ill make sure this is a list of strings after problem.py implementation
    selected = ([names[i] for i in np.flatnonzero(best_x)] if names is not None
                else [int(i) for i in np.flatnonzero(best_x)])

    return {
        "best_solution": best_x,
        "best_fitness": float(best_f),
        "selected_features": selected,     #selected coud take the form of a list of strings or a list of integers depending on line 62
        "history": history,
        "evaluations": evals,
        "exec_time": time.perf_counter() - t0,  #execution time in s 
    }