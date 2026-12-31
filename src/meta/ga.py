"""Algorithme Génétique (section 7.5 du document de modélisation).

Implémenté : sélection par tournoi, mutation bit-flip, croisement à 2 points
et boucle principale solve() avec élitisme et réparation.
"""

import time

import numpy as np

from src.constructive import random_controlled


def tournament(fitness, rng, size=2):
    """Sélection : indice du meilleur (f minimale) parmi `size` individus.

    Les candidats sont tirés au hasard, avec remise.
    """
    candidates = rng.integers(0, len(fitness), size=size)
    return int(min(candidates, key=lambda i: fitness[i]))


def mutate(x, pm, rng):
    """Mutation : inverse chaque bit avec la probabilité pm (1/n conseillé).

    Retourne une copie. Le résultat peut être le vecteur nul : appeler
    problem.repair() avant problem.evaluate().
    """
    return np.where(rng.random(len(x)) < pm, 1 - x, x).astype(np.int8)


def two_point_crossover(p, q, rng):
    """Croisement à 2 points entre deux parents binaires p et q.

    Retourne deux nouveaux tableaux np.int8 (enfant1, enfant2) sans modifier
    les parents. Pour n >= 3, deux points de coupure distincts a < b sont tirés
    dans {1, ..., n - 1} et le segment [a:b] est échangé.
    """
    child1 = np.array(p, dtype=np.int8, copy=True)
    child2 = np.array(q, dtype=np.int8, copy=True)
    n = len(child1)
    if n != len(child2):
        raise ValueError(f"Les parents doivent avoir la même taille ({n} != {len(child2)}).")
    if n < 2:
        return child1, child2
    if n == 2:
        a, b = 1, 2
    else:
        a, b = np.sort(rng.choice(n - 1, size=2, replace=False)) + 1
    p_arr = np.asarray(p, dtype=np.int8)
    q_arr = np.asarray(q, dtype=np.int8)
    child1[a:b] = q_arr[a:b]
    child2[a:b] = p_arr[a:b]
    return child1, child2


def solve(
    problem,
    seed=0,
    max_evals=500,
    pop_size=30,
    pc=0.9,
    pm=None,
    elitism=0.1,
    tournament_size=2,
):
    """Minimise problem.evaluate(x) par Algorithme Génétique binaire.

    Respecte le contrat commun (src/contract.py) et le budget `max_evals`.
    """
    if max_evals < 1:
        raise ValueError("max_evals doit être supérieur ou égal à 1.")
    if pop_size < 1:
        raise ValueError("pop_size doit être supérieur ou égal à 1.")
    if tournament_size < 1:
        raise ValueError("tournament_size doit être supérieur ou égal à 1.")
    if not (0.0 <= pc <= 1.0):
        raise ValueError("pc doit être compris entre 0 et 1.")
    if not (0.0 <= elitism < 1.0):
        raise ValueError("elitism doit être compris dans [0, 1[.")

    n = problem.n
    pm = (1.0 / n) if pm is None else pm
    if not (0.0 <= pm <= 1.0):
        raise ValueError("pm doit être compris entre 0 et 1.")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    evals = 0
    best_x = None
    best_f = float("inf")
    history = []

    def evaluate(x):
        nonlocal evals, best_x, best_f
        repaired = problem.repair(x)
        f = float(problem.evaluate(repaired))
        evals += 1
        if f < best_f:
            best_f = f
            best_x = repaired.copy()
        history.append(best_f)
        return repaired, f

    # 1. Population initiale (densité contrôlée, réparée et évaluée)
    population = []
    fitness = []
    for _ in range(pop_size):
        if evals >= max_evals:
            break
        ind = random_controlled(problem, rng)
        ind, f = evaluate(ind)
        population.append(ind)
        fitness.append(f)

    n_elites = min(len(population), max(1, int(round(elitism * pop_size)))) if elitism > 0 else 0

    # 2. Boucle des générations
    while evals < max_evals:
        order = np.argsort(fitness, kind="stable")
        next_pop = [population[i].copy() for i in order[:n_elites]]
        next_fitness = [fitness[i] for i in order[:n_elites]]

        while len(next_pop) < pop_size and evals < max_evals:
            i1 = tournament(fitness, rng, size=tournament_size)
            i2 = tournament(fitness, rng, size=tournament_size)
            p1, p2 = population[i1], population[i2]

            if rng.random() < pc:
                c1, c2 = two_point_crossover(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                if len(next_pop) >= pop_size or evals >= max_evals:
                    break
                child = mutate(child, pm, rng)
                child, f = evaluate(child)
                next_pop.append(child)
                next_fitness.append(f)

        population = next_pop
        fitness = next_fitness

    return {
        "best_solution": np.asarray(best_x, dtype=np.int8),
        "best_fitness": float(best_f),
        "selected_features": problem.selected_names(best_x),
        "history": history,
        "evaluations": evals,
        "exec_time": time.perf_counter() - t0,
    }
