"""Algorithme Génétique (section 7.5 du document de modélisation).

Fait : sélection par tournoi et mutation bit-flip.
À faire : croisement à 2 points, puis solve().
"""

import numpy as np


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


# TODO croisement : two_point_crossover(p, q, rng) -> (enfant1, enfant2), pc = 0,9
# TODO solve(problem, seed, max_evals=500, ...) : population initiale (30),
#      boucle des générations, élitisme 10 %, dictionnaire du contrat (README)
