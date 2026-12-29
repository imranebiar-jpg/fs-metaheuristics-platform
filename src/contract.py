"""Contrat commun des solveurs : clés du résultat et vérifications (tâche M1b).

Le contrat retenu est celui du README, déjà suivi par tabu.py, sa.py et
benchmark.py : `solve(problem, seed, **params)` retourne un dictionnaire avec
best_solution, best_fitness, selected_features, history, evaluations, exec_time.

Le document de modélisation (section 9) emploie d'autres noms (best_x, best_cost,
evals_used, time_sec, meta). `normalize_result` les convertit, pour qu'aucun
solveur n'ait à être réécrit.
"""

import numbers

import numpy as np

RESULT_KEYS = ("best_solution", "best_fitness", "selected_features",
               "history", "evaluations", "exec_time")

ALIASES = {"best_x": "best_solution", "best_cost": "best_fitness",
           "evals_used": "evaluations", "time_sec": "exec_time"}


def normalize_result(result, problem):
    """Copie de `result` avec les clés du README.

    `selected_features`, absente de l'autre convention, est déduite de la
    solution. Les autres clés (dont `meta`) sont conservées.
    """
    out = {}
    for key, value in result.items():
        name = ALIASES.get(key, key)
        if name in out:
            raise ValueError(f"Clé {name!r} fournie sous deux noms.")
        out[name] = value
    if "selected_features" not in out and out.get("best_solution") is not None:
        out["selected_features"] = problem.selected_names(out["best_solution"])
    return out


def contract_violations(result, problem):
    """Liste des écarts au contrat ; liste vide si le résultat est conforme.

    `best_fitness` est comparée à `problem.evaluate(best_solution)`.
    `selected_features` peut contenir des noms (cahier des charges) ou des
    indices (README).
    """
    missing = [k for k in RESULT_KEYS if result.get(k) is None]
    if missing:
        return [f"clé absente ou vide : {k}" for k in missing]

    errors = []
    x = np.asarray(result["best_solution"])
    if not isinstance(result["best_solution"], np.ndarray):
        errors.append("best_solution n'est pas un tableau NumPy")
    if x.shape != (problem.n,) or not np.isin(x, (0, 1)).all() or not x.any():
        return errors + ["best_solution n'est pas un vecteur binaire non nul de taille n"]

    fitness = result["best_fitness"]
    if not isinstance(fitness, numbers.Real):
        return errors + ["best_fitness n'est pas un nombre"]
    if not np.isclose(fitness, problem.evaluate(x)):
        errors.append("best_fitness ne correspond pas à f(best_solution)")

    indices = np.flatnonzero(x).tolist()
    names = [problem.feature_names[j] for j in indices]
    if list(result["selected_features"]) not in (indices, names):
        errors.append("selected_features ne correspond pas à best_solution")

    history = list(result["history"])
    if not history:
        errors.append("history est vide")
    else:
        if np.any(np.diff(history) > 1e-12):
            errors.append("history n'est pas décroissante (meilleure valeur connue)")
        if not np.isclose(history[-1], fitness):
            errors.append("history ne se termine pas par best_fitness")

    evaluations = result["evaluations"]
    if not isinstance(evaluations, numbers.Integral) or evaluations < 1:
        errors.append("evaluations n'est pas un entier positif")
    if not isinstance(result["exec_time"], numbers.Real) or result["exec_time"] < 0:
        errors.append("exec_time n'est pas une durée positive")
    return errors
