"""Campagne expérimentale : algorithmes x instances x graines (tâches F1 et F2).

Utilisation depuis la racine du dépôt :

    python -m src.benchmark --pilote     # plus petite instance, 3 graines (F3)
    python -m src.benchmark              # toutes les instances, 10 graines (F4)

Ce que le benchmark attend des autres modules
---------------------------------------------
- Solveurs (M3 à M6) : `solve(problem, seed, **params)` et les 6 clés du README.
  Le budget commun leur est transmis dans le paramètre `max_evals`.
- `src/problem.py` (M1) :
    * `load_problem(nom)` retourne un problème neuf (cache vide), avec toujours
      les mêmes folds et le même hold-out pour un nom donné ;
    * `problem.evaluate(x)` retourne f(x) ;
    * `problem.holdout_score(x)` retourne la précision sur le hold-out 20 %
      (tant que la méthode n'existe pas, la colonne reste vide).
- Référence f* (M1e) : minimum exhaustif de f(x), et non l'optimum du PLNE, qui
  porte sur l'objectif linéarisé. Fichier JSON : {"wine": 0.123, ...}.
"""

import argparse
import importlib
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ALGORITHMS = ("tabu", "sa", "vns", "ga")
INSTANCES = ("wine", "breast_cancer", "sonar")  # de la plus petite à la plus grande
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

CONTRACT_KEYS = ("best_solution", "best_fitness", "selected_features",
                 "history", "evaluations", "exec_time")


# --------------------------------------------------------------------------
# F1 : protocole
# --------------------------------------------------------------------------

class BudgetExhausted(Exception):
    """Levée quand un solveur demande plus d'évaluations que le budget commun."""


class BudgetedProblem:
    """Enveloppe un problème pour compter les appels à f(x) et imposer le budget.

    Tous les solveurs sont ainsi mesurés de la même façon, quel que soit leur
    critère d'arrêt. Les autres attributs viennent du problème d'origine.
    """

    def __init__(self, problem, budget):
        self._problem = problem
        self._budget = budget
        self.trace = []            # meilleur f(x) connu après chaque évaluation
        self.best_x = None

    def __getattr__(self, name):
        return getattr(self._problem, name)

    def evaluate(self, x):
        if len(self.trace) >= self._budget:
            raise BudgetExhausted
        f = float(self._problem.evaluate(x))
        if not self.trace or f < self.trace[-1]:
            self.best_x = np.array(x, dtype=int)
            self.trace.append(f)
        else:
            self.trace.append(self.trace[-1])
        return f


def run_once(solve, problem, seed, budget, params=None):
    """Lance un solveur une fois et retourne ses mesures dans un dictionnaire.

    `status` vaut "ok", "budget" (solveur interrompu au budget : on garde sa
    meilleure solution) ou "error" (exception, décrite dans `message`).
    """
    counted = BudgetedProblem(problem, budget)
    status, notes, result = "ok", [], None

    wall, cpu = time.perf_counter(), time.process_time()
    try:
        result = solve(counted, seed=seed, **{"max_evals": budget, **(params or {})})
    except BudgetExhausted:
        status = "budget"
    except Exception as e:
        status = "error"
        notes.append(f"{type(e).__name__}: {e}")
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu

    row = {
        "status": status, "best_fitness": np.nan, "n_selected": np.nan,
        "holdout_score": np.nan, "cpu_time": cpu, "wall_time": wall,
        "evaluations": len(counted.trace), "evals_to_99": np.nan,
        "best_solution": None, "trace": counted.trace,
    }

    if status != "error":
        try:
            if status == "budget":
                x, f = counted.best_x, counted.trace[-1]
            else:
                notes += _contract_problems(result)
                x = np.asarray(result["best_solution"], dtype=int)
                # La valeur retenue est recalculée, pas celle que le solveur annonce.
                f = float(problem.evaluate(x))
                if not np.isclose(f, result["best_fitness"]):
                    notes.append(f"best_fitness annoncé {result['best_fitness']}, recalculé {f}")
            row.update(best_fitness=f, n_selected=int(x.sum()), best_solution=x.tolist(),
                       evals_to_99=evals_to_99(counted.trace))
            if hasattr(problem, "holdout_score"):
                row["holdout_score"] = float(problem.holdout_score(x))
        except Exception as e:
            row.update(status="error", best_fitness=np.nan, n_selected=np.nan,
                       evals_to_99=np.nan, best_solution=None)
            notes.append(f"résultat inexploitable, {type(e).__name__}: {e}")

    row["message"] = " ; ".join(notes)
    return row


def _contract_problems(result):
    empty = [k for k in CONTRACT_KEYS
             if result.get(k) is None or (k == "history" and len(result[k]) == 0)]
    return [f"contrat : {', '.join(empty)} non rempli"] if empty else []


def run_campaign(solvers, instances, seeds, budget, params=None, references=None,
                 out_dir=None):
    """Exécute la campagne et enregistre les résultats.

    solvers    : {nom: fonction solve}
    instances  : {nom: fonction sans argument qui crée le problème}. Le problème
                 est recréé à chaque exécution : avec un cache partagé, le
                 deuxième algorithme profiterait des calculs du premier et les
                 temps ne seraient plus comparables.
    seeds      : graines, identiques pour tous les algorithmes
    budget     : nombre maximal d'appels à f(x) par exécution
    params     : {nom du solveur: hyperparamètres}, facultatif
    references : {nom de l'instance: f*}, facultatif
    out_dir    : dossier à créer (par défaut results/<date et heure>)

    Fichiers écrits :
      config.json   paramètres de la campagne
      runs.jsonl    une ligne par exécution, écrite au fur et à mesure, avec la
                    solution et la courbe de convergence (`trace`)
      runs.csv      les mêmes exécutions, sans solution ni courbe
      summary.csv   les mesures par instance et par algorithme

    Retourne (runs, summary), deux DataFrames.
    """
    seeds, params, references = list(seeds), params or {}, references or {}
    out_dir = Path(out_dir or RESULTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True)     # échoue si le dossier existe : rien n'est écrasé

    config = {"algorithms": list(solvers), "instances": list(instances), "seeds": seeds,
              "budget": budget, "params": params, "references": references}
    (out_dir / "config.json").write_text(_to_json(config, indent=2), encoding="utf-8")

    rows, total = [], len(instances) * len(solvers) * len(seeds)
    with open(out_dir / "runs.jsonl", "w", encoding="utf-8") as log:
        for inst, make_problem in instances.items():
            for algo, solve in solvers.items():
                for seed in seeds:
                    row = {"instance": inst, "algorithm": algo, "seed": seed,
                           **run_once(solve, make_problem(), seed, budget, params.get(algo))}
                    log.write(_to_json(row) + "\n")
                    log.flush()
                    rows.append(row)
                    print(f"[{len(rows)}/{total}] {inst} {algo} graine={seed} "
                          f"{row['status']} f={row['best_fitness']:.5f} {row['message']}")

    runs = pd.DataFrame(rows)
    summary = summarize(runs, references)
    runs.drop(columns=["best_solution", "trace"]).to_csv(out_dir / "runs.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    return runs, summary


def _to_json(obj, **kw):
    return json.dumps(obj, ensure_ascii=False, default=lambda o: o.tolist(), **kw)


# --------------------------------------------------------------------------
# F2 : mesures
# --------------------------------------------------------------------------

def gap_percent(f, f_star):
    """Gap (%) = 100 x |f - f*| / |f*|."""
    return 100 * abs(f - f_star) / abs(f_star)


def evals_to_99(trace):
    """Nombre d'évaluations pour arriver à 1 % ou moins de la valeur finale.

    f(x) est minimisée : on cherche la première évaluation où le meilleur score
    connu est <= f_final + 1 % de |f_final|.
    """
    trace = np.asarray(trace, dtype=float)
    return int(np.argmax(trace <= trace[-1] + 0.01 * abs(trace[-1]))) + 1


def summarize(runs, references=None):
    """Mesures par instance et par algorithme, toutes graines confondues.

    Les exécutions en erreur sont comptées dans `n_errors` et exclues des
    moyennes. L'écart-type est celui de l'échantillon (vide s'il n'y a qu'une
    exécution).
    """
    references, rows = references or {}, []
    for (inst, algo), g in runs.groupby(["instance", "algorithm"], sort=False):
        ok = g[g["status"] != "error"]
        f, f_star = ok["best_fitness"], references.get(inst)
        row = {
            "instance": inst, "algorithm": algo,
            "n_runs": len(g), "n_errors": len(g) - len(ok),
            "f_min": f.min(), "f_mean": f.mean(), "f_std": f.std(),
            "gap_min": np.nan, "gap_mean": np.nan,
            "n_selected_mean": ok["n_selected"].mean(),
            "holdout_mean": ok["holdout_score"].mean(),
            "cpu_time_mean": ok["cpu_time"].mean(),
            "wall_time_mean": ok["wall_time"].mean(),
            "evaluations_mean": ok["evaluations"].mean(),
            "evals_to_99_mean": ok["evals_to_99"].mean(),
        }
        if f_star is not None and len(ok):
            row["gap_min"] = gap_percent(f.min(), f_star)
            row["gap_mean"] = gap_percent(f, f_star).mean()
            if f.min() < f_star - 1e-9:
                warnings.warn(f"{inst}/{algo} : f_min={f.min():.6f} est sous f*={f_star:.6f}. "
                              "La référence n'est pas le minimum de f(x) ; "
                              "vérifier qu'il ne s'agit pas de l'optimum du PLNE.")
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Ligne de commande
# --------------------------------------------------------------------------

def load_solvers(names):
    """Importe src/meta/<nom>.py ; signale et ignore les modules sans solve()."""
    solvers = {}
    for name in names:
        solve = getattr(importlib.import_module(f"src.meta.{name}"), "solve", None)
        if solve is None:
            print(f"Ignoré : src/meta/{name}.py n'a pas encore de fonction solve().")
        else:
            solvers[name] = solve
    return solvers


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.benchmark",
                                description="Campagne expérimentale")
    p.add_argument("--algos", nargs="+", default=ALGORITHMS, choices=ALGORITHMS)
    p.add_argument("--instances", nargs="+", default=INSTANCES)
    p.add_argument("--runs", type=int, default=10, help="nombre de graines (0, 1, 2, ...)")
    p.add_argument("--budget", type=int, default=500, help="évaluations de f(x) par exécution")
    p.add_argument("--references", type=Path, help='fichier JSON {"instance": f*}')
    p.add_argument("--out", type=Path, help="dossier de sortie, qui ne doit pas exister")
    p.add_argument("--pilote", action="store_true",
                   help="plus petite instance et 3 graines seulement")
    args = p.parse_args(argv)
    if args.runs < 1 or args.budget < 1:
        p.error("--runs et --budget doivent être supérieurs ou égaux à 1")
    if args.pilote:
        args.instances, args.runs = INSTANCES[:1], 3

    load_problem = getattr(importlib.import_module("src.problem"), "load_problem", None)
    if load_problem is None:
        p.exit(1, "Impossible de lancer la campagne : src/problem.py ne fournit pas encore "
                  "load_problem(nom) (tâches M1a et M1c).\n")
    solvers = load_solvers(args.algos)
    if not solvers:
        p.exit(1, "Aucun solveur disponible.\n")

    references = json.loads(args.references.read_text(encoding="utf-8")) if args.references else {}
    instances = {name: (lambda name=name: load_problem(name)) for name in args.instances}
    _, summary = run_campaign(solvers, instances, range(args.runs), args.budget,
                              references=references, out_dir=args.out)
    print("\n" + summary.to_string(index=False))


if __name__ == "__main__":
    main()
