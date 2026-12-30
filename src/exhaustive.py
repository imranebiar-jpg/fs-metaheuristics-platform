"""Référence exhaustive f* de la fonction wrapper (tâche M1e).

Évalue les 2^n - 1 sous-ensembles non vides avec `Problem.evaluate_details`, sans
échantillonnage ni arrêt anticipé. Depuis la racine du dépôt :

    python -m src.exhaustive                      # Framingham, accuracy
    python -m src.exhaustive --metric f1_macro    # même calcul en F1-macro

Relancer la même commande après une interruption reprend au dernier bloc écrit.
Fichiers produits dans results/exhaustive/<instance>_<métrique>/ :

    evaluations.csv   une ligne par sous-ensemble
    summary.json      f*, solution optimale et configuration complète
    summary.md        résumé lisible
    fstar.json        {"framingham": f*}, format attendu par src/benchmark.py

Ne pas confondre f* (minimum de f, calculé ici) et Z* (maximum du modèle mRMR
linéaire résolu par PLNE et Branch & Bound dans src/exact_solver.py).
"""

import argparse
import json
import multiprocessing
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src.data_loading import DATA_DIR, SPECS
from src.problem import METRICS, load_problem

RESULTS_DIR = DATA_DIR.parent / "results" / "exhaustive"
REFERENCES_DIR = DATA_DIR / "references"
MAX_FEATURES = 20                # au-delà, l'énumération est impraticable
CHUNK_SIZE = 64
COLUMNS = ("mask", "vector", "n_selected", "cv_score", "redundancy", "cost")


def mask_to_vector(mask, n):
    """Entier -> vecteur binaire : le bit de poids faible est la première variable."""
    return np.array([(mask >> j) & 1 for j in range(n)], dtype=np.int8)


def evaluate_range(problem, start, stop):
    """Évalue les masques start, ..., stop - 1."""
    rows = []
    for mask in range(start, stop):
        x = mask_to_vector(mask, problem.n)
        e = problem.evaluate_details(x)
        rows.append((mask, "".join(map(str, x)), int(x.sum()), e.cv_score, e.redundancy, e.cost))
    return rows


def best_row(table):
    """Ligne de coût minimal ; à égalité : moins de variables, puis plus petit masque."""
    return table.sort_values(["cost", "n_selected", "mask"], kind="stable").iloc[0]


# Chaque processus de calcul garde sa propre copie du problème.
_worker_problem = None


def _init_worker(problem):
    global _worker_problem
    _worker_problem = problem


def _work(bounds):
    return evaluate_range(_worker_problem, *bounds)


def enumerate_subsets(problem, out_dir, jobs=1, restart=False, chunk_size=CHUNK_SIZE):
    """Évalue tous les sous-ensembles et retourne (table, durée cumulée en secondes).

    Les blocs sont écrits dans l'ordre des masques : après une interruption, les
    lignes complètes du CSV sont donc les masques 1, 2, ..., m et le calcul repart
    de m + 1. La reprise est refusée si la configuration a changé.
    """
    n, total = problem.n, 2 ** problem.n - 1
    if n > MAX_FEATURES:
        raise ValueError(f"Énumération refusée : 2^{n} - 1 = {total} sous-ensembles "
                         f"(maximum {MAX_FEATURES} variables).")
    if problem.max_unique_evaluations is not None:
        raise ValueError("L'énumération exige un problème sans budget "
                         "(max_unique_evaluations=None).")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, state_path = out_dir / "evaluations.csv", out_dir / "state.json"
    signature = {**problem.describe_config(), "sklearn_version": sklearn.__version__}

    done, elapsed = 0, 0.0
    if csv_path.exists() and not restart:
        state = _read_state(state_path)
        if state is None or state["signature"] != json.loads(json.dumps(signature)):
            raise RuntimeError(f"{csv_path} provient d'une autre configuration. Choisir un autre "
                               "dossier ou relancer avec --restart pour l'écraser.")
        done, elapsed = _keep_complete_rows(csv_path, n), state["elapsed_seconds"]
    if done == 0:
        csv_path.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
    _write_state(state_path, signature, elapsed)

    if done:
        _log(f"Reprise : {done}/{total} sous-ensembles déjà évalués.")
    chunks = [(a, min(a + chunk_size, total + 1)) for a in range(done + 1, total + 1, chunk_size)]
    started, next_report = time.perf_counter(), 0.0
    pool = None
    try:
        if jobs > 1 and chunks:
            pool = multiprocessing.Pool(jobs, _init_worker, (problem,))
            blocks = pool.imap(_work, chunks)          # imap conserve l'ordre
        else:
            blocks = (evaluate_range(problem, a, b) for a, b in chunks)
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            for rows in blocks:
                f.writelines(",".join(map(_text, row)) + "\n" for row in rows)
                f.flush()
                done = rows[-1][0]
                spent = time.perf_counter() - started
                _write_state(state_path, signature, elapsed + spent)
                if spent >= next_report or done == total:
                    _log(f"{done}/{total} ({100 * done / total:.1f} %), {elapsed + spent:.0f} s")
                    next_report = spent + 30
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    elapsed += time.perf_counter() - started

    table = pd.read_csv(csv_path, dtype={"vector": str}, float_precision="round_trip")
    if not np.array_equal(table["mask"], np.arange(1, total + 1)):
        raise RuntimeError(f"{csv_path} est incomplet ou corrompu : relancer avec --restart.")
    return table, elapsed


def summarize(problem, table, elapsed, jobs=1, compare=()):
    """Résumé de l'énumération complète. Seule la solution optimale voit le hold-out."""
    total = 2 ** problem.n - 1
    if len(table) != total:
        raise ValueError(f"Énumération incomplète : {len(table)}/{total}.")
    best = best_row(table)
    x = np.array([int(c) for c in best["vector"]], dtype=np.int8)
    details = problem.evaluate_details(x)
    if details.cost != best["cost"]:
        raise RuntimeError("Le coût optimal recalculé diffère du CSV : résultat non reproductible.")

    d = problem.dataset
    share = float(d.y_holdout.mean())
    summary = {
        "status": "complete",
        "f_star": details.cost,
        "best_vector": x.tolist(),
        "best_features": problem.selected_names(x),
        "best_terms": {"cv_score": details.cv_score, "parsimony": details.parsimony,
                       "redundancy": details.redundancy},
        "n_optimal_ties": int((table["cost"] == best["cost"]).sum()),
        "total_possible_subsets": total,
        "total_evaluated_subsets": len(table),
        "holdout": {name: problem.holdout_score(x, name) for name in METRICS},
        "holdout_majority_accuracy": max(share, 1 - share),
        "optimization_majority_accuracy": float(max(d.y_opt.mean(), 1 - d.y_opt.mean())),
        "execution_seconds": round(elapsed, 1),
        "jobs": jobs,
        "config": problem.describe_config(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "compared_solutions": [],
    }
    for names in compare:
        e = problem.evaluate_details(problem.vector_from_names(names))
        summary["compared_solutions"].append({
            "features": list(names), "cost": e.cost, "cv_score": e.cv_score,
            "redundancy": e.redundancy,
            "gap_percent": 100 * (e.cost - details.cost) / details.cost,
            "rank": int((table["cost"] < e.cost).sum()) + 1})
    return summary


def to_markdown(summary, table, feature_names, top=10):
    """Résumé en français, avec les meilleurs sous-ensembles."""
    c, t = summary["config"], summary["best_terms"]
    lines = [
        f"# Référence exhaustive : {c['dataset']}, {c['metric']}", "",
        f"- Sous-ensembles évalués : {summary['total_evaluated_subsets']} sur "
        f"{summary['total_possible_subsets']} (énumération complète)",
        f"- **f\\* = {summary['f_star']:.6f}**",
        f"- Variables optimales : {', '.join(summary['best_features'])}",
        f"- ScoreCV = {t['cv_score']:.6f}, |S|/n = {t['parsimony']:.6f}, "
        f"redondance = {t['redundancy']:.6f}",
        f"- Accuracy d'une prédiction toujours majoritaire : "
        f"{summary['optimization_majority_accuracy']:.6f} (optimisation), "
        f"{summary['holdout_majority_accuracy']:.6f} (hold-out)",
        f"- Hold-out de la solution optimale : accuracy {summary['holdout']['accuracy']:.6f}, "
        f"F1-macro {summary['holdout']['f1_macro']:.6f}",
        f"- Poids : alpha={c['alpha']}, beta={c['beta']}, gamma={c['gamma']} ; "
        f"{c['classifier']}, k={c['classifier_params'].get('n_neighbors')} ; "
        f"{c['n_splits']} plis, graine {c['seed']}",
        f"- Durée : {summary['execution_seconds']} s avec {summary['jobs']} processus", "",
        f"## Les {top} meilleurs sous-ensembles", "",
        "| Rang | f(x) | ScoreCV | Redondance | Variables |", "|---|---|---|---|---|"]
    ranked = table.sort_values(["cost", "n_selected", "mask"], kind="stable").head(top)
    for rank, row in enumerate(ranked.itertuples(), 1):
        names = [feature_names[j] for j, bit in enumerate(row.vector) if bit == "1"]
        lines.append(f"| {rank} | {row.cost:.6f} | {row.cv_score:.6f} | {row.redundancy:.6f} "
                     f"| {', '.join(names)} |")
    if summary["compared_solutions"]:
        lines += ["", "## Solutions comparées avec la même fonction f", "",
                  "| Variables | f(x) | Gap par rapport à f\\* | Rang |", "|---|---|---|---|"]
        lines += [f"| {', '.join(s['features'])} | {s['cost']:.6f} | {s['gap_percent']:.2f} % "
                  f"| {s['rank']} |" for s in summary["compared_solutions"]]
    return "\n".join(lines) + "\n"


def write_outputs(summary, table, feature_names, out_dir):
    out_dir = Path(out_dir)
    files = {
        "summary.json": json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        "summary.md": to_markdown(summary, table, feature_names),
        "fstar.json": json.dumps({summary["config"]["dataset"]: summary["f_star"]}) + "\n",
    }
    for name, content in files.items():
        (out_dir / name).write_text(content, encoding="utf-8")
    return [out_dir / name for name in files]


# --------------------------------------------------------------------------
# Écriture et reprise
# --------------------------------------------------------------------------

def _text(value):
    return repr(float(value)) if isinstance(value, float) else str(value)


def _log(message):
    print(message, file=sys.stderr, flush=True)


def _read_state(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _write_state(path, signature, elapsed):
    tmp = path.with_suffix(".tmp")       # remplacement atomique : jamais de fichier tronqué
    tmp.write_text(json.dumps({"signature": signature, "elapsed_seconds": elapsed}),
                   encoding="utf-8")
    os.replace(tmp, path)


def _keep_complete_rows(path, n):
    """Garde le préfixe valide du CSV (masques 1..m) et retourne m."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [",".join(COLUMNS) + "\n"]
    for mask, line in enumerate(lines[1:], 1):
        fields = line.rstrip("\n").split(",")
        expected = [str(mask), "".join(map(str, mask_to_vector(mask, n)))]
        if not line.endswith("\n") or len(fields) != len(COLUMNS) or fields[:2] != expected:
            break
        kept.append(line)
    if len(kept) != len(lines):
        path.write_text("".join(kept), encoding="utf-8")
    return len(kept) - 1


# --------------------------------------------------------------------------
# Ligne de commande
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.exhaustive",
                                description="Énumération complète de f(x)")
    p.add_argument("--dataset", default="framingham", choices=list(SPECS))
    p.add_argument("--metric", default="accuracy", choices=list(METRICS))
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processus parallèles")
    p.add_argument("--out", type=Path, help="dossier de sortie")
    p.add_argument("--restart", action="store_true", help="ignore et écrase un calcul existant")
    p.add_argument("--compare", action="append", default=[], metavar="V1,V2,...",
                   help="évalue aussi ce sous-ensemble (par exemple la solution du PLNE)")
    p.add_argument("--publish", action="store_true",
                   help="copie les résumés dans data/references/ (versionné)")
    args = p.parse_args(argv)
    if args.jobs < 1:
        p.error("--jobs doit être supérieur ou égal à 1")

    problem = load_problem(args.dataset, metric=args.metric)
    run_name = f"{args.dataset}_{args.metric}"
    out_dir = args.out or RESULTS_DIR / run_name
    compare = [names.split(",") for names in args.compare]
    for names in compare:
        problem.vector_from_names(names)             # erreur immédiate, pas après le calcul

    table, elapsed = enumerate_subsets(problem, out_dir, args.jobs, args.restart)
    summary = summarize(problem, table, elapsed, args.jobs, compare)
    files = write_outputs(summary, table, problem.feature_names, out_dir)
    if args.publish:
        REFERENCES_DIR.mkdir(parents=True, exist_ok=True)
        for file in files:
            shutil.copyfile(file, REFERENCES_DIR / f"{run_name}_{file.name}")
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
