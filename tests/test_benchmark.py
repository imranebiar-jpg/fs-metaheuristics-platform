"""Tests de src/benchmark.py sur un problème et des solveurs factices."""

import json

import numpy as np
import pandas as pd
import pytest

from src.benchmark import (evals_to_99, gap_percent, load_references, main, run_campaign,
                           run_once, summarize)


class FakeProblem:
    """f(x) = 0,1 + distance à une cible connue ; minimum exact f* = 0,1."""
    n = 8
    feature_names = list("abcdefgh")
    target = np.array([1, 0, 1, 0, 0, 1, 0, 0])

    def evaluate(self, x):
        return 0.1 + float(np.abs(np.asarray(x) - self.target).sum())

    def holdout_score(self, x):
        return 0.9


def result(x, f, history, evals):
    return {"best_solution": x, "best_fitness": f, "selected_features": list(np.flatnonzero(x)),
            "history": history, "evaluations": evals, "exec_time": 0.0}


def random_solver(problem, seed, max_evals, **params):
    rng, best, best_f, history = np.random.default_rng(seed), None, np.inf, []
    for _ in range(max_evals):
        x = rng.integers(0, 2, problem.n)
        f = problem.evaluate(x)
        if f < best_f:
            best, best_f = x, f
        history.append(best_f)
    return result(best, best_f, history, max_evals)


def greedy_solver(problem, seed, **params):
    """Ignore max_evals et ne s'arrête jamais."""
    x = np.zeros(problem.n, dtype=int)
    while True:
        for i in range(problem.n):
            y = x.copy()
            y[i] ^= 1
            if problem.evaluate(y) < problem.evaluate(x):
                x = y


def broken_solver(problem, seed, **params):
    raise ValueError("boum")


def test_same_budget_for_all():
    a = run_once(random_solver, FakeProblem(), 0, 50)
    b = run_once(greedy_solver, FakeProblem(), 0, 50)
    assert (a["status"], a["evaluations"]) == ("ok", 50)
    assert (b["status"], b["evaluations"]) == ("budget", 50)
    assert b["best_fitness"] == pytest.approx(0.1)
    assert b["best_solution"] == FakeProblem.target.tolist()
    assert b["n_selected"] == 3 and b["features"] == "a, c, f" and b["holdout_score"] == 0.9


def test_false_fitness_and_empty_history_are_reported():
    x = FakeProblem.target
    row = run_once(lambda p, seed, **k: (p.evaluate(x), result(x, -5.0, [], 1))[1],
                   FakeProblem(), 0, 10)
    assert row["best_fitness"] == pytest.approx(0.1)
    assert "history" in row["message"] and "best_fitness" in row["message"]


def test_campaign_files_and_measures(tmp_path):
    created = []

    def make():
        created.append(FakeProblem())
        return created[-1]

    out = tmp_path / "campagne"
    solvers = {"random": random_solver, "greedy": greedy_solver, "broken": broken_solver}
    runs, summary = run_campaign(solvers, {"fake": make}, [0, 1, 2], 40,
                                 references={"fake": 0.1}, out_dir=out)

    assert len(runs) == 9 and len(created) == 9      # un problème neuf par exécution
    lines = [json.loads(s) for s in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 9 and len(lines[0]["trace"]) == 40
    assert len(pd.read_csv(out / "runs.csv")) == 9
    assert len(pd.read_csv(out / "summary.csv")) == 3
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["seeds"] == [0, 1, 2]

    s = summary.set_index("algorithm")
    assert s.loc["greedy", "gap_mean"] == pytest.approx(0)
    assert s.loc["random", "f_std"] == pytest.approx(
        np.std(runs[runs.algorithm == "random"].best_fitness, ddof=1))
    assert s.loc["broken", "n_errors"] == 3 and np.isnan(s.loc["broken", "f_min"])

    with pytest.raises(FileExistsError):             # jamais d'écrasement
        run_campaign(solvers, {"fake": make}, [0], 5, out_dir=out)


def test_same_seed_same_result(tmp_path):
    a, b = (run_campaign({"r": random_solver}, {"fake": FakeProblem}, [3], 30,
                         out_dir=tmp_path / d)[0] for d in "ab")
    assert a["trace"][0] == b["trace"][0]


def test_gap_and_evals_to_99():
    assert gap_percent(0.12, 0.10) == pytest.approx(20)
    assert evals_to_99([1.0, 0.5, 0.2019, 0.2, 0.2]) == 3
    assert evals_to_99([0.3, 0.3]) == 1


def test_reference_above_f_min_warns():
    runs = pd.DataFrame([{"instance": "i", "algorithm": "a",
                          **run_once(random_solver, FakeProblem(), 0, 20)}])
    with pytest.warns(UserWarning, match="PLNE"):
        summarize(runs, {"i": 99.0})


def test_references_follow_the_metric():
    accuracy, f1 = (load_references(["framingham", "cervical_sb"], m)
                    for m in ("accuracy", "f1_macro"))
    assert list(accuracy) == list(f1) == ["framingham"]
    assert accuracy["framingham"] < f1["framingham"]


def test_command_line_without_data(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("FS_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as e:
        main(["--pilote", "--out", str(tmp_path / "out")])
    assert e.value.code == 1 and not (tmp_path / "out").exists()
    assert "framingham_heart_study.csv" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore:.*sous f")
def test_pilot_with_tabu(data_dir, tmp_path):
    """Chaîne complète avec le vrai noyau et le Tabou, sur des données synthétiques."""
    out = tmp_path / "pilote"
    main(["--pilote", "--algos", "tabu", "--budget", "40", "--metric", "f1_macro",
          "--out", str(out)])
    runs = pd.read_csv(out / "runs.csv")
    assert list(runs["seed"]) == [0, 1, 2]
    assert (runs["status"] == "ok").all() and runs["message"].isna().all()
    assert (runs["evaluations"] == 40).all() and (runs["unique_evaluations"] <= 40).all()
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["metric"] == "f1_macro"
