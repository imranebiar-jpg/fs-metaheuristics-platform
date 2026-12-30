"""Tests de src/problem.py (M1c), sur des données synthétiques."""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_loading import CONTINUOUS, DISCRETE
from src.problem import (EmptySolutionError, EvaluationBudgetExceeded, EvaluationConfig,
                         InvalidSolutionError, Preprocessor, load_problem)
from tests.conftest import make_dataset, make_problem

X1 = [1, 1, 0, 0, 0, 0]
X2 = [1, 0, 1, 0, 0, 0]


# --- Vecteurs binaires ------------------------------------------------------

@pytest.mark.parametrize("bad", [[1, 0], [2, 0, 0, 0, 0, 0], [0.5, 0, 0, 0, 0, 1],
                                 [np.nan, 1, 0, 0, 0, 0], [[1, 0, 0, 0, 0, 0]], "110000", None,
                                 [-1, 1, 0, 0, 0, 0]])
def test_invalid_vectors_are_rejected(problem, bad):
    with pytest.raises(InvalidSolutionError):
        problem.evaluate(bad)
    assert problem.total_requests == 0


def test_empty_solution(problem):
    zero = np.zeros(problem.n, dtype=int)
    with pytest.raises(EmptySolutionError, match="repair"):
        problem.evaluate(zero)
    fixed = problem.repair(zero)
    assert fixed.sum() == 1 and fixed[np.argmax(problem.relevance)] == 1
    assert zero.sum() == 0                                   # entrée non modifiée
    np.testing.assert_array_equal(fixed, make_problem().repair(zero))
    np.testing.assert_array_equal(problem.repair(X1), X1)


def test_names_follow_indices(problem):
    assert problem.selected_names([0, 1, 0, 0, 0, 1]) == ["b", "const"]
    np.testing.assert_array_equal(problem.vector_from_names(["const", "b"]), [0, 1, 0, 0, 0, 1])
    with pytest.raises(InvalidSolutionError):
        problem.vector_from_names(["absent"])
    assert problem.n == problem.features_n == 6


# --- Prétraitement ----------------------------------------------------------

def test_imputation_uses_median_or_mode_of_training_rows():
    train = np.array([[1, 0.0], [2, 1], [9, 1], [np.nan, 2]])
    prep = Preprocessor((CONTINUOUS, DISCRETE)).fit(train)
    np.testing.assert_array_equal(prep.fill_, [2, 1])
    z = prep.transform(train)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(axis=0), 1)
    np.testing.assert_array_equal(prep.transform([[np.nan, np.nan]]), prep.transform([[2, 1]]))


def test_constant_and_fully_missing_columns_become_zero():
    X = np.array([[0.1, np.nan]] * 3)
    np.testing.assert_array_equal(Preprocessor((CONTINUOUS, DISCRETE)).fit(X).transform(X), 0)


def test_validation_rows_never_influence_preprocessing():
    """Modifier les lignes de validation du pli 0 ne change pas son apprentissage."""
    d = make_dataset()
    p = make_problem(dataset=d)
    valid = p.fold_indices[0][1]
    X = d.X_opt.copy()
    X[valid] = 1e6
    changed = make_problem(dataset=replace(d, X_opt=X))
    np.testing.assert_array_equal(p._folds[0][0], changed._folds[0][0])


def test_holdout_never_influences_the_search():
    d = make_dataset()
    other = replace(d, X_holdout=d.X_holdout * 1000 + 5, y_holdout=1 - d.y_holdout)
    a, b = make_problem(dataset=d), make_problem(dataset=other)
    assert a.evaluate_details(X1) == b.evaluate_details(X1)
    np.testing.assert_array_equal(a.correlation, b.correlation)
    np.testing.assert_array_equal(a.relevance, b.relevance)


# --- Fonction objectif ------------------------------------------------------

def test_score_matches_a_scikit_learn_pipeline():
    """Calcul indépendant : tout est réappris dans chaque pli, sur le sous-ensemble seul."""
    p = make_problem()
    selected = [0, 1, 3]                                     # toutes continues : médiane
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          KNeighborsClassifier(5))
    expected = cross_val_score(model, p.dataset.X_opt[:, selected], p.dataset.y_opt,
                               cv=list(p.fold_indices), scoring="accuracy").mean()
    assert p.evaluate_details([1, 1, 0, 1, 0, 0]).cv_score == pytest.approx(expected)


def test_cost_formula():
    p = make_problem(alpha=0.5, beta=0.3, gamma=0.2)
    e = p.evaluate_details(X2)
    assert e.parsimony == pytest.approx(2 / 6)
    assert e.cost == pytest.approx(0.5 * (1 - e.cv_score) + 0.3 * 2 / 6 + 0.2 * e.redundancy)
    assert p.evaluate(X2) == e.cost and isinstance(e.cost, float)


def test_redundancy(problem):
    prep = Preprocessor(problem.dataset.feature_kinds).fit(problem.dataset.X_opt)
    C = np.abs(np.corrcoef(prep.transform(problem.dataset.X_opt)[:, :4], rowvar=False))
    assert problem.redundancy([1, 0, 0, 0, 0, 0]) == 0
    assert problem.redundancy(X2) == pytest.approx(C[0, 2]) and C[0, 2] > 0.8
    assert problem.redundancy([1, 1, 1, 0, 0, 0]) == pytest.approx(
        (C[0, 1] + C[0, 2] + C[1, 2]) / 3)
    assert problem.redundancy([1, 0, 0, 0, 0, 1]) == 0       # variable constante
    assert np.isfinite(problem.correlation).all()


@pytest.mark.parametrize("bad", [dict(alpha=0.9), dict(alpha=-0.1, beta=1.05), dict(metric="auc"),
                                 dict(alpha=float("nan"))])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        EvaluationConfig(**bad)


def test_metric_and_classifier_are_configurable():
    accuracy, f1 = make_problem().evaluate_details(X1), make_problem(
        metric="f1_macro").evaluate_details(X1)
    assert accuracy.cv_score != f1.cv_score
    tree = make_problem(classifier=DecisionTreeClassifier(random_state=0))
    assert 0 <= tree.evaluate(X1) <= 1


def test_same_folds_and_values_for_two_instances():
    a, b, c = make_problem(), make_problem(), make_problem(seed=1)
    for (ta, va), (tb, vb) in zip(a.fold_indices, b.fold_indices):
        np.testing.assert_array_equal(ta, tb)
        np.testing.assert_array_equal(va, vb)
    assert any(not np.array_equal(x[1], y[1]) for x, y in zip(a.fold_indices, c.fold_indices))
    assert a.evaluate_details(X1) == b.evaluate_details(X1)


def test_holdout_score(problem):
    assert 0.5 < problem.holdout_score(X1) <= 1
    assert problem.holdout_score(X1, "f1_macro") <= 1
    assert problem.total_requests == 0                       # hors cache et hors budget
    with pytest.raises(EmptySolutionError):
        problem.holdout_score([0] * 6)


# --- Cache et budget --------------------------------------------------------

def test_cache_avoids_recomputation(problem, monkeypatch):
    calls = []
    compute = problem._cv_score
    monkeypatch.setattr(problem, "_cv_score", lambda s: calls.append(1) or compute(s))
    first = problem.evaluate(X1)
    same = (np.array(X1, dtype=float), np.array(X1, dtype=bool), tuple(X1))
    assert all(problem.evaluate(x) == first for x in same)
    problem.evaluate(X2)
    assert len(calls) == 2
    assert (problem.total_requests, problem.unique_evaluations, problem.cache_hits,
            problem.cache_misses, problem.cache_size) == (5, 2, 3, 2, 2)

    problem.reset()
    assert (problem.total_requests, problem.cache_size, problem.cache_hits) == (0, 0, 0)
    assert problem.evaluate(X1) == first and len(calls) == 3


def test_budget_counts_only_unique_evaluations():
    p = make_problem(max_unique_evaluations=2)
    p.evaluate(X1), p.evaluate(X1), p.evaluate(X2)
    with pytest.raises(EvaluationBudgetExceeded):
        p.evaluate([1, 1, 1, 0, 0, 0])
    p.evaluate(X2)                                           # le cache reste utilisable
    assert p.stats() == {"total_requests": 5, "unique_evaluations": 2, "cache_hits": 2,
                         "cache_misses": 2, "cache_size": 2, "rejected_requests": 1,
                         "max_unique_evaluations": 2}
    p.reset()
    p.evaluate([1, 1, 1, 0, 0, 0])
    with pytest.raises(ValueError):
        make_problem(max_unique_evaluations=0)


@pytest.mark.parametrize("name, n", [("framingham", 15), ("cervical_sa", 32), ("cervical_sb", 28)])
def test_load_problem(data_dir, name, n):
    a, b = load_problem(name, metric="f1_macro"), load_problem(name, metric="f1_macro")
    x = np.ones(n, dtype=int)
    assert a.n == n and a.evaluate(x) == b.evaluate(x)
    assert a.cache_size == 1 and load_problem(name).cache_size == 0
