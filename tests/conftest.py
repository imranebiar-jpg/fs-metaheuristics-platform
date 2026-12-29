"""Données SYNTHÉTIQUES communes aux tests du noyau (aucun résultat réel)."""

import numpy as np
import pandas as pd
import pytest

from src.data_loading import CONTINUOUS, DISCRETE, SPECS, Dataset
from src.problem import EvaluationConfig, Problem


def make_dataset(n_rows=120, seed=0):
    """6 variables : 0 et 1 utiles, 2 copie bruitée de 0, 3 bruit, 4 binaire, 5 constante."""
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1, 0], n_rows // 3)
    a, b = y + rng.normal(0, 0.5, n_rows), y + rng.normal(0, 0.9, n_rows)
    X = np.column_stack([a, b, a + rng.normal(0, 0.1, n_rows), rng.normal(0, 100, n_rows),
                         rng.integers(0, 2, n_rows), np.full(n_rows, 7.0)])
    X[rng.random(X.shape) < 0.05] = np.nan
    opt, holdout = np.arange(0, n_rows - 30), np.arange(n_rows - 30, n_rows)
    return Dataset(
        name="synthetic", feature_names=("a", "b", "a_copy", "noise", "flag", "const"),
        feature_kinds=(CONTINUOUS,) * 4 + (DISCRETE,) * 2, target_name="y",
        X_opt=X[opt], y_opt=y[opt], X_holdout=X[holdout], y_holdout=y[holdout],
        opt_index=opt, holdout_index=holdout, seed=seed, test_size=0.25)


def make_problem(max_unique_evaluations=None, classifier=None, dataset=None, **config):
    return Problem(dataset or make_dataset(), EvaluationConfig(**config), classifier,
                   max_unique_evaluations)


@pytest.fixture
def problem():
    return make_problem()


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """CSV synthétiques au bon schéma, avec les marqueurs de valeurs manquantes réels."""
    rng = np.random.default_rng(1)
    for name, marker in (("framingham", "NA"), ("cervical_sa", "?")):
        spec = SPECS[name]
        table = pd.DataFrame({c: rng.integers(0, 2, 100) if c not in spec.continuous
                              else rng.integers(10, 90, 100) for c in spec.columns}).astype(str)
        for outcome in spec.outcomes:
            table[outcome] = np.tile(["0", "0", "0", "1"], 25)
        table.iloc[0, 1], table.iloc[1, 1], table.iloc[2, 1] = marker, "", " ? "
        table.to_csv(tmp_path / spec.filename, index=False)
    monkeypatch.setenv("FS_DATA_DIR", str(tmp_path))
    return tmp_path
