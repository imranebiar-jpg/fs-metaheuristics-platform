"""Tests de src/data_loading.py (M1a), sur des CSV synthétiques puis sur les vrais fichiers."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data_loading import (CONTINUOUS, DATA_DIR, SPECS, DatasetSchemaError, load_dataset,
                              read_table, save_split)

OUTCOMES = {"Hinselmann", "Schiller", "Citology", "Biopsy"}
DX = {"Dx:Cancer", "Dx:CIN", "Dx:HPV", "Dx"}
SIZES = {"framingham": 15, "cervical_sa": 32, "cervical_sb": 28}


@pytest.mark.parametrize("name, n", SIZES.items())
def test_features_and_target_are_separated(data_dir, name, n):
    d = load_dataset(name)
    assert d.n_features == n == d.X_opt.shape[1] == d.X_holdout.shape[1] == len(d.feature_kinds)
    assert len(set(d.feature_names)) == n
    assert d.target_name not in d.feature_names
    assert set(np.unique(d.y_opt)) == {0, 1}


def test_cervical_scenarios(data_dir):
    a, b = load_dataset("cervical_sa"), load_dataset("cervical_sb")
    assert not OUTCOMES & set(a.feature_names) and not OUTCOMES & set(b.feature_names)
    assert set(a.feature_names) - set(b.feature_names) == DX
    np.testing.assert_array_equal(a.opt_index, b.opt_index)      # mêmes patientes


def test_other_target_never_enters_X(data_dir):
    d = load_dataset("cervical_sb", target="Schiller")
    assert d.target_name == "Schiller" and not OUTCOMES & set(d.feature_names)
    with pytest.raises(ValueError, match="invalide"):
        load_dataset("cervical_sb", target="Age")


def test_missing_markers_become_nan(data_dir):
    for name in ("framingham", "cervical_sa"):
        spec = SPECS[name]
        table = read_table(data_dir / spec.filename, spec)
        assert table.iloc[:3, 1].isna().all()
        assert table.isna().sum().sum() == 3


@pytest.mark.parametrize("name", SIZES)
def test_column_j_is_feature_j(data_dir, name):
    """Chaque colonne de X est relue dans le CSV par son nom et ses numéros de ligne."""
    d = load_dataset(name)
    raw = pd.read_csv(data_dir / SPECS[name].filename, na_values=["?", " ? "])
    for X, index in ((d.X_opt, d.opt_index), (d.X_holdout, d.holdout_index)):
        np.testing.assert_array_equal(X, raw[list(d.feature_names)].to_numpy(float)[index])


def test_csv_column_order_does_not_matter(data_dir):
    before = load_dataset("framingham")
    path = data_dir / SPECS["framingham"].filename
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    table[table.columns[::-1]].to_csv(path, index=False)
    np.testing.assert_array_equal(before.X_opt, load_dataset("framingham").X_opt)


def test_split_is_stratified_disjoint_and_reproducible(data_dir, tmp_path):
    a, b, c = load_dataset("framingham"), load_dataset("framingham"), load_dataset(
        "framingham", seed=7)
    assert len(a.y_opt) == 80 and len(a.y_holdout) == 20
    assert sorted([*a.opt_index, *a.holdout_index]) == list(range(100))
    assert a.y_opt.mean() == a.y_holdout.mean() == 0.25
    assert a.split_fingerprint == b.split_fingerprint != c.split_fingerprint
    saved = json.loads(save_split(a, tmp_path / "s" / "split.json").read_text(encoding="utf-8"))
    assert saved["holdout_index"] == a.holdout_index.tolist()
    assert saved["fingerprint"] == a.split_fingerprint


@pytest.mark.parametrize("change", ["missing", "extra", "text", "target"])
def test_wrong_schema_is_rejected(data_dir, change):
    path = data_dir / SPECS["framingham"].filename
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if change == "missing":
        table = table.drop(columns="age")
    elif change == "extra":
        table["surprise"] = "1"
    elif change == "text":
        table.loc[5, "age"] = "vieux"
    else:
        table.loc[5, "TenYearCHD"] = "NA"
    table.to_csv(path, index=False)
    with pytest.raises(DatasetSchemaError):
        load_dataset("framingham")


def test_unknown_instance_and_missing_file(tmp_path):
    with pytest.raises(ValueError, match="framingham"):
        load_dataset("wine")
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_dataset("framingham", path=tmp_path / "absent.csv")


# --- Vrais fichiers, s'ils sont présents dans data/ -------------------------

@pytest.mark.parametrize("name, rows", [("framingham", 4240), ("cervical_sa", 858),
                                        ("cervical_sb", 858)])
def test_real_files(monkeypatch, name, rows):
    monkeypatch.delenv("FS_DATA_DIR", raising=False)
    if not (DATA_DIR / SPECS[name].filename).is_file():
        pytest.skip(f"{SPECS[name].filename} absent de data/")
    d = load_dataset(name)
    assert d.n_features == SIZES[name]
    assert len(d.y_opt) + len(d.y_holdout) == rows
    assert abs(d.y_opt.mean() - d.y_holdout.mean()) < 0.01
    binary = [j for j, k in enumerate(d.feature_kinds) if k != CONTINUOUS]
    observed = d.X_opt[:, binary]
    assert np.nanmax(observed) < 50 and np.isnan(d.X_opt).any()
