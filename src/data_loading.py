"""Chargement et préparation des données (tâche M1a).

Trois instances sont disponibles :

    framingham    15 variables, cible TenYearCHD   (phase exacte)
    cervical_sa   32 variables, cible Biopsy       (scénario S-A, complet)
    cervical_sb   28 variables, cible Biopsy       (scénario S-B, sans Dx:*)

Ce module lit et vérifie le CSV, sépare X et y, puis réserve 20 % des lignes
(hold-out). Il n'impute et ne standardise rien : ces calculs sont appris pli par
pli dans `src/problem.py`, pour éviter toute fuite de données.

Utilisation depuis la racine du dépôt :

    python -m src.data_loading                  # résumé des trois instances
    python -m src.data_loading --save-splits    # écrit aussi les partitions
"""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR_ENV = "FS_DATA_DIR"             # variable d'environnement facultative
MISSING_MARKERS = ("", "?", "NA", "N/A", "NaN", "nan", "null")
DEFAULT_SEED = 42
DEFAULT_TEST_SIZE = 0.20

# Nature d'une variable, qui détermine son imputation.
CONTINUOUS = "continuous"                # médiane
DISCRETE = "discrete"                    # mode (binaires, ordinales, petits comptages)


class DatasetSchemaError(ValueError):
    """Le contenu du CSV ne correspond pas au schéma attendu."""


@dataclass(frozen=True)
class DatasetSpec:
    """Schéma attendu d'une instance."""
    name: str
    filename: str
    features: tuple           # variables explicatives, dans l'ordre du vecteur x
    continuous: frozenset     # les autres variables sont discrètes
    target: str
    outcomes: tuple           # toutes les colonnes cibles : jamais dans X
    excluded: tuple = ()      # variables écartées volontairement (scénario S-B)

    @property
    def columns(self):
        return self.features + self.excluded + self.outcomes


@dataclass(frozen=True)
class Dataset:
    """Données d'une instance, déjà séparées en optimisation et hold-out.

    La colonne j de `X_opt` et `X_holdout` est la variable `feature_names[j]`,
    c'est-à-dire le bit x[j]. Les valeurs manquantes sont encore des NaN.
    """
    name: str
    feature_names: tuple
    feature_kinds: tuple
    target_name: str
    X_opt: np.ndarray
    y_opt: np.ndarray
    X_holdout: np.ndarray
    y_holdout: np.ndarray
    opt_index: np.ndarray        # numéros de ligne dans le CSV (0 = 1re observation)
    holdout_index: np.ndarray
    seed: int
    test_size: float
    source_sha256: str = ""

    @property
    def n_features(self):
        return len(self.feature_names)

    @property
    def split_fingerprint(self):
        """Empreinte de la partition : identique si et seulement si le split l'est."""
        h = hashlib.sha256()
        for index in (self.opt_index, self.holdout_index):
            h.update(np.asarray(index, dtype="<i8").tobytes())
            h.update(b"|")
        return h.hexdigest()

    def constant_features(self):
        """Variables constantes sur la partition d'optimisation (NaN ignorés).

        Elles sont signalées mais conservées : les supprimer décalerait les
        indices de x. Standardisées, elles valent 0 et n'influencent pas le KNN ;
        les sélectionner coûte seulement de la parcimonie.
        """
        return [name for j, name in enumerate(self.feature_names)
                if np.unique(self.X_opt[~np.isnan(self.X_opt[:, j]), j]).size <= 1]


# --------------------------------------------------------------------------
# Schémas
# --------------------------------------------------------------------------

_DX = ("Dx:Cancer", "Dx:CIN", "Dx:HPV", "Dx")
_CERVICAL_BASE = (
    "Age", "Number of sexual partners", "First sexual intercourse",
    "Num of pregnancies", "Smokes", "Smokes (years)", "Smokes (packs/year)",
    "Hormonal Contraceptives", "Hormonal Contraceptives (years)", "IUD",
    "IUD (years)", "STDs", "STDs (number)", "STDs:condylomatosis",
    "STDs:cervical condylomatosis", "STDs:vaginal condylomatosis",
    "STDs:vulvo-perineal condylomatosis", "STDs:syphilis",
    "STDs:pelvic inflammatory disease", "STDs:genital herpes",
    "STDs:molluscum contagiosum", "STDs:AIDS", "STDs:HIV", "STDs:Hepatitis B",
    "STDs:HPV", "STDs: Number of diagnosis", "STDs: Time since first diagnosis",
    "STDs: Time since last diagnosis",
)
_CERVICAL = dict(
    filename="kag_risk_factors_cervical_cancer.csv",
    continuous=frozenset({
        "Age", "First sexual intercourse", "Smokes (years)", "Smokes (packs/year)",
        "Hormonal Contraceptives (years)", "IUD (years)",
        "STDs: Time since first diagnosis", "STDs: Time since last diagnosis"}),
    target="Biopsy",
    outcomes=("Hinselmann", "Schiller", "Citology", "Biopsy"),
)

SPECS = {
    "framingham": DatasetSpec(
        name="framingham",
        filename="framingham_heart_study.csv",
        features=("male", "age", "education", "currentSmoker", "cigsPerDay", "BPMeds",
                  "prevalentStroke", "prevalentHyp", "diabetes", "totChol", "sysBP",
                  "diaBP", "BMI", "heartRate", "glucose"),
        continuous=frozenset({"age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI",
                              "heartRate", "glucose"}),
        target="TenYearCHD",
        outcomes=("TenYearCHD",),
    ),
    "cervical_sa": DatasetSpec(name="cervical_sa", features=_CERVICAL_BASE + _DX, **_CERVICAL),
    "cervical_sb": DatasetSpec(name="cervical_sb", features=_CERVICAL_BASE, excluded=_DX,
                               **_CERVICAL),
}


def get_spec(name):
    """Schéma de l'instance `name` ; ValueError si elle n'existe pas."""
    try:
        return SPECS[name]
    except KeyError:
        raise ValueError(f"Instance inconnue : {name!r}. "
                         f"Instances disponibles : {', '.join(SPECS)}.") from None


# --------------------------------------------------------------------------
# Lecture et validation
# --------------------------------------------------------------------------

def find_dataset_file(spec, path=None):
    """Localise le CSV : `path`, sinon $FS_DATA_DIR, sinon le dossier data/."""
    if path is None:
        path = Path(os.environ.get(DATA_DIR_ENV) or DATA_DIR) / spec.filename
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. Copier {spec.filename} dans data/ "
            f"(voir data/README.md) ou définir {DATA_DIR_ENV}.")
    return path


def read_table(path, spec):
    """Lit le CSV, vérifie ses colonnes et convertit tout en nombres (NaN si manquant)."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in spec.columns if c not in raw.columns]
    extra = [c for c in raw.columns if c not in spec.columns]
    if missing or extra:
        raise DatasetSchemaError(f"{Path(path).name} : colonnes manquantes {missing}, "
                                 f"colonnes inattendues {extra}.")

    table = {}
    for col in spec.columns:              # accès par nom : l'ordre du CSV est sans effet
        text = raw[col].str.strip()
        text = text.mask(text.isin(MISSING_MARKERS))
        values = pd.to_numeric(text, errors="coerce")
        invalid = text[values.isna() & text.notna()].unique()
        if len(invalid):
            raise DatasetSchemaError(f"Colonne {col!r} : valeurs non numériques "
                                     f"{list(invalid[:5])}.")
        table[col] = values.astype(float)
    return pd.DataFrame(table)


def load_dataset(name, path=None, seed=DEFAULT_SEED, test_size=DEFAULT_TEST_SIZE, target=None):
    """Charge une instance et la sépare en optimisation (80 %) et hold-out (20 %).

    Le découpage est stratifié et ne dépend que de `seed` et `test_size`.
    `target` permet de choisir une autre cible parmi `spec.outcomes` ; aucune
    des colonnes cibles n'entre dans X, quel que soit ce choix.
    """
    spec = get_spec(name)
    target = target or spec.target
    if target not in spec.outcomes:
        raise ValueError(f"Cible {target!r} invalide ; choix : {', '.join(spec.outcomes)}.")

    path = find_dataset_file(spec, path)
    table = read_table(path, spec)
    y = table[target]
    if y.isna().any() or set(y.unique()) != {0.0, 1.0}:
        raise DatasetSchemaError(f"La cible {target!r} doit contenir des 0 et des 1, "
                                 "sans valeur manquante.")

    X = table[list(spec.features)].to_numpy(dtype=float)
    y = y.to_numpy(dtype=int)
    opt, holdout = train_test_split(np.arange(len(y)), test_size=test_size,
                                    stratify=y, random_state=seed)
    opt, holdout = np.sort(opt), np.sort(holdout)
    return Dataset(
        name=name, feature_names=spec.features,
        feature_kinds=tuple(CONTINUOUS if f in spec.continuous else DISCRETE
                            for f in spec.features),
        target_name=target,
        X_opt=X[opt], y_opt=y[opt], X_holdout=X[holdout], y_holdout=y[holdout],
        opt_index=opt, holdout_index=holdout, seed=seed, test_size=test_size,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def save_split(dataset, path):
    """Enregistre les numéros de ligne de la partition (aucune donnée patient)."""
    content = {"dataset": dataset.name, "target": dataset.target_name, "seed": dataset.seed,
               "test_size": dataset.test_size, "source_sha256": dataset.source_sha256,
               "fingerprint": dataset.split_fingerprint,
               "opt_index": dataset.opt_index.tolist(),
               "holdout_index": dataset.holdout_index.tolist()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def describe(dataset):
    """Résumé lisible, calculé sur la partition d'optimisation seulement."""
    share = dataset.y_opt.mean()
    n_missing = np.isnan(dataset.X_opt).sum(axis=0)
    return "\n".join([
        f"{dataset.name} : {dataset.n_features} variables, cible {dataset.target_name}",
        f"  optimisation {len(dataset.y_opt)} lignes, hold-out {len(dataset.y_holdout)} lignes",
        f"  classe positive : {100 * share:.2f} % ; une prédiction toujours majoritaire "
        f"obtient {max(share, 1 - share):.4f} d'accuracy",
        f"  variables avec valeurs manquantes : {int((n_missing > 0).sum())}",
        f"  variables constantes : {dataset.constant_features() or 'aucune'}",
        f"  empreinte de la partition : {dataset.split_fingerprint[:16]}",
    ])


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.data_loading",
                                description="Vérifie et résume les jeux de données")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--save-splits", action="store_true",
                   help="écrit results/splits/<instance>_seed<graine>.json")
    args = p.parse_args(argv)
    for name in SPECS:
        dataset = load_dataset(name, seed=args.seed)
        print(describe(dataset))
        if args.save_splits:
            out = DATA_DIR.parent / "results" / "splits" / f"{name}_seed{args.seed}.json"
            print(f"  partition écrite dans {save_split(dataset, out)}")


if __name__ == "__main__":
    main()
