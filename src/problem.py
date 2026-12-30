"""Noyau d'évaluation commun à tous les solveurs (tâche M1c).

    f(x) = alpha * (1 - ScoreCV(x)) + beta * |S(x)| / n + gamma * Redondance(x)

f est à minimiser. Exemple :

    from src.problem import load_problem

    problem = load_problem("framingham")
    x = problem.repair([0] * problem.n)     # vecteur nul -> une variable active
    problem.evaluate(x)                     # f(x), mise en cache
    problem.selected_names(x)

Règles suivies :
- mêmes plis de validation croisée pour toutes les solutions ;
- imputation et standardisation apprises sur la partie apprentissage de chaque pli ;
- le hold-out ne sert que dans `holdout_score`, à appeler après la recherche.
"""

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from src.data_loading import (CONTINUOUS, DEFAULT_SEED, DEFAULT_TEST_SIZE,
                              load_dataset)

METRICS = {
    "accuracy": accuracy_score,
    "f1_macro": lambda y_true, y_pred: f1_score(y_true, y_pred, average="macro",
                                                zero_division=0),
}


class InvalidSolutionError(ValueError):
    """Le vecteur n'est pas binaire ou n'a pas la bonne longueur."""


class EmptySolutionError(InvalidSolutionError):
    """Le vecteur est nul : aucune variable sélectionnée."""


class EvaluationBudgetExceeded(RuntimeError):
    """Une nouvelle évaluation dépasserait `max_unique_evaluations`."""


@dataclass(frozen=True)
class EvaluationConfig:
    """Paramètres de f(x). Toutes les valeurs par défaut du projet sont ici."""
    alpha: float = 0.80
    beta: float = 0.15
    gamma: float = 0.05
    metric: str = "accuracy"
    n_splits: int = 5
    n_neighbors: int = 5         # ignoré si un classifieur est fourni à Problem
    seed: int = DEFAULT_SEED     # graine des plis de validation croisée

    def __post_init__(self):
        weights = (self.alpha, self.beta, self.gamma)
        if not all(np.isfinite(w) and w >= 0 for w in weights):
            raise ValueError(f"alpha, beta et gamma doivent être positifs ou nuls : {weights}.")
        if not np.isclose(sum(weights), 1.0, rtol=0, atol=1e-9):
            raise ValueError(f"alpha + beta + gamma doit valoir 1 (ici {sum(weights)}).")
        if self.metric not in METRICS:
            raise ValueError(f"Métrique {self.metric!r} inconnue ; choix : {', '.join(METRICS)}.")


@dataclass(frozen=True)
class Evaluation:
    """Détail d'une évaluation de f(x)."""
    cost: float
    cv_score: float
    parsimony: float        # |S(x)| / n
    redundancy: float


class Preprocessor:
    """Imputation puis standardisation, colonne par colonne.

    `fit` apprend la médiane (variables continues) ou le mode (discrètes), puis
    la moyenne et l'écart-type après imputation. Comme chaque colonne est traitée
    seule, préparer toutes les colonnes puis en extraire un sous-ensemble donne le
    même résultat que préparer le sous-ensemble : on ne le fait donc qu'une fois.
    """

    def __init__(self, kinds):
        self.kinds = kinds

    def fit(self, X):
        self.fill_ = np.array([self._fill_value(X[:, j], kind)
                               for j, kind in enumerate(self.kinds)])
        filled = self._impute(X)
        self.mean_, std = filled.mean(axis=0), filled.std(axis=0)
        constant = np.ptp(filled, axis=0) == 0
        self.mean_[constant] = filled[0, constant]     # exactement 0 après centrage
        self.scale_ = np.where(constant, 1.0, std)
        return self

    def transform(self, X):
        return (self._impute(X) - self.mean_) / self.scale_

    def _impute(self, X):
        return np.where(np.isnan(X), self.fill_, X)

    @staticmethod
    def _fill_value(column, kind):
        observed = column[~np.isnan(column)]
        if observed.size == 0:
            return 0.0                                 # aucune information : constante
        if kind == CONTINUOUS:
            return float(np.median(observed))
        values, counts = np.unique(observed, return_counts=True)
        return float(values[np.argmax(counts)])        # à égalité, la plus petite valeur


class Problem:
    """Problème de sélection de caractéristiques : évalue des vecteurs binaires.

    Attributs utiles aux solveurs : `n`, `feature_names`, `relevance` (r_j) et
    `correlation` (matrice c_ij), ces deux derniers calculés sur la partition
    d'optimisation uniquement.
    """

    def __init__(self, dataset, config=None, classifier=None, max_unique_evaluations=None):
        """
        dataset    : `Dataset` retourné par `load_dataset`
        config     : `EvaluationConfig` (valeurs par défaut du projet si absent)
        classifier : classifieur scikit-learn, KNN(n_neighbors) par défaut
        max_unique_evaluations : nombre maximal de calculs réels de f(x) ;
                     None = illimité, ce qu'exige l'énumération exhaustive
        """
        if max_unique_evaluations is not None and max_unique_evaluations < 1:
            raise ValueError("max_unique_evaluations doit être supérieur ou égal à 1.")
        self.dataset = dataset
        self.config = config or EvaluationConfig()
        # Algorithme fixé : avec "auto", scikit-learn en change selon le nombre de
        # variables, et les voisins à égale distance ne seraient pas départagés
        # de la même façon.
        self.classifier = classifier if classifier is not None else KNeighborsClassifier(
            n_neighbors=self.config.n_neighbors, algorithm="kd_tree")
        self.max_unique_evaluations = max_unique_evaluations
        self.feature_names = list(dataset.feature_names)
        self.n = len(self.feature_names)

        X, y = dataset.X_opt, dataset.y_opt
        folds = StratifiedKFold(self.config.n_splits, shuffle=True,
                                random_state=self.config.seed)
        self.fold_indices = tuple(folds.split(X, y))
        self._folds = []
        for train, valid in self.fold_indices:
            prep = Preprocessor(dataset.feature_kinds).fit(X[train])
            self._folds.append((prep.transform(X[train]), y[train],
                                prep.transform(X[valid]), y[valid]))

        filled = Preprocessor(dataset.feature_kinds).fit(X).transform(X)
        self.correlation = _absolute_correlations(filled)
        self.relevance = _absolute_correlations(np.column_stack([filled, y]))[-1, :-1]
        self.reset()

    # --- Solutions --------------------------------------------------------

    @property
    def features_n(self):
        """Synonyme de `n`, utilisé par src/meta/sa.py."""
        return self.n

    def as_vector(self, x):
        """Vérifie que x est binaire et de longueur n ; retourne une copie int8."""
        try:
            values = np.asarray(x, dtype=float)
        except (TypeError, ValueError):
            raise InvalidSolutionError("La solution doit être un vecteur de 0 et de 1.") from None
        if values.shape != (self.n,):
            raise InvalidSolutionError(f"Forme attendue ({self.n},), reçue {values.shape}.")
        if not np.all((values == 0) | (values == 1)):
            raise InvalidSolutionError("La solution ne doit contenir que des 0 et des 1.")
        return values.astype(np.int8)

    def repair(self, x):
        """Rend x admissible : le vecteur nul reçoit la variable de plus forte pertinence.

        Règle de la section 6.3 du document de modélisation, dans sa version
        déterministe : le même appel donne toujours le même résultat. À égalité de
        pertinence, le plus petit indice est choisi. Un vecteur non nul est rendu
        inchangé. Le vecteur d'entrée n'est jamais modifié.
        """
        x = self.as_vector(x)
        if not x.any():
            x[int(np.argmax(self.relevance))] = 1
        return x

    def selected_names(self, x):
        """Noms des variables retenues par x."""
        return [self.feature_names[j] for j in np.flatnonzero(self.as_vector(x))]

    def vector_from_names(self, names):
        """Vecteur binaire qui sélectionne les variables `names`."""
        unknown = [name for name in names if name not in self.feature_names]
        if unknown:
            raise InvalidSolutionError(f"Variables inconnues : {unknown}.")
        x = np.zeros(self.n, dtype=np.int8)
        x[[self.feature_names.index(name) for name in names]] = 1
        return x

    # --- Fonction objectif ------------------------------------------------

    def evaluate(self, x):
        """f(x), à minimiser."""
        return self.evaluate_details(x).cost

    def evaluate_details(self, x):
        """f(x) et ses trois termes, depuis le cache si x a déjà été évalué.

        Lève EmptySolutionError pour le vecteur nul. Il n'est pas réparé en
        silence : le solveur garderait sinon un vecteur nul associé au coût d'une
        autre solution. Appeler `repair` avant d'évaluer.
        """
        x = self.as_vector(x)
        if not x.any():
            raise EmptySolutionError("Solution vide : appeler problem.repair(x) avant evaluate.")

        key = x.tobytes()
        if key in self._cache:
            self._hits += 1
            return self._cache[key]
        if (self.max_unique_evaluations is not None
                and self._misses >= self.max_unique_evaluations):
            self._rejected += 1
            raise EvaluationBudgetExceeded(
                f"Budget de {self.max_unique_evaluations} évaluations distinctes épuisé.")

        selected = np.flatnonzero(x)
        cv_score = self._cv_score(selected)
        parsimony = selected.size / self.n
        redundancy = self._redundancy(selected)
        c = self.config
        cost = c.alpha * (1 - cv_score) + c.beta * parsimony + c.gamma * redundancy
        result = Evaluation(float(cost), cv_score, parsimony, redundancy)
        self._cache[key] = result
        self._misses += 1
        return result

    def redundancy(self, x):
        """Moyenne des |corrélations| entre paires de variables retenues (0 si une seule)."""
        return self._redundancy(np.flatnonzero(self.as_vector(x)))

    def _cv_score(self, selected):
        score = METRICS[self.config.metric]
        scores = []
        for X_train, y_train, X_valid, y_valid in self._folds:
            model = clone(self.classifier).fit(X_train[:, selected], y_train)
            scores.append(score(y_valid, model.predict(X_valid[:, selected])))
        return float(np.mean(scores))

    def _redundancy(self, selected):
        s = selected.size
        if s < 2:
            return 0.0
        # Diagonale nulle : la somme compte chaque paire deux fois.
        return float(self.correlation[np.ix_(selected, selected)].sum() / (s * (s - 1)))

    # --- Hold-out ---------------------------------------------------------

    def holdout_score(self, x, metric=None):
        """Score sur les 20 % réservés, après entraînement sur toute la partition d'optimisation.

        À n'appeler que sur la solution finale d'une recherche. Ni le cache ni le
        budget ne sont concernés. `metric` vaut par défaut celle de la configuration.
        """
        x = self.as_vector(x)
        if not x.any():
            raise EmptySolutionError("Solution vide : aucun score possible.")
        d, selected = self.dataset, np.flatnonzero(x)
        prep = Preprocessor(d.feature_kinds).fit(d.X_opt)
        model = clone(self.classifier).fit(prep.transform(d.X_opt)[:, selected], d.y_opt)
        predicted = model.predict(prep.transform(d.X_holdout)[:, selected])
        return float(METRICS[metric or self.config.metric](d.y_holdout, predicted))

    # --- Cache et compteurs -----------------------------------------------

    def reset(self):
        """Vide le cache et remet les compteurs à zéro (avant chaque exécution)."""
        self._cache = {}
        self._hits = self._misses = self._rejected = 0

    @property
    def cache_size(self):
        return len(self._cache)

    @property
    def cache_hits(self):
        return self._hits

    @property
    def cache_misses(self):
        return self._misses

    @property
    def unique_evaluations(self):
        """Calculs réels de f(x) : c'est ce que limite `max_unique_evaluations`."""
        return self._misses

    @property
    def total_requests(self):
        """Demandes d'évaluation valides : servies par le cache, calculées ou refusées."""
        return self._hits + self._misses + self._rejected

    def stats(self):
        """Compteurs, pour les journaux et le diagnostic."""
        return {"total_requests": self.total_requests,
                "unique_evaluations": self._misses,
                "cache_hits": self._hits, "cache_misses": self._misses,
                "cache_size": self.cache_size, "rejected_requests": self._rejected,
                "max_unique_evaluations": self.max_unique_evaluations}

    def describe_config(self):
        """Tout ce qui détermine la valeur de f(x), pour tracer les résultats."""
        d = self.dataset
        return {"dataset": d.name, "target": d.target_name, "n_features": self.n,
                "feature_names": self.feature_names, "source_sha256": d.source_sha256,
                "split_seed": d.seed, "test_size": d.test_size,
                "split_fingerprint": d.split_fingerprint,
                **asdict(self.config),
                "classifier": type(self.classifier).__name__,
                "classifier_params": {k: v for k, v in self.classifier.get_params().items()
                                      if isinstance(v, (int, float, str, bool, type(None)))}}


def _absolute_correlations(X):
    """|Pearson| entre colonnes, diagonale nulle ; 0 pour toute colonne constante."""
    centered = X - X.mean(axis=0)
    norms = np.sqrt((centered ** 2).sum(axis=0))
    constant = np.ptp(X, axis=0) == 0
    norms[constant] = 1.0
    unit = centered / norms
    unit[:, constant] = 0.0
    corr = np.clip(np.abs(unit.T @ unit), 0.0, 1.0)
    np.fill_diagonal(corr, 0.0)
    return corr


def load_problem(name, *, path=None, target=None, split_seed=DEFAULT_SEED,
                 test_size=DEFAULT_TEST_SIZE, classifier=None, max_unique_evaluations=None,
                 **config):
    """Problème neuf (cache vide) pour "framingham", "cervical_sa" ou "cervical_sb".

    Deux appels avec les mêmes arguments donnent le même hold-out et les mêmes
    plis. Les autres mots-clés vont à `EvaluationConfig`, par exemple
    `load_problem("cervical_sb", metric="f1_macro")`.
    """
    dataset = load_dataset(name, path=path, seed=split_seed, test_size=test_size, target=target)
    return Problem(dataset, EvaluationConfig(**config), classifier, max_unique_evaluations)
