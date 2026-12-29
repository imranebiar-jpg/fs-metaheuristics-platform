# Member 1: complete guide

This guide explains what you submitted, so that you can defend it without reading every line of code first. French project terms are in italics.

**The three things to remember**

1. You built the function f(x) that every algorithm of the team minimizes, and the data pipeline behind it.
2. You computed the exact best value f\* on Framingham by testing all 32,767 feature subsets.
3. You found that accuracy is a bad metric on this dataset: the "best" subset predicts that nobody is ill. That is a finding to present, not a bug.

---

## Section 1. The complete university project

**Feature selection** (*sélection de caractéristiques*). A dataset is a table. Each row is a patient and each column, or feature, is a measurement: age, glucose, blood pressure. We want to predict one special column, the target: will this patient develop heart disease? Some columns help, some are noise, and some repeat each other. Feature selection keeps a small useful group.

**Why it is useful.** Fewer columns means a simpler model, fewer medical measurements to collect, faster computation and less risk of learning noise.

**Combinatorial explosion** (*explosion combinatoire*). Each feature is in or out, so n features give 2ⁿ − 1 nonempty subsets.

| n | Subsets | At 49 ms each, one processor |
|---|---|---|
| 15 (Framingham) | 32,767 | about 27 minutes |
| 28 (Cervical S-B) | 268 million | about 5 months |
| 32 (Cervical S-A) | 4.3 billion | about 6.7 years |

The 49 ms is the average cost measured in our own Framingham run (401 s on 4 processes). Applying it to Cervical is only an order of magnitude.

**Exact and approximate methods.** With 15 features we can test everything and be certain of the best answer. With 32 we cannot, so we use *métaheuristiques*: smart searches that usually find good answers without a guarantee. We first try them on the small problem, where the true answer is known, to see how close they get. The distance is the *Gap*: `100 × |f_found − f*| / |f*|`.

**How the seven parts fit together**

```
CSV files -> M1 data + f(x) -+-> M2 exact methods ---------------+
                             +-> M3 greedy, Tabu                 |
                             +-> M4 Simulated Annealing          +-> M7 benchmark -> M5 analysis -> report
                             +-> M5 VNS                          |                -> M4 dashboard
                             +-> M6 Genetic Algorithm -----------+
```

## Section 2. My role as Member 1

You own the *noyau ML et données*: the core that turns raw CSV files into one number, f(x), for any subset of features. A search algorithm only knows how to propose vectors; it needs your code to know whether a vector is good. If f(x) were wrong, or different from one algorithm to another, every comparison in the project would be meaningless.

You are responsible for correct data, no data leakage, a fair and reproducible f(x), the common tests, and the reference value f\*.

You are not responsible for the PLNE, Branch & Bound, the metaheuristics, the benchmark or the dashboard.

## Section 3. My five tasks

| Task | In one sentence | Where |
|---|---|---|
| M1a | Load the two CSV files, check them, and reserve 20% of the rows | `src/data_loading.py`, `data/README.md` |
| M1c | Compute f(x) with cross-validation, cache and budget | `src/problem.py` |
| M1b | Check that every solver returns the same kind of result | `src/contract.py`, `tests/` |
| M1e | Evaluate all 32,767 subsets and keep the minimum f\* | `src/exhaustive.py`, `data/references/` |
| M1g | Write the report section | `docs/rapport_membre1_modelisation_donnees.md` |

## Section 4. My actual implementation

### `src/data_loading.py` (M1a)

**Why it exists.** So that everybody uses the same rows, the same columns and the same split.

- `SPECS`: the expected columns of `framingham`, `cervical_sa` and `cervical_sb`, and the type of each feature.
- `find_dataset_file`: finds the CSV in `data/`, or in the folder named by the `FS_DATA_DIR` environment variable.
- `read_table`: checks the column names, turns `NA`, `?` and empty cells into missing values, and refuses unexpected text.
- `load_dataset(name)`: separates X from y and makes the stratified 80/20 split. It returns a `Dataset`.
- `Dataset`: the result, with `X_opt`, `y_opt` (80%), `X_holdout`, `y_holdout` (20%) and `feature_names`. Column j is always bit x[j].
- `save_split`, `describe`: save the row numbers of the split, and print a summary.

**Used by:** `src/problem.py`, `src/exhaustive.py`.

### `src/problem.py` (M1c)

**Why it exists.** It is the evaluator that all solvers share.

- `EvaluationConfig`: α, β, γ, the metric, k, the number of folds and the seed. All defaults live here.
- `Preprocessor`: learns the median or mode, the mean and the standard deviation on training rows, then applies them to other rows.
- `Problem`: the main class.
  - `evaluate(x)` returns f(x). `evaluate_details(x)` also returns the separate terms.
  - `repair(x)` fixes an empty vector by switching on the most relevant feature.
  - `selected_names(x)` and `vector_from_names(names)` convert between bits and names.
  - `holdout_score(x)` gives the final score on the reserved 20%.
  - `stats()` and `reset()` read and clear the cache and the counters.
  - `relevance` and `correlation` are the r and C values that Members 2 and 3 can use.
- `load_problem(name)`: the shortcut everybody calls.
- Exceptions: `InvalidSolutionError`, `EmptySolutionError`, `EvaluationBudgetExceeded`.

**A design choice you may be asked about.** Preprocessing is done once per fold for all columns, and then we pick the columns we need. This gives the same result as preprocessing each subset separately, because each column is treated alone. A test compares our score with an independent scikit-learn pipeline.

**Used by:** every solver, the benchmark, `src/exhaustive.py`.

### `src/contract.py` (M1b)

**Why it exists.** Two project documents give different names to the same results.

- `RESULT_KEYS`: the six names chosen by the README.
- `normalize_result`: converts the other names (`best_x`, `best_cost`, ...).
- `contract_violations`: returns the list of problems in a solver's result. An empty list means it is correct.

**Used by:** `tests/test_contract.py`.

### `src/exhaustive.py` (M1e)

**Why it exists.** To find f\* with certainty.

- `mask_to_vector`: turns the integers 1 to 32,767 into the 32,767 binary vectors.
- `enumerate_subsets`: evaluates all of them on several processes, writes each block to disk and can resume after an interruption. It refuses a problem that has a budget.
- `best_row`: takes the minimum. Ties go to fewer features, then to the smallest integer.
- `summarize`: refuses an incomplete table, recomputes the best cost as a check, then uses the hold-out once.

**Used by:** you, from the command line. Its `fstar.json` file is read by Member 7's benchmark.

### Tests

| File | What it checks |
|---|---|
| `tests/conftest.py` | Creates small synthetic data for the tests |
| `tests/test_data_loading.py` | Columns, targets, missing values, split; also the real files if present |
| `tests/test_problem.py` | Formula, redundancy, folds, leakage, cache, budget |
| `tests/test_exhaustive.py` | True minimum on 6 features, resume, parallel run |
| `tests/test_contract.py` | Dummy solver, then the real solvers |

## Section 5. Tools and technologies

| Tool | What it does | Why you need it |
|---|---|---|
| Python | The project language | Everything is written in it |
| NumPy | Fast arrays | Binary vectors, correlation matrix |
| Pandas | Tables | Reading the CSV files and the results |
| scikit-learn | Machine learning | KNN, stratified folds, scores |
| pytest | Runs tests | Proves that the code does what you say |
| Git | Records versions | Your work is one commit on `feat/problem` |
| GitHub | Hosts the repository | The *pull request* lets the team review before merging |

You do not use SciPy directly (scikit-learn does internally), and you added no new dependency. `multiprocessing`, `json` and `argparse` come with Python.

## Section 6. Mathematical concepts from zero

**Binary vector.** With features (male, age, BMI), x = [1, 0, 1] means "keep male and BMI". This *is* the feature subset.

**Search space.** With 3 features: 2³ = 8 vectors, minus the empty one = 7 candidates.

**Objective function.** `f(x) = 0.80 × (1 − ScoreCV) + 0.15 × (selected / n) + 0.05 × redundancy`. Lower is better. Example with 3 features out of 15, score 0.85 and redundancy 0.20: 0.80 × 0.15 + 0.15 × 0.20 + 0.05 × 0.20 = 0.12 + 0.03 + 0.01 = **0.16**.

**KNN.** To classify a new patient, find the 5 most similar known patients and take the majority vote. If 4 are healthy and 1 is ill, the answer is healthy.

**Cross-validation** (*validation croisée stratifiée à 5 plis*). Cut the data into 5 parts with the same proportion of ill patients. Train on 4 parts, test on the fifth, and rotate. Scores 0.84, 0.86, 0.85, 0.83, 0.87 give ScoreCV = 0.85.

**Imputation.** Filling gaps. For values 1, 2, 9 the median is 2, so a missing value becomes 2. For yes/no columns we use the most frequent value, the mode.

**Standardization.** z = (value − mean) / standard deviation. If the mean age is 50 and the deviation is 10, age 70 becomes 2. Without this, cholesterol (hundreds) would crush sex (0 or 1) in the KNN distance.

**Data leakage** (*fuite de données*). Using test information during training, like seeing the exam before studying. We compute the median, mean and deviation on training rows only, and never touch the hold-out during the search.

**Pearson correlation.** A number from −1 to 1. Near 1 or −1, two columns move together. Near 0, there is no linear link. We use the absolute value.

**Redundancy.** The average correlation of all selected pairs. If three features have pairwise values 0.8, 0.1 and 0.3, redundancy is 1.2 / 3 = 0.4. With one feature there is no pair, so it is 0.

**Memoization** (*cache*). Write down each answer. If the same vector comes back, read the answer instead of recomputing it.

**Evaluation budget.** A maximum number of computations, so that no algorithm wins just by working longer. In `Problem`, repeated vectors are free. Example: requests A, B, A with a budget of 2 are all accepted; a new C is refused.

**Exhaustive enumeration.** Try everything and keep the best. It is slow, but certain.

**f\* versus Z\*.** f\* is the *minimum* of your real f, with KNN. Z\* is the *maximum* of Member 2's simplified linear formula, without KNN. They are like a time in seconds and a score in points: comparing them has no meaning.

## Section 7. Execution guide

Open a terminal **in the repository folder** `fs-metaheuristics-platform`, the one that contains `README.md`. All commands below run from there.

**1. Install**

```bash
git clone https://github.com/imranebiar-jpg/fs-metaheuristics-platform.git
cd fs-metaheuristics-platform
git switch feat/problem                 # until the pull request is merged
python -m venv .venv
.venv\Scripts\Activate.ps1              # Windows PowerShell
# source .venv/bin/activate             # Mac or Linux
python -m pip install -r requirements.txt
```

**2. Add the data.** Copy `framingham_heart_study.csv` and `kag_risk_factors_cervical_cancer.csv` into `data/`. Git ignores them there. Then check them:

```bash
python -m src.data_loading
```

**3. Try the evaluator.** Type `python`, then:

```python
from src.problem import load_problem
problem = load_problem("framingham")
x = problem.vector_from_names(["age", "sysBP"])
print(problem.evaluate(x))
print(problem.evaluate_details(x))
print(problem.stats())
```

**4. Run the tests**

```bash
python -m pytest -rsx
```

**5. Run the exhaustive enumeration** (about 7 minutes on 4 processors)

```bash
python -m src.exhaustive
python -m src.exhaustive --metric f1_macro
```

If it stops, run the same command again and it resumes. `--restart` starts over. `--publish` also copies the summaries to `data/references/`. To compare Member 2's solution, add `--compare age,male,glucose,prevalentStroke`.

**6. Read the results** in `results/exhaustive/framingham_accuracy/`: `evaluations.csv` (32,767 rows), `summary.json`, `summary.md`, `fstar.json`.

**7. With Member 7's benchmark,** once both branches are merged:

```bash
python -m src.benchmark --instances framingham --references data/references/framingham_accuracy_fstar.json
```

## Section 8. Results

### Real dataset results

Both enumerations are complete: 32,767 subsets out of 32,767.

| | Accuracy (default) | F1-macro (extra) |
|---|---|---|
| **f\*** | **0.131462** | **0.388466** |
| Best features | `BPMeds` | `diaBP` |
| ScoreCV | 0.848172 | 0.526917 |
| Hold-out accuracy | 0.847877 | 0.810142 |
| Hold-out F1-macro | 0.458839 | 0.470951 |

**How to read the accuracy column.** 84.8% of the patients are healthy. A "model" that always answers "healthy" is right 84.8% of the time, and that is exactly the ScoreCV of the best subset. We checked: with `BPMeds` alone, KNN never predicts a single ill patient. `prevalentHyp` and `diabetes` tie with it for the same reason. Only 1 of the 32,767 subsets beats 84.8%, and only just (0.849056). So f\* is mathematically correct but medically useless.

**How to read the F1-macro column.** F1-macro gives equal importance to healthy and ill patients, so always answering "healthy" scores only 0.459. The best subset, `diaBP` alone, does predict some ill patients, but it is still a weak model: 0.527 in cross-validation and only 0.471 on the hold-out. The runner-up (`male`, `age`, `sysBP`, `heartRate`) predicts better (ScoreCV 0.571) at almost the same cost (0.389994). With β = 0.15, each extra feature costs 0.01, so it must raise the score by at least 1.25 points to be worth adding. Changing the metric removes the trap, but it does not make KNN good at this problem.

**Never mix the two columns.** An f value measured with accuracy must be compared with the accuracy f\*, and the same for F1-macro.

Member 2's published subset {age, male, glucose, prevalentStroke}, measured with your f: 0.177363 in accuracy (Gap 34.92%, rank 635) and 0.414773 in F1-macro (Gap 6.77%, rank 272). A gap is expected, because the PLNE optimizes another formula. The subset comes from the PDF guide, which used a different 80/20 split.

### Synthetic test results

On this branch: **68 passed, 2 skipped, 1 expected failure** (`xfailed`). The 2 skipped tests are for `vns.py` and `ga.py`, which are empty. The expected failure is `sa.py`, explained below. Together with Member 7's branch, in a temporary copy: 75 passed, 2 skipped, 1 expected failure.

These tests use invented data. They show that the code is correct; they say nothing about medicine. Only three of them read the real CSV files, and they are skipped when the files are absent.

### Results that could not be generated

- No result for VNS or the Genetic Algorithm: those files are still empty.
- No result for Simulated Annealing: `sa.py` stops with an error (`rng.random(0.0, 1.0)` should be `rng.random()`). Member 7 has already reported it to Member 4.
- No f\* for Cervical: 2²⁸ subsets or more is too many. This is the reason for the metaheuristics.

## Section 9. Professor presentation

### Short explanation of the project

> We compare exact methods and metaheuristics to choose the best features for a medical classifier. On 15 features we know the true optimum, so we can measure how close the metaheuristics get. Then we apply them to 32 features, where exact search is impossible.

### My contribution

> I built the common evaluation core: data preparation without leakage, the objective function with fixed folds, a cache and a budget, the contract tests, and the exhaustive reference over 32,767 subsets.

### Oral presentation in French (2 to 3 minutes)

> Bonjour. Je suis responsable du noyau d'apprentissage et des données, c'est-à-dire de la partie commune à tous nos algorithmes.
>
> Notre problème est de choisir les variables les plus utiles pour prédire une maladie. Une solution est un vecteur binaire : 1 si on garde la variable, 0 sinon. Avec 15 variables, il existe déjà 32 767 sous-ensembles non vides.
>
> Pour comparer ces sous-ensembles, j'ai programmé une fonction objectif à minimiser. Elle combine trois éléments : l'erreur de prédiction, avec un poids de 0,80 ; le nombre de variables, avec un poids de 0,15 ; et la redondance entre variables, avec un poids de 0,05. L'erreur est mesurée par un classifieur KNN, avec k égal à 5, en validation croisée stratifiée à cinq plis.
>
> J'ai fait attention à deux points. D'abord, éviter les fuites de données : 20 % des patients sont mis de côté dès le début, et l'imputation et la standardisation sont apprises seulement sur les plis d'apprentissage. Ensuite, garantir une comparaison équitable : tous les algorithmes utilisent les mêmes plis, et un cache évite de recalculer une solution déjà vue.
>
> J'ai ensuite calculé la référence exacte sur Framingham en évaluant les 32 767 sous-ensembles. Avec l'accuracy, f étoile vaut 0,1315, et la meilleure solution contient une seule variable. Mais ce résultat est trompeur : environ 85 % des patients ne sont pas malades, et ce modèle prédit simplement que personne n'est malade.
>
> J'ai donc refait l'énumération complète avec le F1-macro, qui donne la même importance aux deux classes. Cette fois, l'optimum vaut 0,3885 avec la pression diastolique seule. Le modèle détecte enfin des malades, mais il reste faible : le KNN est limité sur ces données, et le poids donné à la parcimonie favorise les petits sous-ensembles. C'est pourquoi je recommande cette métrique pour la suite du projet.
>
> Enfin, cette référence f étoile ne doit pas être confondue avec Z étoile, l'optimum du modèle linéaire résolu par le Membre 2. Ce sont deux fonctions différentes. Merci.

### Likely questions

1. **Why exclude the empty vector?** A classifier needs at least one input. `repair` switches on the most relevant feature instead.
2. **Why KNN?** It is simple and fast to train, and it is sensitive to useless features, so the choice of features really matters. The classifier can be replaced.
3. **Why standardize?** KNN uses distances. Without it, the feature with the largest numbers would dominate.
4. **How do you avoid data leakage?** The median, mode, mean and deviation come only from the training folds, and the hold-out is never used in f. Tests verify both.
5. **Why keep a hold-out if you have cross-validation?** We choose the best of thousands of subsets using the CV score, so that score becomes optimistic. The hold-out was not used for the choice.
6. **Why is one feature optimal with accuracy?** The classes are imbalanced. Always predicting "healthy" gets 84.8%, and one feature costs the least in parsimony.
7. **Then why not simply change the metric?** Accuracy was the agreed default, so I kept it, reported the problem and computed the F1-macro reference too. The team and the professor decide.
8. **What is the difference between f\* and Z\*?** f\* is the minimum of the wrapper function with KNN. Z\* is the maximum of a linear mRMR formula. A Gap must use the reference of the same function.
9. **How do you know the enumeration is complete?** The program checks that integers 1 to 32,767 each appear exactly once, and refuses to write a summary otherwise.
10. **Does the exhaustive search respect the budget?** No, on purpose. The budget makes the metaheuristics comparable. An exact reference must see everything.
11. **What does the cache change?** Only the time, never the value. A repeated vector is read from memory and does not use the budget in `Problem`.
12. **Is the optimum valid for another split or seed?** Not necessarily. f\* is exact for this split, these folds and these parameters, which are all recorded in `summary.json`.
13. **Why keep constant columns?** Removing them would shift the indices. After standardization they equal 0 and do not affect KNN.
14. **Why two Cervical scenarios?** The `Dx` columns may reveal a diagnosis already made. S-B removes them to stay realistic.

## Section 10. Other members' responsibilities

| Member | Work | Link with yours |
|---|---|---|
| M2 | PLNE and *Branch & Bound*, Z\* | Can use `relevance` and `correlation`; you evaluate their subset with f |
| M3 | Random and greedy construction, *Recherche Tabou* | Calls `evaluate`. The current `tabu.py` passes your contract tests |
| M4 | *Recuit Simulé*, dashboard | Calls `evaluate`. `sa.py` has a known error to fix |
| M5 | *Recherche à Voisinage Variable*, analysis | Calls `evaluate`; its test starts automatically once `solve()` exists |
| M6 | *Algorithme Génétique* | Should call `repair` after crossover and mutation |
| M7 | Benchmark, coordination, report | Uses `load_problem`, `evaluate`, `holdout_score` and `fstar.json` |

**Still to agree with the team**

1. Accuracy or F1-macro for the whole campaign.
2. Member 7: replace `wine`, `breast_cancer`, `sonar` with `framingham`, `cervical_sa`, `cervical_sb` in `INSTANCES`. Until then, pass `--instances`.
3. Budget: count distinct evaluations (`Problem`) or all calls (`benchmark.py`).
4. Update the dataset list in the README.
