# Plateforme de Sélection de Caractéristiques par Méthodes Exactes et Métaheuristiques

Projet de Recherche Opérationnelle (ENSA) : comparaison d'approches exactes et de métaheuristiques pour la sélection de caractéristiques (*feature selection*) en apprentissage automatique.

## Objectif

Pour un jeu de données de `n` variables, il existe `2^n` sous-ensembles possibles, ce qui rend l'énumération impossible dès que `n` dépasse une vingtaine. Ce projet compare deux approches :

- **Phase exacte** (petites instances, n ≤ 15) : PLNE 0-1 et Branch & Bound, pour obtenir l'optimum global `f*`.
- **Phase approchée** : heuristiques constructives et 4 métaheuristiques, étalonnées par rapport à `f*` :
  - Recherche Tabou (RT)
  - Recuit Simulé (RS)
  - Recherche à Voisinage Variable (RVV / VNS)
  - Algorithme Génétique (AG)

## Fonction objectif

```
min f(x) = α·(1 − ScoreCV(x)) + β·(Σxj / n) + γ·Redondance(x)
```

Valeurs par défaut : α = 0,80, β = 0,15, γ = 0,05.

## Structure du projet

```
fs-metaheuristics-platform/
├── data/                  # Jeux de données
├── src/
│   ├── problem.py         # Données, validation croisée, f(x), cache
│   ├── exact_solver.py    # PLNE 0-1 et Branch & Bound
│   ├── constructive.py    # Heuristiques initiales
│   ├── meta/              # tabu.py, sa.py, vns.py, ga.py
│   ├── benchmark.py       # Expérimentations multi-exécutions
│   └── analysis.py        # Tableaux statistiques et courbes de convergence
├── app/dashboard.py       # Interface Streamlit
├── tests/                 # Tests (dont test_contract.py)
├── results/               # Résultats des campagnes (non versionnés)
├── report/                # Rapport et soutenance
└── docs/                  # Documentation (répartition et ordonnancement)
```

## Installation

```bash
git clone https://github.com/imranebiar-jpg/fs-metaheuristics-platform.git
cd fs-metaheuristics-platform
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
# source .venv/bin/activate       # Mac / Linux
python -m pip install -r requirements.txt
```

## Utilisation

```bash
python -m pytest                           # lancer les tests
python -m src.benchmark --pilote           # essai rapide : Framingham, 3 graines
python -m src.benchmark                    # campagne expérimentale complète
python -m streamlit run app/dashboard.py   # tableau de bord
```

## Interface commune des solveurs

Chaque algorithme expose `solve(problem, seed, **params)` et retourne un dictionnaire contenant :

| Clé | Description |
|---|---|
| `best_solution` | Vecteur binaire NumPy de taille `(n,)` |
| `best_fitness` | Meilleure valeur de f(x) |
| `selected_features` | Indices des caractéristiques retenues |
| `history` | Meilleure valeur de f(x) à chaque itération |
| `evaluations` | Nombre d'appels à la fonction objectif |
| `exec_time` | Temps CPU écoulé (secondes) |

Le paramètre `seed` garantit la reproductibilité : une même graine donne exactement les mêmes résultats.

## Protocole expérimental

- Jeux de données : Framingham (n = 15), Cervical S-B (n = 28) et Cervical S-A (n = 32). Voir `data/README.md`.
- 10 exécutions indépendantes par métaheuristique, avec graines fixées (`seed`).
- Même budget d'évaluations et mêmes partitions de validation croisée pour tous les algorithmes.
- Mesures : qualité (fmin, moyenne, écart-type, Gap %), parcimonie, précision sur test (hold-out 20 %), temps de calcul et vitesse de convergence.

## Équipe et répartition des rôles

| Membre | Rôle principal | Responsabilité secondaire | Fichiers |
|---|---|---|---|
| Membre 1 | Noyau ML et données | Tests de contrat, référence exhaustive | `src/problem.py`, `data/`, `tests/test_contract.py` |
| Membre 2 | Phase exacte : PLNE et Branch & Bound | Étude du seuil d'explosion combinatoire | `src/exact_solver.py` |
| Membre 3 | Heuristiques constructives et Recherche Tabou | — | `src/constructive.py`, `src/meta/tabu.py` |
| Membre 4 | Recuit Simulé | Tableau de bord Streamlit | `src/meta/sa.py`, `app/dashboard.py` |
| Membre 5 | Recherche à Voisinage Variable | Analyse et visualisation des résultats | `src/meta/vns.py`, `src/analysis.py` |
| Membre 6 | Algorithme Génétique | Étude de sensibilité de pm et Npop | `src/meta/ga.py` |
| Membre 7 | Benchmark et coordination | Assemblage du rapport, suivi Git | `src/benchmark.py`, `report/` |

Par rapport au cahier des charges initial, le tableau de bord passe du Membre 7 au Membre 4, et le module `src/analysis.py` est confié au Membre 5. Chaque membre rédige la section du rapport correspondant à son module ; le Membre 7 assemble.

## Organisation du travail

Le détail des tâches (description, responsable, prédécesseurs, livrables) est dans `docs/Repartition_et_Ordonnancement_simple.pdf`. Le travail se déroule en 4 phases successives :

1. **Cadrage et noyau commun** : `problem.py` avec cache, contrat `solve()` gelé, tests de contrat, squelettes des 4 solveurs.
2. **Phase exacte et initialisation** : PLNE, Branch & Bound, extraction de `f*`, heuristiques constructives, protocole du benchmark.
3. **Métaheuristiques** : Tabou, Recuit Simulé, VNS et Algorithme Génétique complets, testés et comparés à `f*`.
4. **Benchmark, plateforme et rapport** : campagne complète, tableau de bord, rapport comparatif, démonstration, tag `v1.0`.

### Workflow Git

- Une branche par fonctionnalité : `feat/problem`, `feat/exact`, `feat/tabu`, `feat/sa`, `feat/vns`, `feat/ga`, `feat/benchmark`, `feat/dashboard`, `feat/analysis`.
- Aucune fusion dans `main` sans pull request relue et tests verts (`python -m pytest`).
- Une issue GitHub par tâche.

## Encadrement

Projet réalisé dans le cadre du module de Recherche Opérationnelle, ENSA. Année universitaire 2026/2027.