# Modélisation et données

*Section du rapport rédigée par le Membre 1 (tâches M1a, M1b, M1c, M1e, M1g). ENSA Marrakech, GI2, 2026/2027.*

## 1. Sélection de caractéristiques en apprentissage supervisé

En classification supervisée, un modèle apprend à prédire une classe y à partir de n variables explicatives. Certaines variables sont utiles ; d'autres sont sans rapport avec la cible ou répètent une information déjà présente. La sélection de caractéristiques cherche un sous-ensemble réduit de variables qui conserve une bonne qualité de prédiction. Le modèle obtenu est plus simple à interpréter, moins coûteux et souvent moins sujet au surapprentissage.

Nous suivons une approche *wrapper* : la qualité d'un sous-ensemble est mesurée en entraînant réellement un classifieur sur ce sous-ensemble.

## 2. Représentation binaire et espace admissible

Une solution est un vecteur x = (x₁, …, xₙ) ∈ {0, 1}ⁿ, où xⱼ = 1 si la variable j est retenue. On note S(x) l'ensemble des variables retenues. Un classifieur a besoin d'au moins une variable ; l'espace admissible est donc

F = {0, 1}ⁿ \ {0ₙ}, avec |F| = 2ⁿ − 1.

| Instance | n | Taille de F |
|---|---|---|
| Framingham (phase exacte) | 15 | 32 767 |
| Cervical S-B (sans `Dx:*`) | 28 | 268 435 455 |
| Cervical S-A (complet) | 32 | 4 294 967 295 |

**Réparation.** Un opérateur de voisinage ou de mutation peut produire le vecteur nul. `Problem.repair` active alors la variable de plus forte pertinence rⱼ = |corr(zⱼ, y)|, calculée sur la partition d'optimisation. C'est la variante déterministe de la règle du document de modélisation (section 6.3). Un même vecteur nul est donc toujours réparé de la même façon. `Problem.evaluate` refuse le vecteur nul au lieu de le réparer en silence : sinon, un solveur pourrait conserver un vecteur nul associé au coût d'une autre solution.

## 3. Fonction objectif wrapper

f(x) = α · (1 − ScoreCV(x)) + β · |S(x)| / n + γ · Redondance(x), à minimiser.

| Terme | Poids par défaut | Rôle |
|---|---|---|
| 1 − ScoreCV(x) | α = 0,80 | erreur de prédiction |
| \|S(x)\| / n | β = 0,15 | parcimonie |
| Redondance(x) | γ = 0,05 | corrélation entre variables retenues |

Les poids sont positifs ou nuls et de somme 1, ce que vérifie le code. Chaque terme est dans [0, 1], donc f(x) aussi.

**Redondance.** C'est la moyenne des |ρᵢⱼ| (Pearson) sur les paires distinctes de variables retenues ; elle vaut 0 si une seule variable est retenue. La matrice est calculée une fois sur la partition d'optimisation, après imputation. La corrélation avec une variable constante n'est pas définie ; nous la fixons à 0.

## 4. ScoreCV : KNN et validation croisée stratifiée

Le classifieur par défaut est le KNN avec k = 5 : une observation reçoit la classe majoritaire de ses cinq plus proches voisins, pour la distance euclidienne. Le classifieur est interchangeable.

La partition d'optimisation est divisée en cinq plis stratifiés, c'est-à-dire de même proportion de classes. Chaque pli sert une fois de validation, les quatre autres d'apprentissage ; ScoreCV est la moyenne des cinq scores. Les plis sont créés une seule fois avec une graine fixe (42). Toutes les solutions et tous les algorithmes sont donc comparés sur les mêmes plis.

La métrique par défaut est l'accuracy ; le F1-macro est disponible par configuration. La section 9 montre que ce choix est déterminant.

**Égalités de distance.** Quand les variables retenues sont surtout binaires, beaucoup de voisins sont à égale distance, et le choix des cinq voisins dépend de l'algorithme de recherche. Nous fixons donc `algorithm="kd_tree"`. Avec le mode automatique de scikit-learn, l'algorithme peut changer selon le nombre de variables.

## 5. Données et prétraitement

**Chargement.** `src/data_loading.py` vérifie que les colonnes correspondent exactement au schéma attendu, convertit les marqueurs `NA`, `?` et vides en valeurs manquantes, et refuse toute valeur non numérique inattendue. Les quatre diagnostics de Cervical (`Hinselmann`, `Schiller`, `Citology`, `Biopsy`) ne sont jamais dans X ; `Biopsy` est la cible.

**Scénarios Cervical.** S-A garde les 32 variables. S-B retire `Dx:Cancer`, `Dx:CIN`, `Dx:HPV` et `Dx`, qui peuvent refléter un diagnostic déjà posé.

**Hold-out.** Un découpage stratifié réserve 20 % des lignes. On obtient 3 392 lignes d'optimisation et 848 de hold-out pour Framingham, 686 et 172 pour Cervical. Le hold-out ne sert qu'à évaluer la solution finale d'une recherche.

**Imputation.** Médiane pour les variables continues ; mode pour les variables binaires, ordinales et les petits comptages.

**Standardisation.** z = (v − μ) / σ. Elle est indispensable au KNN : sans elle, `totChol` (107 à 696) dominerait `male` (0 ou 1) dans la distance.

**Variables constantes.** Le document de modélisation prévoit de les supprimer. Nous les conservons, car leur suppression décalerait les indices de x. Une fois standardisées, elles valent 0 et n'ont aucun effet sur le KNN ; les retenir ne fait qu'augmenter le terme de parcimonie. Trois variables de Cervical sont concernées dans la partition d'optimisation.

## 6. Prévention des fuites de données

Une fuite se produit quand une information de validation ou de test influence l'apprentissage. Nos garanties sont les suivantes :

- médiane, mode, moyenne et écart-type sont appris sur les quatre plis d'apprentissage, puis appliqués au pli de validation ;
- corrélations et pertinences n'utilisent que la partition d'optimisation ;
- le hold-out n'intervient dans aucun calcul de f(x).

Des tests automatiques le vérifient : modifier fortement les lignes de validation ne change pas les données d'apprentissage du pli, et modifier le hold-out ne change pas f(x).

La matrice de corrélation, elle, utilise toute la partition d'optimisation, comme le demande le document de modélisation. Elle ne dépend pas de y et ne concerne que le terme de redondance.

## 7. Mémoïsation et budget d'évaluations

Le calcul de f(x) demande cinq apprentissages. Chaque résultat est donc mis en cache, avec le vecteur binaire normalisé comme clé : un vecteur déjà vu est servi sans recalcul. L'objet compte les demandes, les calculs réels et les succès du cache ; `reset()` remet tout à zéro entre deux exécutions.

Un budget facultatif limite le nombre de calculs **distincts**, comme dans le document de modélisation. Un succès du cache ne consomme rien ; une évaluation de trop lève `EvaluationBudgetExceeded`.

**Point à harmoniser.** Le cahier des charges (section 6.3) et `benchmark.py` comptent tous les appels à f, cache compris. Les deux règles sont équitables, mais elles ne donnent pas les mêmes nombres. L'équipe doit en retenir une seule pour le rapport.

## 8. Interface avec les autres modules

`load_problem(nom)` retourne un problème neuf. Les solveurs utilisent `problem.n`, `problem.evaluate(x)`, `problem.repair(x)`, `problem.feature_names` et `problem.relevance`. Le Membre 2 peut lire r et C dans `problem.relevance` et `problem.correlation`. Le benchmark appelle aussi `problem.holdout_score(x)`.

Le contrat retenu est celui du README : `best_solution`, `best_fitness`, `selected_features`, `history`, `evaluations`, `exec_time`. Le document de modélisation emploie d'autres noms (`best_x`, `best_cost`, …) ; `normalize_result`, dans `src/contract.py`, assure la conversion.

## 9. Référence exhaustive f\* sur Framingham

L'énumération évalue les 32 767 sous-ensembles non vides avec la même fonction f que les métaheuristiques, sans budget ni arrêt anticipé. Le calcul est réparti sur plusieurs processus, enregistré par blocs et peut reprendre après une interruption.

| | Accuracy (défaut) | F1-macro (complément) |
|---|---|---|
| Sous-ensembles évalués | 32 767 / 32 767 | 32 767 / 32 767 |
| **f\*** | **0,131462** | **0,388466** |
| Variables optimales | `BPMeds` | `diaBP` |
| ScoreCV | 0,848172 | 0,526917 |
| Accuracy hold-out | 0,847877 | 0,810142 |
| F1-macro hold-out | 0,458839 | 0,470951 |
| Durée (4 processus) | 401 s | 458 s |

**L'optimum en accuracy est dégénéré.** Framingham compte 84,8 % de patients sans maladie. Prédire « pas de risque » pour tout le monde donne déjà une accuracy de 0,848172 sur la partition d'optimisation, soit exactement le ScoreCV de la solution optimale. Nous avons vérifié qu'avec `BPMeds` seule, le KNN ne prédit aucun cas positif dans les cinq plis. Trois solutions sont à égalité (`BPMeds`, `prevalentHyp`, `diabetes`) pour la même raison. Sur les 32 767 sous-ensembles, un seul dépasse ce seuil (0,849056, avec quatre variables). L'énumération est correcte : c'est la métrique qui récompense un modèle sans pouvoir prédictif.

**Le F1-macro ne récompense plus ce modèle constant**, car il donne le même poids aux deux classes. L'optimum `diaBP` prédit bien des cas positifs, mais il reste faible : F1-macro de 0,527 en validation croisée et de 0,471 sur le hold-out, contre 0,459 pour la prédiction toujours majoritaire. Le deuxième sous-ensemble (`male`, `age`, `sysBP`, `heartRate`) a un meilleur ScoreCV (0,571) et un coût presque égal (0,389994). Le meilleur ScoreCV de tous vaut 0,586, avec 8 variables. Avec β = 0,15, chaque variable ajoutée coûte 0,01, soit l'équivalent de 1,25 point de score : la parcimonie pèse donc beaucoup dans ce résultat.

**Recommandation.** Le document de modélisation (section 10) prévoit de remplacer l'accuracy si les classes sont fortement déséquilibrées. C'est le cas ici, et encore plus pour `Biopsy` (6,4 % de positifs). Nous proposons le F1-macro pour toute la campagne, sous réserve de validation par l'équipe et par l'encadrante. L'équipe peut aussi discuter le poids β ou un classifieur mieux adapté au déséquilibre. Tant que ce choix n'est pas fait, l'accuracy reste la valeur par défaut. Un Gap n'a de sens que si f\* et f_méta utilisent la même métrique.

**Limite.** Le hold-out ne contient que 848 patients ; de petits écarts de score n'y sont pas significatifs.

## 10. f\* et Z\* : deux références distinctes

| | f\* | Z\* |
|---|---|---|
| Fonction | wrapper f(x), avec KNN | mRMR linéaire Z(x, y) |
| Sens | minimum | maximum |
| Méthode | énumération (Membre 1) | PLNE et Branch & Bound (Membre 2) |

Les deux valeurs ne se comparent pas. En revanche, on peut évaluer avec f le sous-ensemble trouvé par le PLNE. Le guide de la phase exacte donne {age, male, glucose, prevalentStroke} pour K = 5 et λ = 0,5. Avec notre f :

| Métrique | f(x) | Gap par rapport à f\* | Rang sur 32 767 |
|---|---|---|---|
| Accuracy | 0,177363 | 34,92 % | 635 |
| F1-macro | 0,414773 | 6,77 % | 272 |

Ce sous-ensemble est repris du guide, dont la partition 80/20 diffère de la nôtre ; il faudra refaire ce calcul avec le résultat final du Membre 2. Un Gap non nul est normal : le PLNE optimise un autre objectif.

## 11. Écarts et points à valider

| Sujet | Constat | Choix actuel |
|---|---|---|
| Métrique | accuracy dégénérée sur Framingham | accuracy par défaut, F1-macro recommandé |
| Budget | appels (cahier) ou évaluations distinctes (modélisation) | distinctes dans `Problem`, appels dans `benchmark.py` |
| Jeux de données | README et `benchmark.py` citent encore Wine, Breast Cancer, Sonar | Framingham et Cervical |
| `MRMRProblem` | attribuée au Membre 1 par le cahier, absente de la répartition mise à jour | non implémentée ; r et C sont fournis |
| Pertinence rⱼ | information mutuelle (cahier) ou \|corrélation\| (guide) | \|corrélation\|, pour la réparation seulement |
| Contraintes du PLNE | 317 (modélisation) ou 316 (guide) | à trancher par le Membre 2 : 316 lignes si la cardinalité est une contrainte à deux bornes, 317 si elle est écrite en deux lignes |
| Imputation | mode pour les discrètes (modélisation), médiane partout (guide) | mode pour les discrètes |
