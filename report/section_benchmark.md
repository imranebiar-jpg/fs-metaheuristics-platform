# Protocole expérimental et mesures de performance

*Section rédigée par le Membre 7 (tâches F1 et F2).*

## 1. Objectif

Les quatre métaheuristiques étudiées (Recherche Tabou, Recuit Simulé, VNS, Algorithme Génétique) contiennent toutes une part de hasard. Une seule exécution ne suffit donc pas pour les comparer. Le protocole ci-dessous vise à ce qu'une différence observée vienne de l'algorithme, et non des conditions de l'essai. Il est programmé dans `src/benchmark.py`.

## 2. Plan d'expérience

La campagne exécute chaque algorithme sur chaque instance avec chaque graine.

| Élément | Valeur prévue |
|---|---|
| Algorithmes | Tabou, Recuit Simulé, VNS, Algorithme Génétique |
| Instances | Framingham (n = 15), Cervical S-B (n = 28), Cervical S-A (n = 32) |
| Graines | 0 à 9, soit 10 exécutions par couple algorithme-instance |
| Budget | 500 évaluations de f(x) par exécution (à confirmer) |
| Total | 4 × 3 × 10 = 120 exécutions |

Une campagne pilote, limitée à Framingham et à 3 graines, précède la campagne complète. Elle sert à repérer les erreurs, pas à conclure sur les algorithmes.

## 3. Équité de la comparaison

**Mêmes données.** Tous les algorithmes utilisent le même hold-out et les mêmes plis de validation croisée, fixés par une graine commune (42).

**Même budget.** Les algorithmes n'ont pas la même notion d'itération : une itération du Tabou examine jusqu'à n voisins, une itération du Recuit Simulé un seul. Compter les itérations n'aurait donc pas de sens. Nous limitons le nombre d'appels à f(x). Le compteur est dans le benchmark et non dans les solveurs : un algorithme qui dépasse le budget est interrompu, et sa meilleure solution est conservée.

**Un problème neuf par exécution.** Les valeurs de f(x) sont mises en cache. Si le cache était partagé, le deuxième algorithme profiterait des calculs du premier et son temps serait sous-estimé. Le problème est donc recréé avant chaque exécution.

**Mêmes graines.** Les graines sont identiques pour tous les algorithmes et enregistrées avec les résultats, ce qui permet de rejouer une exécution.

**Vérification des résultats.** La valeur de f(x) retenue est recalculée à partir de la solution retournée. Tout écart au contrat commun est signalé. Une exécution qui échoue est comptée à part, sans arrêter la campagne.

## 4. Mesures

Les exécutions en erreur sont exclues des moyennes et leur nombre est indiqué.

| Mesure | Définition |
|---|---|
| f_min | meilleure valeur de f(x) sur toutes les graines |
| Moyenne | moyenne des valeurs finales de f(x) |
| Écart-type | écart-type d'échantillon de ces valeurs ; il mesure la stabilité |
| Gap (%) | 100 × \|f − f\*\| / \|f\*\|, calculé pour f_min et en moyenne |
| Nombre de variables | taille moyenne du sous-ensemble retenu |
| Précision hold-out | score moyen sur les 20 % de données jamais utilisées pendant la recherche |
| Temps CPU | temps processeur moyen d'une exécution |
| Évaluations à 99 % | première évaluation où le meilleur f(x) connu est à 1 % ou moins de sa valeur finale |
| Évaluations distinctes | nombre de solutions réellement calculées, hors cache |

**Référence du Gap.** f\* est le minimum de f(x) obtenu par énumération des 32 767 sous-ensembles de Framingham (Membre 1). On n'utilise pas l'optimum du PLNE : il porte sur un autre objectif et les deux valeurs ne sont pas comparables. f\* dépend aussi de la métrique : 0,131462 en accuracy et 0,388466 en F1-macro. Pour les instances Cervical, l'énumération est hors de portée ; aucun Gap n'est calculé et les algorithmes sont comparés entre eux.

**Évaluations à 99 %.** Comme f(x) est minimisée, « 99 % du score final » est traduit par « au plus 1 % au-dessus de la valeur finale ». Cette mesure indique la vitesse de convergence, pas la qualité : un algorithme bloqué très tôt sur une mauvaise solution obtient une petite valeur. Il faut la lire avec le Gap.

## 5. Limites

- La précision hold-out porte sur 848 patients pour Framingham et 172 pour Cervical : de petits écarts n'y sont pas significatifs.
- Dix exécutions donnent une estimation encore imprécise de l'écart-type.
- Les temps dépendent de la machine ; toute la campagne doit être lancée sur le même ordinateur.
- Le budget compte tous les appels à f(x), même servis par le cache. Le nombre d'évaluations distinctes est enregistré à côté.

## 6. Reproduire les essais

```bash
python -m src.benchmark --pilote --metric f1_macro    # essai rapide
python -m src.benchmark --metric f1_macro             # campagne complète
```

Chaque campagne crée un dossier dans `results/` avec les réglages (`config.json`), le détail de chaque exécution (`runs.csv`), les courbes de convergence (`runs.jsonl`) et le tableau de synthèse (`summary.csv`).
