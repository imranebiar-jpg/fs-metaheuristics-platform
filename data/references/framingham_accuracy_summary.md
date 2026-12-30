# Référence exhaustive : framingham, accuracy

- Sous-ensembles évalués : 32767 sur 32767 (énumération complète)
- **f\* = 0.131462**
- Variables optimales : BPMeds
- ScoreCV = 0.848172, |S|/n = 0.066667, redondance = 0.000000
- Accuracy d'une prédiction toujours majoritaire : 0.848172 (optimisation), 0.847877 (hold-out)
- Hold-out de la solution optimale : accuracy 0.847877, F1-macro 0.458839
- Poids : alpha=0.8, beta=0.15, gamma=0.05 ; KNeighborsClassifier, k=5 ; 5 plis, graine 42
- Durée : 401.0 s avec 4 processus

## Les 10 meilleurs sous-ensembles

| Rang | f(x) | ScoreCV | Redondance | Variables |
|---|---|---|---|---|
| 1 | 0.131462 | 0.848172 | 0.000000 | BPMeds |
| 2 | 0.131462 | 0.848172 | 0.000000 | prevalentHyp |
| 3 | 0.131462 | 0.848172 | 0.000000 | diabetes |
| 4 | 0.131934 | 0.847583 | 0.000000 | prevalentStroke |
| 5 | 0.139479 | 0.838151 | 0.000000 | heartRate |
| 6 | 0.140664 | 0.836669 | 0.000000 | glucose |
| 7 | 0.141843 | 0.835196 | 0.000000 | diaBP |
| 8 | 0.142113 | 0.847583 | 0.003588 | education, BPMeds |
| 9 | 0.142424 | 0.848172 | 0.019235 | education, currentSmoker |
| 10 | 0.143574 | 0.847288 | 0.028098 | currentSmoker, prevalentStroke |

## Solutions comparées avec la même fonction f

| Variables | f(x) | Gap par rapport à f\* | Rang |
|---|---|---|---|
| age, male, glucose, prevalentStroke | 0.177363 | 34.92 % | 635 |
