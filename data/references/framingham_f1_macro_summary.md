# Référence exhaustive : framingham, f1_macro

- Sous-ensembles évalués : 32767 sur 32767 (énumération complète)
- **f\* = 0.388466**
- Variables optimales : diaBP
- ScoreCV = 0.526917, |S|/n = 0.066667, redondance = 0.000000
- Accuracy d'une prédiction toujours majoritaire : 0.848172 (optimisation), 0.847877 (hold-out)
- Hold-out de la solution optimale : accuracy 0.810142, F1-macro 0.470951
- Poids : alpha=0.8, beta=0.15, gamma=0.05 ; KNeighborsClassifier, k=5 ; 5 plis, graine 42
- Durée : 458.0 s avec 4 processus

## Les 10 meilleurs sous-ensembles

| Rang | f(x) | ScoreCV | Redondance | Variables |
|---|---|---|---|---|
| 1 | 0.388466 | 0.526917 | 0.000000 | diaBP |
| 2 | 0.389994 | 0.570656 | 0.130384 | male, age, sysBP, heartRate |
| 3 | 0.390251 | 0.551462 | 0.028409 | male, prevalentStroke, prevalentHyp |
| 4 | 0.395980 | 0.543008 | 0.207716 | age, diaBP |
| 5 | 0.397709 | 0.546987 | 0.105976 | age, prevalentStroke, diaBP |
| 6 | 0.397830 | 0.559661 | 0.111183 | age, prevalentStroke, prevalentHyp, glucose |
| 7 | 0.398311 | 0.535378 | 0.132258 | age, BMI |
| 8 | 0.398312 | 0.561635 | 0.152414 | age, education, sysBP, heartRate |
| 9 | 0.398693 | 0.544010 | 0.078031 | male, age, BMI |
| 10 | 0.398922 | 0.555841 | 0.071887 | education, cigsPerDay, sysBP, glucose |

## Solutions comparées avec la même fonction f

| Variables | f(x) | Gap par rapport à f\* | Rang |
|---|---|---|---|
| age, male, glucose, prevalentStroke | 0.414773 | 6.77 % | 272 |
