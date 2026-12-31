# Plan du rapport final

Chaque membre rédige la section de son module ; M7 assemble (tâche F6). Merci de déposer votre section en Markdown dans `report/` ou `docs/`, avec les chiffres tirés des fichiers de `results/`.

| N° | Section | Responsable | Tâche | État |
|---|---|---|---|---|
| 1 | Introduction : contexte, problème, objectifs | M7 | F6 | à rédiger |
| 2 | Modélisation et données | M1 | M1g | rédigée (`docs/rapport_membre1_modelisation_donnees.md`) |
| 3 | Phase exacte : PLNE et Branch & Bound | M2 | B6 | en attente |
| 4 | Heuristiques constructives et Recherche Tabou | M3 | C6 | en attente |
| 5 | Recuit Simulé | M4 | D7 | en attente |
| 6 | Recherche à Voisinage Variable | M5 | E6 | en attente |
| 7 | Algorithme Génétique | M6 | G6 | en attente |
| 8 | Protocole expérimental et mesures | M7 | F1, F2 | rédigée (`section_benchmark.md`) |
| 9 | Résultats et analyse comparative | M7, avec les figures de M5 | F4, E5, E6 | attend la campagne complète |
| 10 | Conclusion et perspectives | M7 | F6 | attend les résultats |

## Contenu demandé pour les sections 3 à 7

- principe de la méthode et pseudo-code ;
- choix propres à notre problème (voisinage, réparation du vecteur nul, critère d'arrêt) ;
- hyperparamètres retenus et comment ils ont été réglés ;
- Gap par rapport à la référence sur Framingham ;
- limites observées.

## Section 9 : ce que l'on comparera

1. Qualité : f_min, moyenne et Gap par instance.
2. Stabilité : écart-type sur les 10 graines.
3. Convergence : courbes et nombre d'évaluations pour atteindre 99 % du score final.
4. Temps CPU.
5. Compromis entre précision hold-out, nombre de variables et temps.

## À décider en équipe avant la campagne complète

| Question | Choix possibles | Pourquoi c'est important |
|---|---|---|
| Métrique de ScoreCV | accuracy ou F1-macro | en accuracy, l'optimum de Framingham équivaut à prédire toujours « pas de risque » ; M1 recommande le F1-macro |
| Unité du budget | tous les appels à f(x), ou seulement les calculs distincts | un algorithme qui revient sur des solutions connues est pénalisé dans le premier cas seulement |
| Valeur du budget | 500 par défaut dans `benchmark.py` | elle doit être la même pour tous les algorithmes |
