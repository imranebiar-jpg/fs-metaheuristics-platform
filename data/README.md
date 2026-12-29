# Données du projet

Les CSV bruts ne sont pas versionnés (`data/.gitignore`). Chaque membre les copie dans ce dossier, sans les renommer :

| Fichier | Lignes | Colonnes | Phase | Manquants |
|---|---|---|---|---|
| `framingham_heart_study.csv` | 4 240 | 16 | exacte (n = 15) | `NA` |
| `kag_risk_factors_cervical_cancer.csv` | 858 | 36 | métaheuristiques (n = 32 ou 28) | `?` |

Pour les ranger ailleurs, définir la variable d'environnement `FS_DATA_DIR`.

Vérification, depuis la racine du dépôt :

```bash
python -m src.data_loading
```

## Provenance

Les deux fichiers ont été fournis au Membre 1 avec les documents du projet. Leurs noms correspondent à des jeux publics connus (étude de Framingham ; « Cervical cancer (Risk Factors) » de l'UCI, diffusé aussi sur Kaggle). La page exacte de téléchargement n'est pas indiquée dans nos documents : **à compléter par l'équipe pour la bibliographie**. Empreintes SHA-256 des fichiers utilisés :

```
2c0e57dc0361b420becf1facec0a054af06c420eae0ae2faf0fdc8591fadb018  framingham_heart_study.csv
8df193ad5c9ff4288fb4c401eef70dcd2cbda404ce7f82ac74c68cfc960ab063  kag_risk_factors_cervical_cancer.csv
```

## Instances

| Nom à passer à `load_problem` | n | Cible | Contenu |
|---|---|---|---|
| `framingham` | 15 | `TenYearCHD` | toutes les variables |
| `cervical_sa` | 32 | `Biopsy` | scénario S-A, avec les 4 variables `Dx:*` |
| `cervical_sb` | 28 | `Biopsy` | scénario S-B, sans `Dx:Cancer`, `Dx:CIN`, `Dx:HPV`, `Dx` |

`Hinselmann`, `Schiller`, `Citology` et `Biopsy` ne sont jamais dans X. L'ordre des variables est celui de `SPECS` dans `src/data_loading.py` ; il fixe la correspondance entre le bit `x[j]` et `feature_names[j]`.

## Constats sur les fichiers réels

- Les en-têtes correspondent exactement au schéma attendu.
- Classes déséquilibrées : 15,2 % de positifs pour `TenYearCHD`, 6,4 % pour `Biopsy`.
- Framingham : 7 variables ont des valeurs manquantes, surtout `glucose` (388 lignes).
- Cervical : 26 variables ont des valeurs manquantes. Les deux colonnes « Time since ... diagnosis » sont vides pour 787 lignes sur 858.
- Cervical : `STDs:cervical condylomatosis` et `STDs:AIDS` sont constantes dans tout le fichier ; `STDs:genital herpes` l'est aussi dans la partition d'optimisation. Elles sont conservées pour ne pas décaler les indices.
- Cervical : 23 lignes sont des doublons exacts. Sans identifiant de patiente, on ne peut pas savoir s'il s'agit d'erreurs ; elles sont conservées. Deux copies peuvent donc se trouver de part et d'autre du hold-out.

## `references/`

Résumés de l'énumération exhaustive (`python -m src.exhaustive --publish`), sans donnée patient. `framingham_accuracy_fstar.json` est au format lu par `src/benchmark.py --references`.
