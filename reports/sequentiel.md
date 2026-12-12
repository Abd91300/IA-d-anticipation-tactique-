# Modèle séquentiel — Bayer Leverkusen 2023/24

Fichier généré par `make sequentiel`. Ne pas modifier à la main.

Données : StatsBomb Open Data (https://github.com/statsbomb/open-data), usage non commercial.

- 34 matchs, 80213 actions SPADL, 80009 exemples.
- Cible : type d'action × zone d'arrivée (276 classes possibles, 163 observées).
- Validation croisée à 5 blocs, découpée par match ; 3 graines ; intervalles de confiance à 95 % par rééchantillonnage des matchs.

## Mesure principale : actions de Leverkusen

| Modèle | Entraînement | Top 1 (%) | Top 3 (%) | IC 95 % du top 3 | Log-loss | ECE | Top 3 type seul (%) |
|---|---|---|---|---|---|---|---|
| sequentiel | tous | 55.3 | 83.0 | 82.1 – 83.8 | 1.405 | 0.014 | 98.0 |
| sequentiel | adversaires | 53.0 | 78.9 | 78.0 – 79.9 | 1.581 | 0.020 | 97.1 |
| sequentiel | leverkusen | 53.5 | 80.0 | 79.1 – 80.9 | 1.545 | 0.036 | 97.0 |

## Contre-épreuve : actions des adversaires

| Modèle | Entraînement | Top 1 (%) | Top 3 (%) | IC 95 % du top 3 | Log-loss | ECE | Top 3 type seul (%) |
|---|---|---|---|---|---|---|---|
| sequentiel | tous | 51.2 | 78.0 | 76.8 – 79.0 | 1.603 | 0.029 | 97.1 |
| sequentiel | adversaires | 49.5 | 74.6 | 73.4 – 75.7 | 1.735 | 0.033 | 96.3 |
| sequentiel | leverkusen | 48.9 | 73.9 | 72.6 – 75.1 | 1.799 | 0.055 | 95.7 |

## Écart « entraîné sur Leverkusen » moins « entraîné sur les adversaires »

À volume d'entraînement égal. Top 1 et top 3 en points de pourcentage ; pour la log-loss, un écart négatif est meilleur.

| Modèle | Évalué sur | Métrique | Écart | IC 95 % |
|---|---|---|---|---|
| sequentiel | leverkusen | top1 | +0.50 | +0.25 à +0.74 |
| sequentiel | leverkusen | top3 | +1.09 | +0.72 à +1.51 |
| sequentiel | leverkusen | log_loss | -0.036 | -0.050 à -0.022 |
| sequentiel | adversaires | top1 | -0.66 | -0.97 à -0.36 |
| sequentiel | adversaires | top3 | -0.67 | -1.07 à -0.31 |
| sequentiel | adversaires | log_loss | +0.064 | +0.047 à +0.082 |

## Modèle séquentiel moins gradient boosting

Entraînés sur `tous`, mêmes matchs de test. Top 1 et top 3 en points de pourcentage ; pour la log-loss, un écart négatif est meilleur.

| Évalué sur | Métrique | Écart | IC 95 % |
|---|---|---|---|
| leverkusen | top1 | -1.30 | -1.54 à -1.04 |
| leverkusen | top3 | -0.72 | -0.96 à -0.49 |
| leverkusen | log_loss | -0.002 | -0.007 à +0.003 |
| adversaires | top1 | -1.46 | -1.74 à -1.17 |
| adversaires | top3 | -0.54 | -0.87 à -0.22 |
| adversaires | log_loss | -0.017 | -0.027 à -0.008 |
