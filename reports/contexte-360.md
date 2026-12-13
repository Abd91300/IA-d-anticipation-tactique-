# Apport du contexte spatial StatsBomb 360 — Bayer Leverkusen 2023/24

Fichier généré par `make contexte360`. Ne pas modifier à la main.

Données : StatsBomb Open Data (https://github.com/statsbomb/open-data), usage non commercial.

- 77.7 % des actions ont une image 360 ; 3 matchs sur 34 n'en ont aucune.
- Variante A : sans contexte spatial. Variante B : avec le résumé de l'image 360 des actions du contexte (joueurs visibles par zone, pression sur le porteur). L'image de l'action à prédire n'est jamais utilisée.
- Modèles entraînés sur tous les matchs d'entraînement ; validation croisée par match, 3 graines ; écarts B − A appariés par match, intervalles de confiance à 95 %.
- Top 3 en %, écarts en points. Pour la log-loss, un écart négatif est meilleur.

## Actions de Leverkusen, tous les matchs

| Modèle | Top 3 A | Top 3 B | Écart top 3 | IC 95 % | Log-loss A | Log-loss B | Écart log-loss | IC 95 % |
|---|---|---|---|---|---|---|---|---|
| gradient_boosting | 83.7 | 84.0 | +0.28 | +0.14 à +0.41 | 1.407 | 1.399 | -0.008 | -0.012 à -0.004 |
| sequentiel | 83.0 | 82.5 | -0.50 | -0.73 à -0.29 | 1.405 | 1.430 | +0.024 | +0.018 à +0.032 |

## Actions de Leverkusen précédées d'une image 360

| Modèle | Top 3 A | Top 3 B | Écart top 3 | IC 95 % | Log-loss A | Log-loss B | Écart log-loss | IC 95 % |
|---|---|---|---|---|---|---|---|---|
| gradient_boosting | 83.9 | 84.3 | +0.35 | +0.23 à +0.47 | 1.397 | 1.384 | -0.013 | -0.015 à -0.011 |
| sequentiel | 83.0 | 82.8 | -0.20 | -0.43 à +0.01 | 1.400 | 1.414 | +0.014 | +0.009 à +0.019 |

## Actions des adversaires, tous les matchs

| Modèle | Top 3 A | Top 3 B | Écart top 3 | IC 95 % | Log-loss A | Log-loss B | Écart log-loss | IC 95 % |
|---|---|---|---|---|---|---|---|---|
| gradient_boosting | 78.5 | 78.8 | +0.27 | +0.06 à +0.48 | 1.620 | 1.611 | -0.010 | -0.014 à -0.004 |
| sequentiel | 78.0 | 77.3 | -0.71 | -0.99 à -0.45 | 1.603 | 1.633 | +0.030 | +0.022 à +0.040 |
