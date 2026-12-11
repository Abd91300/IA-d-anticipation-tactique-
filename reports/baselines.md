# Baselines — Bayer Leverkusen 2023/24

Fichier généré par `make baselines`. Ne pas modifier à la main.

Données : StatsBomb Open Data (https://github.com/statsbomb/open-data), usage non commercial.

- 34 matchs, 80213 actions SPADL, 80009 exemples.
- Cible : type d'action × zone d'arrivée (276 classes possibles, 163 observées).
- Validation croisée à 5 blocs, découpée par match ; 3 graines ; intervalles de confiance à 95 % par rééchantillonnage des matchs.

## Mesure principale : actions de Leverkusen

| Modèle | Entraînement | Top 1 (%) | Top 3 (%) | IC 95 % du top 3 | Log-loss | ECE | Top 3 type seul (%) |
|---|---|---|---|---|---|---|---|
| frequences | tous | 6.3 | 19.6 | 18.3 – 20.9 | 3.548 | 0.002 | 90.3 |
| frequences | adversaires | 5.0 | 14.5 | 13.1 – 16.0 | 3.629 | 0.004 | 90.2 |
| frequences | leverkusen | 6.2 | 19.2 | 18.1 – 20.3 | 3.536 | 0.005 | 90.3 |
| markov | tous | 53.2 | 76.8 | 75.7 – 77.8 | 1.660 | 0.009 | 96.8 |
| markov | adversaires | 52.9 | 75.3 | 74.4 – 76.2 | 1.729 | 0.025 | 96.4 |
| markov | leverkusen | 53.0 | 76.3 | 75.3 – 77.3 | 1.708 | 0.009 | 96.4 |
| gradient_boosting | tous | 56.6 | 83.7 | 82.9 – 84.5 | 1.407 | 0.012 | 97.6 |
| gradient_boosting | adversaires | 55.0 | 81.9 | 81.0 – 82.7 | 1.516 | 0.015 | 97.0 |
| gradient_boosting | leverkusen | 55.4 | 82.2 | 81.3 – 83.0 | 1.505 | 0.020 | 96.7 |

## Contre-épreuve : actions des adversaires

| Modèle | Entraînement | Top 1 (%) | Top 3 (%) | IC 95 % du top 3 | Log-loss | ECE | Top 3 type seul (%) |
|---|---|---|---|---|---|---|---|
| frequences | tous | 4.6 | 14.1 | 13.1 – 15.0 | 3.817 | 0.014 | 85.6 |
| frequences | adversaires | 4.9 | 15.3 | 14.5 – 16.2 | 3.786 | 0.004 | 85.3 |
| frequences | leverkusen | 4.6 | 13.7 | 12.8 – 14.6 | 3.895 | 0.021 | 84.6 |
| markov | tous | 49.1 | 71.6 | 70.4 – 72.7 | 1.864 | 0.011 | 95.3 |
| markov | adversaires | 48.9 | 71.0 | 69.9 – 72.0 | 1.898 | 0.008 | 95.2 |
| markov | leverkusen | 48.2 | 70.8 | 69.6 – 71.9 | 1.992 | 0.025 | 94.6 |
| gradient_boosting | tous | 52.6 | 78.5 | 77.3 – 79.6 | 1.620 | 0.018 | 96.6 |
| gradient_boosting | adversaires | 51.6 | 77.3 | 76.0 – 78.4 | 1.692 | 0.021 | 95.9 |
| gradient_boosting | leverkusen | 50.0 | 75.4 | 74.0 – 76.8 | 1.818 | 0.044 | 94.9 |

## Écart « entraîné sur Leverkusen » moins « entraîné sur les adversaires »

À volume d'entraînement égal. Top 1 et top 3 en points de pourcentage ; pour la log-loss, un écart négatif est meilleur.

| Modèle | Évalué sur | Métrique | Écart | IC 95 % |
|---|---|---|---|---|
| frequences | leverkusen | top1 | +1.26 | +0.37 à +2.11 |
| frequences | leverkusen | top3 | +4.67 | +2.13 à +7.22 |
| frequences | leverkusen | log_loss | -0.093 | -0.125 à -0.060 |
| frequences | adversaires | top1 | -0.26 | -0.91 à +0.43 |
| frequences | adversaires | top3 | -1.62 | -3.00 à -0.31 |
| frequences | adversaires | log_loss | +0.109 | +0.083 à +0.138 |
| markov | leverkusen | top1 | +0.14 | -0.02 à +0.30 |
| markov | leverkusen | top3 | +1.04 | +0.58 à +1.53 |
| markov | leverkusen | log_loss | -0.021 | -0.032 à -0.009 |
| markov | adversaires | top1 | -0.66 | -0.97 à -0.40 |
| markov | adversaires | top3 | -0.15 | -0.46 à +0.17 |
| markov | adversaires | log_loss | +0.095 | +0.079 à +0.113 |
| gradient_boosting | leverkusen | top1 | +0.42 | +0.16 à +0.66 |
| gradient_boosting | leverkusen | top3 | +0.22 | -0.07 à +0.50 |
| gradient_boosting | leverkusen | log_loss | -0.011 | -0.023 à +0.002 |
| gradient_boosting | adversaires | top1 | -1.58 | -1.97 à -1.21 |
| gradient_boosting | adversaires | top3 | -1.85 | -2.29 à -1.45 |
| gradient_boosting | adversaires | log_loss | +0.127 | +0.106 à +0.148 |
