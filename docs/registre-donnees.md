# Registre des données

Une ligne par jeu de données. À mettre à jour avant toute ingestion d'une nouvelle source.

| Jeu | Contenu utilisé | Licence | Vérifiée le | Preuve | Usage autorisé | Modèles entraînés ou évalués dessus |
|---|---|---|---|---|---|---|
| StatsBomb Open Data, 1. Bundesliga 2023/24 | 34 matchs, tous de Bayer Leverkusen ; 80 213 actions SPADL | StatsBomb Public Data User Agreement (version du 8 septembre 2023) | 11 décembre 2026 | Accord lu (`LICENSE.pdf` du dépôt officiel) ; fichier des matchs lu et compté | Recherche et analyse. Interdits : exploitation commerciale des données ou de toute analyse dérivée (art. 1.2.2), fourniture des données à un tiers (1.2.1). Logo StatsBomb obligatoire sur toute publication (1.4). | Baselines `frequences`, `markov`, `gradient_boosting` |
| StatsBomb Open Data, saisons 2015/16 des cinq grands championnats | Non ingéré | Même accord | 11 décembre 2026 | Saisons listées dans `competitions.json` ; nombre de matchs non compté | Idem | Aucun |
| Wyscout public (Pappalardo et al., 2019) | Non ingéré | CC BY 4.0 d'après un miroir GitHub | Non vérifiée à la source (figshare inaccessible le 11 décembre 2026) | Source secondaire | À confirmer | Aucun |
| IDSSE (DFL, Bassek et al., 2025) | Non ingéré | CC BY 4.0 ; créditer la DFL et citer l'article | 11 décembre 2026 | README du dépôt officiel `spoho-datascience/idsse-data` | Tout usage avec attribution | Aucun |

## Règles

- Les données StatsBomb ne sont pas versionnées dans ce dépôt : le dossier `data/` est ignoré par Git et se reconstruit avec `make data`.
- Toute figure, rapport, démonstration ou vidéo qui s'appuie sur ces données mentionne « Données : StatsBomb » et affiche le logo StatsBomb.
- Le projet est académique et non commercial. Les poids entraînés sur StatsBomb ne sont pas réutilisables dans un produit.
- Données personnelles : les identifiants de joueurs présents dans les fichiers ne servent ni de variable ni de cible.
