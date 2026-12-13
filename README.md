# IA d'anticipation tactique

Prédire la prochaine action d'une équipe de football à partir des actions précédentes, et mesurer ce qu'apporte la spécialisation sur une équipe. Cas d'étude : Bayer Leverkusen 2023/24.

PFE ECE Paris 2026-2027, projet PFE27-P-5264. Projet académique, non commercial.

Données : [StatsBomb Open Data](https://github.com/statsbomb/open-data). Elles ne sont pas versionnées ici ; `make data` les télécharge.

## Démarrer

Prérequis : Python 3.11 et [uv](https://docs.astral.sh/uv/).

```bash
make setup
```

```bash
make all
```

`make all` télécharge les 34 matchs, les convertit au format SPADL, évalue les baselines puis le modèle séquentiel, et écrit `reports/baselines.md` et `reports/sequentiel.md`. Compter environ une heure et quart sur 4 cœurs, sans carte graphique.

```bash
make demo
```

`make demo` ouvre le démonstrateur dans le navigateur : une action réelle est mise en pause, le modèle propose trois suites, puis on montre la suite réelle. Les prédictions affichées viennent toujours d'un modèle qui n'a pas vu le match.

```bash
make test
```

## Contenu

| Chemin | Rôle |
|---|---|
| `src/anticipation/config.py` | Paramètres figés du protocole |
| `src/anticipation/data.py` | Téléchargement et conversion SPADL |
| `src/anticipation/dataset.py` | Exemples « contexte → prochaine action », blocs par match |
| `src/anticipation/baselines.py` | Fréquences, chaîne de Markov, gradient boosting |
| `src/anticipation/evaluate.py` | Métriques, calibration, intervalles de confiance |
| `src/anticipation/run_baselines.py` | Évaluation complète et rapport |
| `src/anticipation/sequence.py` | Modèle séquentiel (encodeur Transformer) |
| `src/anticipation/run_sequentiel.py` | Évaluation du modèle séquentiel, comparaison au gradient boosting |
| `src/anticipation/frames.py` | Résumé des images StatsBomb 360 (contexte spatial) |
| `src/anticipation/run_360.py` | Comparaison avec et sans contexte spatial |
| `app/demo.py` | Démonstrateur Streamlit |
| `docs/protocole-evaluation.md` | Protocole d'évaluation, version 0 |
| `docs/registre-donnees.md` | Sources, licences, usages autorisés |
| `docs/etat-de-l-art/` | État de l'art (LaTeX et PDF) |
| `reports/baselines.md`, `reports/sequentiel.md`, `reports/contexte-360.md` | Résultats générés |

## Résultats au 12 décembre 2026

Sur les actions de Leverkusen, cible type × zone d'arrivée, modèles entraînés sur tous les matchs d'entraînement :

| Modèle | Top 1 | Top 3 | Log-loss |
|---|---|---|---|
| Fréquences | 6,3 % | 19,6 % | 3,548 |
| Chaîne de Markov | 53,2 % | 76,8 % | 1,660 |
| Gradient boosting | 56,6 % | 83,7 % | 1,407 |
| Modèle séquentiel | 55,3 % | 83,0 % | 1,405 |

Le modèle séquentiel ne bat pas le gradient boosting. L'effet de la spécialisation sur Leverkusen est petit mais mesurable avec le modèle séquentiel (+1,1 point de top 3, intervalle +0,7 à +1,5). Détails et intervalles de confiance dans `reports/`.

Contexte spatial StatsBomb 360 (`make contexte360`, environ une heure et quart) : ajouter le résumé des images figées apporte +0,3 point de top 3 au gradient boosting (intervalle +0,1 à +0,4) et dégrade le modèle séquentiel de 0,5 point. Gain réel mais très faible avec cette représentation.

## Suite prévue

1. Valider le protocole en équipe.
2. Évaluer une variante sans conduites de balle, qui suivent presque mécaniquement les passes.
3. Ingérer un corpus générique (saisons 2015/16 de StatsBomb, après comptage des matchs).
4. Affiner un modèle générique sur Leverkusen et sur les adversaires (contrôle).
5. Faire tester le démonstrateur par des analystes ou des entraîneurs.
