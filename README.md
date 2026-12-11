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

`make all` télécharge les 34 matchs, les convertit au format SPADL, évalue les baselines et écrit `reports/baselines.md`. Compter une quinzaine de minutes sur 4 cœurs.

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
| `docs/protocole-evaluation.md` | Protocole d'évaluation, version 0 |
| `docs/registre-donnees.md` | Sources, licences, usages autorisés |
| `docs/etat-de-l-art/` | État de l'art (LaTeX et PDF) |
| `reports/baselines.md` | Résultats générés |

## Suite prévue

1. Valider le protocole en équipe.
2. Ingérer un corpus générique (saisons 2015/16 de StatsBomb, après comptage des matchs).
3. Réimplémenter un modèle séquentiel de type Seq2Event et le comparer aux baselines.
4. Affiner ce modèle sur Leverkusen et sur les adversaires (contrôle).
5. Démonstrateur web : action en pause, trois suites probables, suite réelle.
