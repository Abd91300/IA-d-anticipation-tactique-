"""Évalue les baselines en validation croisée par match et écrit reports/baselines.{json,md}.

Trois jeux d'entraînement, pour séparer l'effet « équipe » de l'effet « volume de données » :
  - tous         : toutes les actions des matchs d'entraînement ;
  - adversaires  : actions des adversaires seulement (contrôle) ;
  - leverkusen   : actions de Leverkusen seulement (spécialisé).
Les deux derniers sont ramenés au même nombre d'exemples. Deux jeux d'évaluation : les actions
de Leverkusen (mesure principale) et celles des adversaires (contre-épreuve).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config, data, dataset, evaluate
from .baselines import MODELS

TRAIN_SETS = ("tous", "adversaires", "leverkusen")
EVAL_SETS = ("leverkusen", "adversaires")


def training_sets(train: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    is_team = train.team_id == config.TEAM_ID
    n = int(min(is_team.sum(), (~is_team).sum()))
    return {
        "tous": train,
        "adversaires": train[~is_team].sample(n=n, random_state=seed),
        "leverkusen": train[is_team].sample(n=n, random_state=seed),
    }


def run(models: dict | None = None, oof_model: str | None = None) -> dict:
    """`models` associe un nom à une fabrique `n_classes -> modèle`.

    Si `oof_model` est donné, les probabilités hors échantillon de ce modèle (entraîné sur
    `tous`, première graine) sont enregistrées dans data/ pour le démonstrateur.
    """
    games, actions = data.build()
    examples = dataset.make_examples(actions)
    n_classes = dataset.n_classes(examples.attrs["n_types"])
    fold = examples.game_id.map(dataset.match_folds(examples.game_id))
    models = models or MODELS
    oof = np.zeros((len(examples), n_classes), dtype=np.float32)

    scores: dict[tuple, list[pd.DataFrame]] = {}
    start = time.time()
    for seed in config.SEEDS:
        for k in range(config.N_FOLDS):
            train, test = examples[fold != k], examples[fold == k]
            is_team = test.team_id == config.TEAM_ID
            tests = {"leverkusen": test[is_team], "adversaires": test[~is_team]}
            for train_name, subset in training_sets(train, seed).items():
                for model_name, model_class in models.items():
                    model = model_class(n_classes).fit(subset, seed=seed)
                    if model_name == oof_model and train_name == "tous" and seed == config.SEEDS[0]:
                        oof[(fold == k).to_numpy()] = model.predict_proba(test)
                    for eval_name, eval_set in tests.items():
                        s = evaluate.per_action(model.predict_proba(eval_set), eval_set)
                        scores.setdefault((model_name, train_name, eval_name, seed), []).append(s)
            print(f"graine {seed}, bloc {k + 1}/{config.N_FOLDS} — {time.time() - start:.0f} s", flush=True)

    rng = np.random.default_rng(config.FOLD_SEED)
    match_sums, rows = {}, []
    for model_name in models:
        for train_name in TRAIN_SETS:
            for eval_name in EVAL_SETS:
                per_seed = [pd.concat(scores[(model_name, train_name, eval_name, s)]) for s in config.SEEDS]
                # Moyenne des graines match par match, puis rééchantillonnage des matchs.
                sums = sum(evaluate.by_match(s) for s in per_seed) / len(per_seed)
                match_sums[(model_name, train_name, eval_name)] = sums
                row = {"modele": model_name, "entrainement": train_name, "evaluation": eval_name,
                       "n_actions": int(sums.n.sum()), "n_matchs": len(sums)}
                for metric in evaluate.METRICS:
                    mean, low, high = evaluate.bootstrap_mean(sums, metric, rng)
                    row[metric] = mean
                    row[f"{metric}_ic"] = [low, high]
                    row[f"{metric}_ecart_type_graines"] = float(np.std([s[metric].mean() for s in per_seed]))
                row["ece"] = float(np.mean([evaluate.calibration_error(s) for s in per_seed]))
                row["par_match"] = sums.reset_index().to_dict(orient="list")
                rows.append(row)

    differences = []
    for model_name in models:
        for eval_name in EVAL_SETS:
            a = match_sums[(model_name, "leverkusen", eval_name)]
            b = match_sums[(model_name, "adversaires", eval_name)]
            for metric in ("top1", "top3", "log_loss"):
                mean, low, high = evaluate.bootstrap_difference(a, b, metric, rng)
                differences.append({"modele": model_name, "evaluation": eval_name, "metrique": metric,
                                    "ecart": mean, "ic": [low, high]})

    if oof_model:
        np.savez_compressed(config.DATA_DIR / f"oof_{oof_model}.npz", proba=oof,
                            action_row=examples.action_row.to_numpy())
    return {
        "donnees": {"matchs": len(games), "actions": len(actions), "exemples": len(examples),
                    "classes": n_classes, "classes_observees": int(examples.y.nunique())},
        "protocole": {"historique": config.HISTORY, "blocs": config.N_FOLDS, "graines": list(config.SEEDS),
                      "graine_blocs": config.FOLD_SEED, "bootstrap": config.N_BOOTSTRAP},
        "resultats": rows,
        "ecarts_specialise_moins_controle": differences,
    }


def to_markdown(results: dict, title: str = "Baselines", command: str = "make baselines") -> str:
    pct = lambda v: f"{100 * v:.1f}"
    d = results["donnees"]
    out = [
        f"# {title} — Bayer Leverkusen 2023/24",
        "",
        f"Fichier généré par `{command}`. Ne pas modifier à la main.",
        "",
        "Données : StatsBomb Open Data (https://github.com/statsbomb/open-data), usage non commercial.",
        "",
        f"- {d['matchs']} matchs, {d['actions']} actions SPADL, {d['exemples']} exemples.",
        f"- Cible : type d'action × zone d'arrivée ({d['classes']} classes possibles, {d['classes_observees']} observées).",
        f"- Validation croisée à {results['protocole']['blocs']} blocs, découpée par match ; "
        f"{len(results['protocole']['graines'])} graines ; intervalles de confiance à 95 % par rééchantillonnage des matchs.",
        "",
    ]
    for eval_name, title in (("leverkusen", "Mesure principale : actions de Leverkusen"),
                             ("adversaires", "Contre-épreuve : actions des adversaires")):
        out += [f"## {title}", "",
                "| Modèle | Entraînement | Top 1 (%) | Top 3 (%) | IC 95 % du top 3 | Log-loss | ECE | Top 3 type seul (%) |",
                "|---|---|---|---|---|---|---|---|"]
        for r in results["resultats"]:
            if r["evaluation"] != eval_name:
                continue
            low, high = r["top3_ic"]
            out.append(f"| {r['modele']} | {r['entrainement']} | {pct(r['top1'])} | {pct(r['top3'])} | "
                       f"{pct(low)} – {pct(high)} | {r['log_loss']:.3f} | {r['ece']:.3f} | {pct(r['top3_type'])} |")
        out.append("")
    out += ["## Écart « entraîné sur Leverkusen » moins « entraîné sur les adversaires »", "",
            "À volume d'entraînement égal. Top 1 et top 3 en points de pourcentage ; pour la log-loss, un écart négatif est meilleur.",
            "", "| Modèle | Évalué sur | Métrique | Écart | IC 95 % |", "|---|---|---|---|---|"]
    for r in results["ecarts_specialise_moins_controle"]:
        scale = 1 if r["metrique"] == "log_loss" else 100
        fmt = (lambda v: f"{scale * v:+.3f}") if scale == 1 else (lambda v: f"{scale * v:+.2f}")
        out.append(f"| {r['modele']} | {r['evaluation']} | {r['metrique']} | {fmt(r['ecart'])} | "
                   f"{fmt(r['ic'][0])} à {fmt(r['ic'][1])} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    results = run(oof_model="gradient_boosting")
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "baselines.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (config.REPORTS_DIR / "baselines.md").write_text(to_markdown(results))
    print(to_markdown(results))
