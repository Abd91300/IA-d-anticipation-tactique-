"""Mesure ce qu'apporte le contexte spatial StatsBomb 360 à la prédiction de la prochaine action.

Pour chaque modèle, deux variantes entraînées sur les mêmes matchs et évaluées sur les mêmes
actions : sans contexte (A) et avec le résumé des images 360 (B). L'écart B − A est apparié par
match. Écrit reports/contexte-360.{json,md}.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from . import config, data, dataset, evaluate, frames as frames_module
from .baselines import GradientBoosting
from .sequence import SequenceData, Sequential

METRICS = ("top1", "top3", "log_loss")


def run() -> dict:
    games, actions = data.build()
    frames = frames_module.build(actions, games)
    plain = dataset.make_examples(actions)
    spatial = frames_module.add_to_examples(plain, actions, frames)
    n_classes = dataset.n_classes(plain.attrs["n_types"])
    fold = plain.game_id.map(dataset.match_folds(plain.game_id)).to_numpy()
    seq_plain, seq_spatial = SequenceData(actions), SequenceData(actions, frames=frames)

    variants = {
        ("gradient_boosting", "A"): (lambda: GradientBoosting(n_classes), plain),
        ("gradient_boosting", "B"): (lambda: GradientBoosting(n_classes), spatial),
        ("sequentiel", "A"): (lambda: Sequential(n_classes, seq_plain), plain),
        ("sequentiel", "B"): (lambda: Sequential(n_classes, seq_spatial), spatial),
    }
    scores = {key: [] for key in variants}
    start = time.time()
    for seed in config.SEEDS:
        per_seed = {key: [] for key in variants}
        for k in range(config.N_FOLDS):
            for key, (factory, examples) in variants.items():
                train, test = examples[fold != k], examples[fold == k]
                s = evaluate.per_action(factory().fit(train, seed=seed).predict_proba(test), test)
                s["team"], s["has_frame"] = (test.team_id == config.TEAM_ID).to_numpy(), spatial.f360_has_frame[fold == k].to_numpy() == 1
                per_seed[key].append(s)
            print(f"graine {seed}, bloc {k + 1}/{config.N_FOLDS} — {time.time() - start:.0f} s", flush=True)
        for key in variants:
            scores[key].append(pd.concat(per_seed[key], ignore_index=True))

    rng = np.random.default_rng(config.FOLD_SEED)
    subsets = {
        "Actions de Leverkusen, tous les matchs": lambda s: s.team,
        "Actions de Leverkusen précédées d'une image 360": lambda s: s.team & s.has_frame,
        "Actions des adversaires, tous les matchs": lambda s: ~s.team,
    }
    rows = []
    for title, pick in subsets.items():
        for model in ("gradient_boosting", "sequentiel"):
            sums = {}
            for variant in ("A", "B"):
                per_seed = [evaluate.by_match(s[pick(s)]) for s in scores[(model, variant)]]
                sums[variant] = sum(per_seed) / len(per_seed)
            row = {"sous_ensemble": title, "modele": model, "n_actions": int(sums["A"].n.sum()), "n_matchs": len(sums["A"])}
            for metric in METRICS:
                row[f"{metric}_A"] = float(sums["A"][metric].sum() / sums["A"].n.sum())
                row[f"{metric}_B"] = float(sums["B"][metric].sum() / sums["B"].n.sum())
                mean, low, high = evaluate.bootstrap_difference(sums["B"], sums["A"], metric, rng)
                row[f"{metric}_ecart"], row[f"{metric}_ic"] = mean, [low, high]
            rows.append(row)

    sorted_actions = dataset.sort_actions(actions)
    coverage = frames.has_frame.groupby(sorted_actions.game_id.to_numpy()).mean()
    return {
        "couverture": {"actions_avec_image": float(frames.has_frame.mean()),
                       "matchs_sans_image": int((coverage == 0).sum()), "matchs": len(coverage)},
        "resultats": rows,
    }


def to_markdown(results: dict) -> str:
    c = results["couverture"]
    out = [
        "# Apport du contexte spatial StatsBomb 360 — Bayer Leverkusen 2023/24", "",
        "Fichier généré par `make contexte360`. Ne pas modifier à la main.", "",
        "Données : StatsBomb Open Data (https://github.com/statsbomb/open-data), usage non commercial.", "",
        f"- {100 * c['actions_avec_image']:.1f} % des actions ont une image 360 ; "
        f"{c['matchs_sans_image']} matchs sur {c['matchs']} n'en ont aucune.",
        "- Variante A : sans contexte spatial. Variante B : avec le résumé de l'image 360 des actions du contexte "
        "(joueurs visibles par zone, pression sur le porteur). L'image de l'action à prédire n'est jamais utilisée.",
        "- Modèles entraînés sur tous les matchs d'entraînement ; validation croisée par match, 3 graines ; "
        "écarts B − A appariés par match, intervalles de confiance à 95 %.",
        "- Top 3 en %, écarts en points. Pour la log-loss, un écart négatif est meilleur.", "",
    ]
    for title in dict.fromkeys(r["sous_ensemble"] for r in results["resultats"]):
        out += [f"## {title}", "",
                "| Modèle | Top 3 A | Top 3 B | Écart top 3 | IC 95 % | Log-loss A | Log-loss B | Écart log-loss | IC 95 % |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in results["resultats"]:
            if r["sous_ensemble"] != title:
                continue
            t, l = r["top3_ic"], r["log_loss_ic"]
            out.append(f"| {r['modele']} | {100 * r['top3_A']:.1f} | {100 * r['top3_B']:.1f} | {100 * r['top3_ecart']:+.2f} | "
                       f"{100 * t[0]:+.2f} à {100 * t[1]:+.2f} | {r['log_loss_A']:.3f} | {r['log_loss_B']:.3f} | "
                       f"{r['log_loss_ecart']:+.3f} | {l[0]:+.3f} à {l[1]:+.3f} |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    results = run()
    (config.REPORTS_DIR / "contexte-360.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (config.REPORTS_DIR / "contexte-360.md").write_text(to_markdown(results))
    print(to_markdown(results))
