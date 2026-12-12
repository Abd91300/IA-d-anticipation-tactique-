"""Évalue le modèle séquentiel avec le même protocole que les baselines.

Écrit reports/sequentiel.{json,md} et les probabilités hors échantillon utilisées par le
démonstrateur. Compare ensuite le modèle au gradient boosting, match par match.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from . import config, data, evaluate
from .run_baselines import run, to_markdown
from .sequence import SequenceData, Sequential


def match_sums(results: dict, model: str, train: str, evaluation: str) -> pd.DataFrame:
    for row in results["resultats"]:
        if (row["modele"], row["entrainement"], row["evaluation"]) == (model, train, evaluation):
            return pd.DataFrame(row["par_match"]).set_index("game_id")
    raise KeyError((model, train, evaluation))


def versus_boosting(results: dict) -> str:
    path = config.REPORTS_DIR / "baselines.json"
    if not path.exists():
        return ""
    baselines = json.loads(path.read_text())
    if "par_match" not in baselines["resultats"][0]:
        return "\nComparaison au gradient boosting indisponible : relancer `make baselines`.\n"
    rng = np.random.default_rng(config.FOLD_SEED)
    out = ["", "## Modèle séquentiel moins gradient boosting", "",
           "Entraînés sur `tous`, mêmes matchs de test. Top 1 et top 3 en points de pourcentage ; "
           "pour la log-loss, un écart négatif est meilleur.", "",
           "| Évalué sur | Métrique | Écart | IC 95 % |", "|---|---|---|---|"]
    for evaluation in ("leverkusen", "adversaires"):
        a = match_sums(results, "sequentiel", "tous", evaluation)
        b = match_sums(baselines, "gradient_boosting", "tous", evaluation)
        for metric in ("top1", "top3", "log_loss"):
            mean, low, high = evaluate.bootstrap_difference(a, b, metric, rng)
            if metric == "log_loss":
                out.append(f"| {evaluation} | {metric} | {mean:+.3f} | {low:+.3f} à {high:+.3f} |")
            else:
                out.append(f"| {evaluation} | {metric} | {100 * mean:+.2f} | {100 * low:+.2f} à {100 * high:+.2f} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    _, actions = data.build()
    sequences = SequenceData(actions)
    results = run({"sequentiel": lambda n: Sequential(n, sequences)}, oof_model="sequentiel")
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "sequentiel.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    report = to_markdown(results, "Modèle séquentiel", "make sequentiel") + versus_boosting(results)
    (config.REPORTS_DIR / "sequentiel.md").write_text(report)
    print(report)
