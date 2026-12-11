"""Métriques par match et intervalles de confiance par rééchantillonnage des matchs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

METRICS = ("top1", "top3", "log_loss", "top1_type", "top3_type", "top1_zone")


def per_action(proba: np.ndarray, test: pd.DataFrame) -> pd.DataFrame:
    """Scores action par action. Les colonnes *_type et *_zone marginalisent la loi jointe."""
    y = test.y.to_numpy()
    n = len(y)
    rows = np.arange(n)
    top3 = np.argpartition(-proba, 3, axis=1)[:, :3]

    by_type = proba.reshape(n, -1, config.N_ZONES).sum(axis=2)
    by_zone = proba.reshape(n, -1, config.N_ZONES).sum(axis=1)
    top3_type = np.argpartition(-by_type, 3, axis=1)[:, :3]
    y_type, y_zone = test.y_type.to_numpy(), test.y_zone.to_numpy()

    return pd.DataFrame(
        {
            "game_id": test.game_id.to_numpy(),
            "top1": proba.argmax(axis=1) == y,
            "top3": (top3 == y[:, None]).any(axis=1),
            "log_loss": -np.log(np.clip(proba[rows, y], 1e-12, None)),
            "top1_type": by_type.argmax(axis=1) == y_type,
            "top3_type": (top3_type == y_type[:, None]).any(axis=1),
            "top1_zone": by_zone.argmax(axis=1) == y_zone,
            "confidence": proba.max(axis=1),
        }
    ).astype({m: float for m in METRICS})


def calibration_error(scores: pd.DataFrame, n_bins: int = 10) -> float:
    """Erreur de calibration attendue (ECE) sur la classe la plus probable."""
    bins = np.minimum((scores.confidence * n_bins).astype(int), n_bins - 1)
    grouped = scores.groupby(bins).agg(conf=("confidence", "mean"), acc=("top1", "mean"), n=("top1", "size"))
    return float(((grouped.conf - grouped.acc).abs() * grouped.n).sum() / grouped.n.sum())


def by_match(scores: pd.DataFrame) -> pd.DataFrame:
    """Sommes et effectifs par match, base du rééchantillonnage."""
    sums = scores.groupby("game_id")[list(METRICS)].sum()
    sums["n"] = scores.groupby("game_id").size()
    return sums


def bootstrap_mean(match_sums: pd.DataFrame, metric: str, rng: np.random.Generator) -> tuple[float, float, float]:
    """Moyenne pondérée par action et intervalle de confiance à 95 %, matchs rééchantillonnés."""
    s, n = match_sums[metric].to_numpy(), match_sums["n"].to_numpy()
    idx = rng.integers(0, len(s), size=(config.N_BOOTSTRAP, len(s)))
    draws = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(s.sum() / n.sum()), float(low), float(high)


def bootstrap_difference(a: pd.DataFrame, b: pd.DataFrame, metric: str, rng: np.random.Generator):
    """Écart apparié a - b sur les mêmes matchs, avec intervalle de confiance à 95 %."""
    a, b = a.sort_index(), b.sort_index()
    assert (a.index == b.index).all() and (a.n == b.n).all()
    d, n = (a[metric] - b[metric]).to_numpy(), a["n"].to_numpy()
    idx = rng.integers(0, len(d), size=(config.N_BOOTSTRAP, len(d)))
    draws = d[idx].sum(axis=1) / n[idx].sum(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(d.sum() / n.sum()), float(low), float(high)
