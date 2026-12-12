"""Construction des exemples « contexte -> prochaine action » et des blocs de validation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

LAG_FIELDS = ("type_id", "result_id", "bodypart_id", "start_x", "start_y", "end_x", "end_y")


def zone_of(x, y) -> np.ndarray:
    """Zone d'arrivée dans une grille ZONES_X x ZONES_Y, numérotée de 0 à N_ZONES - 1."""
    zx = np.clip((np.asarray(x) / config.PITCH_LENGTH * config.ZONES_X).astype(int), 0, config.ZONES_X - 1)
    zy = np.clip((np.asarray(y) / config.PITCH_WIDTH * config.ZONES_Y).astype(int), 0, config.ZONES_Y - 1)
    return zx * config.ZONES_Y + zy


def n_classes(n_types: int) -> int:
    return n_types * config.N_ZONES


def sort_actions(actions: pd.DataFrame) -> pd.DataFrame:
    """Ordre de jeu. `action_row` des exemples renvoie à une ligne de ce tableau."""
    return actions.sort_values(["game_id", "period_id", "action_id"]).reset_index(drop=True)


def make_examples(actions: pd.DataFrame, history: int = config.HISTORY) -> pd.DataFrame:
    """Une ligne par action cible, avec les `history` actions précédentes de la même période.

    Les coordonnées du contexte sont exprimées dans le repère de l'équipe qui joue l'action
    cible. Aucune information de l'action cible (instant, position de départ) n'entre dans
    les variables explicatives. L'équipe qui joue la cible est supposée connue.
    """
    a = sort_actions(actions)
    key = a.game_id.astype(str) + "_" + a.period_id.astype(str)

    out = pd.DataFrame(
        {
            "action_row": np.arange(len(a)),
            "game_id": a.game_id,
            "team_id": a.team_id,
            "period_id": a.period_id,
            "y_type": a.type_id,
            "y_zone": zone_of(a.end_x, a.end_y),
        }
    )
    valid = np.ones(len(a), dtype=bool)
    for lag in range(1, history + 1):
        prev = a.shift(lag)
        valid &= (key.shift(lag) == key).to_numpy()
        same = (prev.team_id == a.team_id).to_numpy()
        out[f"same_team_{lag}"] = same.astype(int)
        for field in LAG_FIELDS:
            values = prev[field].to_numpy(dtype=float)
            if field.endswith("_x"):
                values = np.where(same, values, config.PITCH_LENGTH - values)
            elif field.endswith("_y"):
                values = np.where(same, values, config.PITCH_WIDTH - values)
            out[f"{field}_{lag}"] = values
        out[f"zone_{lag}"] = zone_of(out[f"end_x_{lag}"].fillna(0), out[f"end_y_{lag}"].fillna(0))
        if lag == 1:
            out["clock"] = prev.time_seconds.to_numpy(dtype=float)
        else:
            out[f"dt_{lag}"] = (a.shift(lag - 1).time_seconds - prev.time_seconds).to_numpy(dtype=float)

    out = out[valid].reset_index(drop=True)
    n_types = int(actions.type_id.max()) + 1
    out["y"] = out.y_type * config.N_ZONES + out.y_zone
    out.attrs["n_types"] = n_types
    return out


def feature_columns(examples: pd.DataFrame) -> list[str]:
    excluded = {"action_row", "game_id", "team_id", "y", "y_type", "y_zone"}
    return [c for c in examples.columns if c not in excluded]


def match_folds(game_ids, n_folds: int = config.N_FOLDS, seed: int = config.FOLD_SEED) -> dict[int, int]:
    """Affecte chaque match à un bloc. Le découpage se fait par match, jamais par action."""
    ids = np.array(sorted(set(game_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    return {int(g): i % n_folds for i, g in enumerate(ids)}
