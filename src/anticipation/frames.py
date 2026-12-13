"""Contexte spatial StatsBomb 360 : résumé de l'image figée associée à chaque action.

Une image figée donne la position des joueurs visibles à l'écran au moment d'un événement,
dans le repère de l'équipe qui joue cet événement. Ce n'est pas du tracking : les joueurs hors
champ sont absents et il n'y a pas de trajectoire. Chaque image est résumée par :
  - le nombre de coéquipiers et d'adversaires visibles dans chacune des zones de la grille ;
  - la pression sur le porteur : distance à l'adversaire le plus proche, adversaires à moins
    de 5 m et de 10 m, distance au coéquipier le plus proche.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config
from .dataset import sort_actions, zone_of

FRAMES_PATH = config.DATA_DIR / "frames.parquet"
MATES = [f"mates_{z}" for z in range(config.N_ZONES)]
OPPONENTS = [f"opps_{z}" for z in range(config.N_ZONES)]
PRESSURE = ["near_opp", "opp_5m", "opp_10m", "near_mate"]
COLUMNS = MATES + OPPONENTS + PRESSURE + ["has_frame"]
FAR = 40.0  # valeur plafond des distances, en mètres


def summarize(frame: list[dict]) -> np.ndarray:
    """Résumé d'une image figée, dans le repère de l'équipe qui joue l'événement."""
    xy = np.array([p["location"] for p in frame], dtype=float)
    xy = np.column_stack([xy[:, 0] * config.PITCH_LENGTH / 120, config.PITCH_WIDTH - xy[:, 1] * config.PITCH_WIDTH / 80])
    mate = np.array([p["teammate"] for p in frame])
    actor = np.array([p["actor"] for p in frame])
    zones = zone_of(xy[:, 0], xy[:, 1])
    others = mate & ~actor
    out = np.zeros(len(COLUMNS))
    out[: config.N_ZONES] = np.bincount(zones[others], minlength=config.N_ZONES)
    out[config.N_ZONES: 2 * config.N_ZONES] = np.bincount(zones[~mate], minlength=config.N_ZONES)
    near_opp = near_mate = FAR
    within5 = within10 = 0
    if actor.any():
        ball = xy[actor][0]
        d = np.hypot(*(xy - ball).T)
        if (~mate).any():
            near_opp = min(d[~mate].min(), FAR)
            within5, within10 = int((d[~mate] < 5).sum()), int((d[~mate] < 10).sum())
        if others.any():
            near_mate = min(d[others].min(), FAR)
    out[2 * config.N_ZONES:] = [near_opp, within5, within10, near_mate, 1.0]
    return out


def build(actions: pd.DataFrame, games: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    """Une ligne par action, dans l'ordre de jeu. Sans image : zéros et `has_frame` = 0."""
    if not force and FRAMES_PATH.exists():
        return pd.read_parquet(FRAMES_PATH)

    warnings.filterwarnings("ignore")
    from socceraction.data.statsbomb import StatsBombLoader

    loader = StatsBombLoader(getter="remote", creds={"user": None, "passwd": None})
    by_event: dict[str, np.ndarray] = {}
    for game in games.itertuples():
        events = loader.events(game.game_id, load_360=True)
        events = events[events.freeze_frame_360.notna()]
        for event_id, frame in zip(events.event_id, events.freeze_frame_360):
            if len(frame):
                by_event[event_id] = summarize(frame)
        print(f"journée {game.game_day:>2}  {len(events)} images", flush=True)

    a = sort_actions(actions)
    empty = np.zeros(len(COLUMNS))
    empty[2 * config.N_ZONES] = empty[2 * config.N_ZONES + 3] = FAR
    table = np.vstack([by_event.get(e, empty) for e in a.original_event_id])
    frames = pd.DataFrame(table.astype(np.float32), columns=COLUMNS)
    frames.to_parquet(FRAMES_PATH, index=False)
    return frames


def for_team(values: np.ndarray, same: np.ndarray) -> np.ndarray:
    """Exprime des résumés (..., n_colonnes) dans le repère de l'équipe cible.

    Si l'image vient d'une action de l'autre équipe : les zones sont retournées et les rôles
    coéquipiers / adversaires échangés. Les mesures de pression restent celles du porteur.
    """
    n = config.N_ZONES
    mates, opps, rest = values[..., :n], values[..., n:2 * n], values[..., 2 * n:]
    flipped = np.concatenate([opps[..., ::-1], mates[..., ::-1], rest], axis=-1)
    return np.where(same[..., None], values, flipped)


def add_to_examples(examples: pd.DataFrame, actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Ajoute aux exemples le résumé de l'image de l'action précédente (jamais celle de la cible)."""
    a = sort_actions(actions)
    rows = examples.action_row.to_numpy()
    same = a.team_id.to_numpy()[rows - 1] == a.team_id.to_numpy()[rows]
    values = for_team(frames.to_numpy()[rows - 1], same)
    extra = pd.DataFrame(values, columns=[f"f360_{c}" for c in COLUMNS], index=examples.index)
    out = pd.concat([examples, extra], axis=1)
    out.attrs = dict(examples.attrs)
    return out


if __name__ == "__main__":
    from . import data

    games, actions = data.build()
    frames = build(actions, games, force=True)
    a = sort_actions(actions)
    print(f"Actions avec image 360 : {100 * frames.has_frame.mean():.1f} %")
    print((frames.has_frame.groupby(a.type_name).mean() * 100).round(0).sort_values().to_string())
