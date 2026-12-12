"""Téléchargement de StatsBomb Open Data et conversion au format pivot SPADL.

Source : StatsBomb Open Data (https://github.com/statsbomb/open-data).
Usage non commercial uniquement, données non redistribuées (dossier data/ ignoré par Git).
"""
from __future__ import annotations

import warnings

import pandas as pd

from . import config

ACTIONS_PATH = config.DATA_DIR / "actions.parquet"
GAMES_PATH = config.DATA_DIR / "games.parquet"


def build(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (matchs, actions SPADL). Télécharge et convertit si le cache est absent."""
    if not force and ACTIONS_PATH.exists() and GAMES_PATH.exists():
        return pd.read_parquet(GAMES_PATH), pd.read_parquet(ACTIONS_PATH)

    warnings.filterwarnings("ignore")
    import socceraction.spadl as spadl
    from socceraction.data.statsbomb import StatsBombLoader

    loader = StatsBombLoader(getter="remote", creds={"user": None, "passwd": None})
    games = loader.games(config.COMPETITION_ID, config.SEASON_ID).sort_values("game_date")

    frames, names = [], {}
    for game in games.itertuples():
        names.update(loader.teams(game.game_id).set_index("team_id").team_name.to_dict())
        events = loader.events(game.game_id)
        actions = spadl.statsbomb.convert_to_actions(events, home_team_id=game.home_team_id)
        # Chaque équipe attaque de gauche à droite dans son propre repère.
        actions = spadl.play_left_to_right(actions, game.home_team_id)
        frames.append(spadl.add_names(actions))
        print(f"{game.game_date:%Y-%m-%d}  journée {game.game_day:>2}  {len(actions)} actions")

    actions = pd.concat(frames, ignore_index=True)
    games["home_team_name"] = games.home_team_id.map(names)
    games["away_team_name"] = games.away_team_id.map(names)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    games.to_parquet(GAMES_PATH, index=False)
    actions.to_parquet(ACTIONS_PATH, index=False)
    return games, actions


def summary(games: pd.DataFrame, actions: pd.DataFrame) -> str:
    is_team = actions.team_id == config.TEAM_ID
    lines = [
        f"Matchs : {len(games)}",
        f"Actions SPADL : {len(actions)} "
        f"({config.TEAM_NAME} : {int(is_team.sum())}, adversaires : {int((~is_team).sum())})",
        f"Actions par match : {len(actions) / len(games):.0f}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary(*build(force=True)))
