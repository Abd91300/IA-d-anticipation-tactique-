"""Démonstrateur : une action réelle est mise en pause, le modèle propose trois suites, puis on
montre la suite réelle.

Lancement : `make demo`. Les prédictions affichées sont hors échantillon : pour chaque match,
elles viennent d'un modèle qui n'a jamais vu ce match à l'entraînement.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Arc, Circle, Rectangle

from anticipation import config, data, dataset

L, W = config.PITCH_LENGTH, config.PITCH_WIDTH
N_CONTEXT = 6
MODELS = {"sequentiel": "Modèle séquentiel", "gradient_boosting": "Gradient boosting"}
TYPES_FR = {
    "pass": "Passe", "cross": "Centre", "throw_in": "Touche", "freekick_crossed": "Coup franc centré",
    "freekick_short": "Coup franc court", "corner_crossed": "Corner centré", "corner_short": "Corner court",
    "take_on": "Dribble", "foul": "Faute", "tackle": "Tacle", "interception": "Interception",
    "shot": "Tir", "shot_penalty": "Penalty", "shot_freekick": "Coup franc direct",
    "keeper_save": "Arrêt du gardien", "keeper_claim": "Sortie du gardien", "keeper_punch": "Dégagement aux poings",
    "keeper_pick_up": "Ballon capté", "clearance": "Dégagement", "bad_touch": "Mauvais contrôle",
    "non_action": "Aucune action", "dribble": "Conduite de balle", "goalkick": "Six mètres",
}
BANDS_X = ("défense", "milieu défensif", "milieu offensif", "attaque")
BANDS_Y = ("couloir droit", "axe", "couloir gauche")
RANK_COLORS = ("#d97706", "#2563eb", "#7c3aed")


def zone_name(zone: int) -> str:
    return f"{BANDS_X[zone // config.ZONES_Y]}, {BANDS_Y[zone % config.ZONES_Y]}"


def zone_rect(zone: int) -> tuple[float, float, float, float]:
    zx, zy = divmod(zone, config.ZONES_Y)
    return zx * L / config.ZONES_X, zy * W / config.ZONES_Y, L / config.ZONES_X, W / config.ZONES_Y


@st.cache_data(show_spinner="Chargement des matchs…")
def load():
    games, actions = data.build()
    examples = dataset.make_examples(actions)
    type_names = actions.drop_duplicates("type_id").set_index("type_id").type_name.to_dict()
    return games, dataset.sort_actions(actions), examples, type_names


@st.cache_data(show_spinner=False)
def load_predictions(model: str):
    path = config.DATA_DIR / f"oof_{model}.npz"
    if not path.exists():
        return None
    return np.load(path)["proba"]


def draw_pitch(ax):
    line = dict(color="#64748b", lw=1.2, fill=False)
    ax.add_patch(Rectangle((0, 0), L, W, **line))
    ax.plot([L / 2, L / 2], [0, W], color="#64748b", lw=1.2)
    ax.add_patch(Circle((L / 2, W / 2), 9.15, **line))
    for x0, sign in ((0, 1), (L, -1)):
        ax.add_patch(Rectangle((x0, W / 2 - 20.16), sign * 16.5, 40.32, **line))
        ax.add_patch(Rectangle((x0, W / 2 - 9.16), sign * 5.5, 18.32, **line))
        ax.add_patch(Arc((x0 + sign * 11, W / 2), 18.3, 18.3, theta1=-53 if sign > 0 else 127,
                         theta2=53 if sign > 0 else 233, color="#64748b", lw=1.2))
    for i in range(1, config.ZONES_X):
        ax.plot([i * L / config.ZONES_X] * 2, [0, W], color="#cbd5e1", lw=0.8, ls=":")
    for j in range(1, config.ZONES_Y):
        ax.plot([0, L], [j * W / config.ZONES_Y] * 2, color="#cbd5e1", lw=0.8, ls=":")
    ax.set_xlim(-3, L + 3)
    ax.set_ylim(-3, W + 6)
    ax.set_aspect("equal")
    ax.axis("off")


def figure(context: pd.DataFrame, target: pd.Series, top: list[tuple[int, float]], reveal: bool, team_color: str):
    fig, ax = plt.subplots(figsize=(10, 6.8))
    draw_pitch(ax)
    ax.annotate("", xy=(L * 0.62, W + 3.5), xytext=(L * 0.38, W + 3.5),
                arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=1.5))
    ax.text(L / 2, W + 4.3, "sens de l'attaque", ha="center", va="bottom", fontsize=9, color="#64748b")

    for rank, (cls, p) in enumerate(top):
        x, y, w, h = zone_rect(cls % config.N_ZONES)
        ax.add_patch(Rectangle((x, y), w, h, facecolor=RANK_COLORS[rank], alpha=0.16 + 0.10 * (2 - rank), lw=0))
        ax.text(x + 1.5, y + h - 1.5 - 4.2 * sum(1 for c, _ in top[:rank] if c % config.N_ZONES == cls % config.N_ZONES),
                f"{rank + 1} · {100 * p:.0f} %", fontsize=10, color=RANK_COLORS[rank], weight="bold", va="top")

    for step, row in enumerate(context.itertuples(), start=1):
        same = row.team_id == target.team_id
        xs, ys, xe, ye = row.start_x, row.start_y, row.end_x, row.end_y
        if not same:
            xs, xe, ys, ye = L - xs, L - xe, W - ys, W - ye
        color = team_color if same else "#94a3b8"
        fade = 0.35 + 0.65 * step / len(context)
        if abs(xe - xs) + abs(ye - ys) > 0.5:
            ax.annotate("", xy=(xe, ye), xytext=(xs, ys), arrowprops=dict(
                arrowstyle="-|>", color=color, lw=1.8, alpha=fade, ls="--" if row.type_name == "dribble" else "-"))
        ax.add_patch(Circle((xs, ys), 1.5, color=color, alpha=fade, zorder=3))
        ax.text(xs, ys, str(step), ha="center", va="center", fontsize=8, color="white", weight="bold", zorder=4)

    if reveal:
        ax.annotate("", xy=(target.end_x, target.end_y), xytext=(target.start_x, target.start_y),
                    arrowprops=dict(arrowstyle="-|>", color="#16a34a", lw=3))
        ax.add_patch(Circle((target.end_x, target.end_y), 1.6, color="#16a34a", zorder=5))
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="Anticipation tactique", layout="wide")
    games, actions, examples, type_names = load()

    st.title("Que va faire cette équipe ?")
    st.caption("Bayer Leverkusen, Bundesliga 2023/24. Une action réelle est mise en pause : "
               "le modèle propose trois suites, puis on montre ce qui s'est réellement passé.")

    available = {k: v for k, v in MODELS.items() if load_predictions(k) is not None}
    if not available:
        st.error("Aucune prédiction enregistrée. Lancer `make sequentiel`, puis recharger la page.")
        st.stop()

    with st.sidebar:
        st.header("Situation")
        labels = {
            g.game_id: f"J{g.game_day} · {g.home_team_name} {g.home_score}–{g.away_score} {g.away_team_name}"
            for g in games.sort_values("game_day").itertuples()
        }
        game_id = st.selectbox("Match", list(labels), format_func=labels.get)
        game = games.set_index("game_id").loc[game_id]
        opponent = game.away_team_name if game.home_team_id == config.TEAM_ID else game.home_team_name
        side = st.radio("Équipe à anticiper", [config.TEAM_NAME, opponent])
        model = st.selectbox("Modèle", list(available), format_func=available.get) if len(available) > 1 else next(iter(available))

        mask = (examples.game_id == game_id) & ((examples.team_id == config.TEAM_ID) == (side == config.TEAM_NAME))
        pool = examples.index[mask].to_numpy()
        key = f"pos_{game_id}_{side}"
        if key not in st.session_state:
            st.session_state[key] = int(len(pool) // 3)
        if st.button("Situation au hasard", use_container_width=True):
            st.session_state[key] = int(np.random.default_rng().integers(len(pool)))
            st.session_state["revealed"] = False
        position = st.slider("Action du match", 0, len(pool) - 1, key=key)

    example = examples.loc[pool[position]]
    situation = (game_id, side, position, model)
    if st.session_state.get("situation") != situation:
        st.session_state["situation"] = situation
        st.session_state["revealed"] = False

    row = int(example.action_row)
    target = actions.loc[row]
    context = actions.loc[row - N_CONTEXT:row - 1]
    context = context[(context.game_id == target.game_id) & (context.period_id == target.period_id)]
    proba = load_predictions(model)[pool[position]]
    order = np.argsort(-proba)[:3]
    top = [(int(c), float(proba[c])) for c in order]
    revealed = st.session_state.get("revealed", False)
    team_color = "#dc2626" if side == config.TEAM_NAME else "#0f766e"

    left, right = st.columns([3, 2], gap="large")
    with left:
        minute = int(context.time_seconds.iloc[-1] // 60) + (45 if target.period_id == 2 else 0)
        st.subheader(f"{side} a le ballon · {minute}ᵉ minute")
        st.pyplot(figure(context, target, top, revealed, team_color), use_container_width=True)
        st.caption(f"Les {len(context)} dernières actions, numérotées dans l'ordre. En couleur : {side}. "
                   "En gris : l'autre équipe. Trait pointillé : conduite de balle. "
                   "Le terrain est orienté pour que l'équipe à anticiper attaque vers la droite.")

    with right:
        st.subheader("Les trois suites les plus probables")
        for rank, (cls, p) in enumerate(top):
            name = TYPES_FR.get(type_names[cls // config.N_ZONES], type_names[cls // config.N_ZONES])
            st.markdown(f"**{rank + 1}. {name}** vers {zone_name(cls % config.N_ZONES)}")
            st.progress(min(p, 1.0), text=f"{100 * p:.0f} %")
        st.caption(f"Probabilité cumulée des trois suites : {100 * sum(p for _, p in top):.0f} %.")

        if not revealed:
            if st.button("Montrer la suite réelle", type="primary", use_container_width=True):
                st.session_state["revealed"] = True
                st.rerun()
        else:
            actual = TYPES_FR.get(target.type_name, target.type_name)
            st.subheader("Ce qui s'est passé")
            st.markdown(f"**{actual}** vers {zone_name(int(example.y_zone))} (flèche verte).")
            ranks = [i for i, (c, _) in enumerate(top) if c == int(example.y)]
            if ranks:
                st.success(f"Le modèle l'avait classée en position {ranks[0] + 1}.")
            else:
                st.warning(f"Hors des trois suites proposées. Le modèle lui donnait {100 * proba[int(example.y)]:.1f} %.")

    st.divider()
    st.caption("Données : StatsBomb Open Data, usage non commercial. "
               "Les prédictions sont hors échantillon : le modèle n'a pas vu ce match à l'entraînement. "
               "Projet de fin d'études ECE Paris 2026-2027.")


main()
