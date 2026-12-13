import numpy as np
import pandas as pd
import pytest

from anticipation import config, dataset, evaluate
from anticipation.baselines import Frequency, Markov


def toy_actions(n_games=6, n=40, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for g in range(n_games):
        frames.append(pd.DataFrame({
            "game_id": g, "period_id": np.repeat([1, 2], n // 2), "action_id": np.arange(n),
            "time_seconds": np.tile(np.arange(n // 2) * 3.0, 2),
            "team_id": rng.choice([config.TEAM_ID, 1], n),
            "type_id": rng.integers(0, 4, n), "result_id": rng.integers(0, 2, n),
            "bodypart_id": 0,
            "start_x": rng.uniform(0, 105, n), "start_y": rng.uniform(0, 68, n),
            "end_x": rng.uniform(0, 105, n), "end_y": rng.uniform(0, 68, n),
        }))
    return pd.concat(frames, ignore_index=True)


def test_zones_cover_the_pitch():
    assert dataset.zone_of([0], [0])[0] == 0
    assert dataset.zone_of([105], [68])[0] == config.N_ZONES - 1
    assert dataset.zone_of([-3], [70])[0] == config.ZONES_Y - 1  # hors terrain : ramené au bord


def test_examples_never_cross_a_period_or_a_match():
    actions = toy_actions()
    examples = dataset.make_examples(actions, history=3)
    per_period = len(actions) // (6 * 2)
    assert len(examples) == 6 * 2 * (per_period - 3)


def test_context_is_flipped_for_the_other_team():
    actions = toy_actions()
    examples = dataset.make_examples(actions, history=1)
    a = actions.sort_values(["game_id", "period_id", "action_id"]).reset_index(drop=True)
    prev = a.shift(1)
    valid = (a.game_id == prev.game_id) & (a.period_id == prev.period_id)
    same = (a.team_id == prev.team_id)[valid].to_numpy()
    expected = np.where(same, prev.end_x[valid], config.PITCH_LENGTH - prev.end_x[valid])
    assert np.allclose(examples.end_x_1, expected)


def test_folds_split_by_match():
    folds = dataset.match_folds(range(34))
    assert sorted(set(folds.values())) == list(range(config.N_FOLDS))
    assert folds == dataset.match_folds(range(34))  # reproductible
    sizes = pd.Series(folds).value_counts()
    assert sizes.max() - sizes.min() <= 1


@pytest.mark.parametrize("model_class", [Frequency, Markov])
def test_probabilities_sum_to_one(model_class):
    examples = dataset.make_examples(toy_actions())
    k = dataset.n_classes(examples.attrs["n_types"])
    proba = model_class(k).fit(examples).predict_proba(examples)
    assert proba.shape == (len(examples), k)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba > 0).all()


def test_metrics_on_a_perfect_prediction():
    examples = dataset.make_examples(toy_actions())
    k = dataset.n_classes(examples.attrs["n_types"])
    proba = np.full((len(examples), k), 1e-9)
    proba[np.arange(len(examples)), examples.y] = 1.0
    scores = evaluate.per_action(proba, examples)
    assert scores.top1.mean() == 1.0 and scores.top3.mean() == 1.0 and scores.top1_type.mean() == 1.0
    sums = evaluate.by_match(scores)
    mean, low, high = evaluate.bootstrap_mean(sums, "top1", np.random.default_rng(0))
    assert mean == low == high == 1.0


def test_sequence_context_never_contains_the_target():
    from anticipation.sequence import SequenceData

    actions = toy_actions()
    examples = dataset.make_examples(actions)
    sequences = SequenceData(actions, length=5)
    rows = examples.action_row.to_numpy()[:50]
    before = sequences.batch(rows)

    # Modifier les actions cibles ne doit rien changer au contexte.
    sequences.type[rows] = (sequences.type[rows] + 1) % sequences.n_types
    sequences.xy[rows] = 0.0
    after = sequences.batch(rows)
    untouched = ~np.isin(rows[:, None] + np.arange(-5, 0)[None, :], rows)
    for key in ("type", "zone", "cont"):
        a, b = before[key].numpy(), after[key].numpy()
        assert (a[untouched] == b[untouched]).all()
    assert not before["pad"][:, -1].any()  # l'action précédente existe toujours


def test_sequence_padding_stops_at_the_period_start():
    from anticipation.sequence import SequenceData

    actions = toy_actions(n_games=1, n=40)
    sequences = SequenceData(actions, length=8)
    batch = sequences.batch(np.array([22]))  # 3e action de la seconde période
    assert batch["pad"][0].tolist() == [True] * 6 + [False] * 2


def test_frame_summary_counts_players_and_pressure():
    from anticipation import frames

    frame = [
        {"teammate": True, "actor": True, "keeper": False, "location": [60.0, 40.0]},
        {"teammate": True, "actor": False, "keeper": False, "location": [60.0, 34.0]},
        {"teammate": False, "actor": False, "keeper": False, "location": [63.0, 40.0]},
        {"teammate": False, "actor": False, "keeper": True, "location": [118.0, 40.0]},
    ]
    s = pd.Series(frames.summarize(frame), index=frames.COLUMNS)
    assert s[frames.MATES].sum() == 1 and s[frames.OPPONENTS].sum() == 2  # le porteur n'est pas compté
    assert s.near_opp == pytest.approx(3 * 105 / 120)
    assert s.opp_5m == 1 and s.opp_10m == 1 and s.has_frame == 1


def test_frame_summary_is_mirrored_for_the_other_team():
    from anticipation import frames

    values = np.arange(len(frames.COLUMNS), dtype=float)[None, :]
    kept = frames.for_team(values, np.array([True]))
    flipped = frames.for_team(values, np.array([False]))
    n = config.N_ZONES
    assert (kept == values).all()
    assert (flipped[0, :n] == values[0, n:2 * n][::-1]).all()   # adversaires devenus coéquipiers, zones retournées
    assert (flipped[0, 2 * n:] == values[0, 2 * n:]).all()
