"""What the learning tools say about a move must be true."""
import json

import numpy as np
import pytest
import torch

from board import DISTANCE
from bots import choose
from engine import FUGITIVE, ONGOING, action, new_game, play
from engine.rng import seeded
from sim import simulate
from train import explain, study
from viewer.match import Match

torch.set_num_threads(2)
TEAM = ["blocker"] * 5


def frames(match, show=True):
    out = [match.frame(0, show)]
    while not out[-1]["over"]:
        out.append(match.frame(len(out), show))
    return out


def test_facts_about_each_option_are_what_would_really_happen():
    rng = seeded(1)
    for seed in range(12):
        game = new_game(seed)
        while game.winner == ONGOING:
            if game.turn == FUGITIVE:
                view = explain.explain(game, TEAM)
                assert 1 <= len(view["options"]) <= 3
                for o in view["options"]:
                    after = play(game, action(o["station"], o["ticket"], o["double"]))
                    assert o["places"] == len(after.possible)
                    assert o["nearest"] == min(DISTANCE[p, o["station"]] for p in game.positions[1:])
            game = play(game, choose(game, "learned" if game.turn == FUGITIVE else "blocker", rng))


def test_the_first_option_is_the_move_he_plays():
    game = new_game(5)
    top = explain.explain(game, TEAM)["options"][0]
    assert action(top["station"], top["ticket"], top["double"]) == choose(game, "learned", seeded(0))


def test_the_move_played_is_always_listed():
    for frame in frames(Match(TEAM, "random", 3)):
        if frame["why"]:
            assert sum(o["played"] for o in frame["why"]["options"]) == 1
            shares = [o["share"] for o in frame["why"]["options"]]
            assert shares == sorted(shares, reverse=True) and sum(shares) <= 1.0001


def test_the_panel_follows_the_latest_move():
    everything = frames(Match(TEAM, "learned", 4))
    assert everything[0]["why"] is None
    for before, after in zip(everything, everything[1:]):
        assert after["why"]["round"] == after["round"]
        assert [r for r, _, _ in after["why"]["chances"]] == list(range(1, after["round"] + 1))
        if after["move"]["player"] == FUGITIVE:
            played = next(o for o in after["why"]["options"] if o["played"])
            assert played["station"] == after["positions"][0]
    for number, _, index in everything[-1]["why"]["chances"]:   # lets the page jump there
        assert everything[index]["round"] == number
        assert everything[index]["move"]["player"] == FUGITIVE


def test_nothing_is_explained_while_he_is_hidden():
    for frame in frames(Match(TEAM, "learned", 6), show=False):
        assert (frame["why"] is not None) == frame["over"]


def test_the_viewer_still_works_without_the_learning_software(monkeypatch):
    def missing(*_):
        raise ImportError("no torch")
    monkeypatch.setattr("viewer.match._explainer", missing)
    assert frames(Match(TEAM, "ghost", 1))[-1]["why"] is None


def test_corrected_chances_are_sensible():
    raw = np.linspace(0.01, 0.99, 50)
    for police in ("random", "blocker", "search-light", "search-medium", "search-heavy"):
        chance = explain.corrected(raw, [police] * 5)
        assert ((0 < chance) & (chance < 1)).all() and (np.diff(chance) > 0).all()
    heavy, light = (explain.corrected(np.array([0.8]), [p] * 5) for p in ("search-heavy", "blocker"))
    mixed = explain.corrected(np.array([0.8]), ["search-heavy", "blocker"] * 2 + ["blocker"])
    assert heavy < mixed < light


def test_correction_brings_estimates_closer_to_results():
    rows, escaped = study.play(["blocker"] * 5, 1500, seed=123_000)
    raw, result = rows["chance"], escaped[rows["game"]]
    fixed = explain.corrected(raw, ["blocker"] * 5)
    assert ((fixed - result) ** 2).mean() < ((raw - result) ** 2).mean()


def test_study_matches_the_simulator():
    _, escaped = study.play(["net"] * 5, 200, seed=50)
    assert np.array_equal(escaped, simulate(200, "net", "learned", seed=50).winners == 1)


def test_habits_are_counted_correctly():
    rows, escaped = study.play(["blocker"] * 5, 300, seed=9)
    habits = study.habits(rows, escaped)
    black = rows["ticket"] == 3
    assert habits["blackByRound"][3] == pytest.approx(black[rows["round"] == 4].mean(), abs=1e-3)
    assert len(habits["blackByRound"]) == 24 and habits["games"] == 300
    favourite = habits["stations"][0]
    assert favourite["visits"] == np.bincount(rows["station"]).max()


def test_saved_escapes_really_are_escapes():
    escapes = json.loads(study.ESCAPES.read_text())
    assert len(escapes) == 5
    first = escapes[0]
    assert simulate(1, first["police"], "learned", seed=first["seed"]).fugitive_wins == 1
