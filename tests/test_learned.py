"""The trained Mr. X, as people meet him in the viewer and simulator."""
import threading

import numpy as np
import pytest
import torch

from bots import choose
from engine import game_from, legal_actions, new_game
from engine.rng import seeded
from sim import Cancelled, simulate
from viewer.match import Match

torch.set_num_threads(2)
TEAM = ["net", "blocker", "chaser", "blocker", "net"]


MIXED = ["learned", "net", "learned", "blocker", "random"]


@pytest.mark.parametrize("team, fugitive", [(TEAM, "learned"), (["learned"] * 5, "learned-2"),
                                            (MIXED, "learned-2"), (MIXED, "ghost")])
def test_watched_games_match_simulated_ones(team, fugitive):
    result = simulate(20, team, fugitive, seed=70)
    for i in range(20):
        match, index = Match(team, fugitive, 70 + i), 0
        while not (frame := match.frame(index, True))["over"]:
            index += 1
        assert frame["round"] == result.rounds[i]
        assert frame["winner"] == ("fugitive" if result.winners[i] == 1 else "police")
        assert frame["ending"] == ("captured", "trapped", "survived", "police stuck")[result.ending_codes[i]]


def test_he_plays_well():
    assert simulate(400, "blocker", "learned", seed=10**6).fugitive_wins > 360


def test_trained_police_play_well():
    assert simulate(400, "learned", "ghost", seed=10**6).police_wins > 360
    assert simulate(400, "learned", "learned", seed=10**6).police_wins > 240


def test_the_newer_fugitive_copes_better_with_trained_police():
    newer, older = (simulate(400, "learned", f, seed=10**6).fugitive_wins for f in ("learned-2", "learned"))
    assert newer > older + 100


def test_trained_police_cannot_tell_where_he_really_is():
    places = {60, 76, 100, 128, 140}
    picks = {choose(game_from(fugitive=f, police=(1, 50, 90, 150, 199), turn=2, possible=places),
                    "learned", seeded(0)) for f in places}
    assert len(picks) == 1


def test_results_do_not_depend_on_how_games_are_grouped():
    whole = simulate(90, "net", "learned", seed=5)
    parts = [simulate(45, "net", "learned", seed=s) for s in (5, 50)]
    assert np.array_equal(whole.rounds, np.concatenate([p.rounds for p in parts]))


def test_his_simulations_can_be_cancelled():
    with pytest.raises(Cancelled):
        simulate(10**5, "net", "learned", on_progress=lambda done: False)


def test_he_can_be_watched_while_a_simulation_runs():
    problems = []

    def run():
        try:
            for _ in range(5):
                simulate(300, "blocker", "learned")
        except Exception as problem:
            problems.append(problem)
    background = threading.Thread(target=run)
    background.start()
    while background.is_alive():
        game = new_game(3)
        assert choose(game, "learned", seeded(0)) in legal_actions(game)
    background.join()
    assert not problems
