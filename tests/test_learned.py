"""The trained Mr. X, as people meet him in the viewer and simulator."""
import threading

import numpy as np
import pytest
import torch

from bots import choose
from engine import ONGOING, legal_actions, new_game
from engine.rng import seeded
from sim import Cancelled, simulate
from viewer.match import Match

torch.set_num_threads(2)
TEAM = ["net", "blocker", "chaser", "blocker", "net"]


def test_watched_games_match_simulated_ones():
    result = simulate(30, TEAM, "learned", seed=70)
    for i in range(30):
        match, index = Match(TEAM, "learned", 70 + i), 0
        while not (frame := match.frame(index, True))["over"]:
            index += 1
        assert frame["round"] == result.rounds[i]
        assert frame["winner"] == ("fugitive" if result.winners[i] == 1 else "police")
        assert frame["ending"] == ("captured", "trapped", "survived", "police stuck")[result.ending_codes[i]]


def test_he_plays_well():
    assert simulate(400, "blocker", "learned", seed=10**6).fugitive_wins > 360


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
