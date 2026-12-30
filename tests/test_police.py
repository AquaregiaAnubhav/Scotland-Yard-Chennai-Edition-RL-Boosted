"""Training the police: the same game seen from the other side."""
import numpy as np
import pytest
import torch

from bots import POLICE_BOTS, core as bot_core
from engine import FUGITIVE, ONGOING, POLICE_WIN
from sim import simulate
from train import rivals
from train.arena import escape_rate
from train.games import Games, NetworkPlayer, PoliceGames
from train.model import Policy
from train.ppo import Trainer

torch.set_num_threads(2)


def test_police_training_games_match_ordinary_games():
    """With Net choosing for every officer, results must equal the simulator's."""
    n = 60
    table = PoliceGames(n, ["ghost"], seed=500)
    first = np.zeros(n)
    while not first.all():
        assert (table.states[:, 27] != FUGITIVE).all() and (table.states[:, 29] == ONGOING).all()
        actions = np.array([bot_core.choose(table.states[i], POLICE_BOTS["net"], table.rngs[i])
                            for i in range(n)])
        reward, done, _ = table.step(actions)
        assert ((reward != 0) == (done == 1)).all()
        first = np.where(first == 0, reward, first)
    expected = simulate(n, "net", "ghost", seed=500).winners
    assert np.array_equal(first == 1, expected == POLICE_WIN)


def test_police_see_no_trace_of_the_fugitive():
    table = PoliceGames(40, ["ghost"], seed=1)
    view = table.observe()
    moved = table.states.copy()
    table.states[:, 0] = 1                       # put him somewhere else entirely
    for a, b in zip(view, table.observe()):
        assert np.array_equal(a, b)
    table.states[:] = moved


def test_opponents_can_be_networks_and_bots_together():
    torch.manual_seed(0)
    table = PoliceGames(64, [NetworkPlayer(Policy()), "runner", NetworkPlayer(Policy())], seed=0,
                        weights=[1, 1, 2])
    assert set(np.unique(table.team)) == {0, 1, 2}
    ended = 0
    for _ in range(150):  # thirty rounds, longer than any game
        view = table.observe()
        _, done, team = table.step(view.actions[view.starts[:-1]])
        ended += done.sum()
    assert ended >= 64


def test_several_police_networks_can_face_the_fugitive():
    torch.manual_seed(0)
    players = {"a": NetworkPlayer(Policy()), "b": NetworkPlayer(Policy())}
    table = Games(32, [("a",) * 5, ("b", "a", "net", "b", "random")], seed=0, networks=players)
    for _ in range(20):
        view = table.observe()
        table.step(view.actions[view.starts[:-1]])
        assert (table.states[:, 27] == FUGITIVE).all()


def test_arena_agrees_with_the_simulator():
    expected = simulate(300, "blocker", "ghost", seed=77).fugitive_wins / 300
    assert escape_rate("ghost", ("blocker",) * 5, 300, seed=77) == expected


def test_police_learn():
    torch.manual_seed(0)
    trainer = Trainer(table=PoliceGames(128, ["random"], seed=0), steps=32, batch=1024)

    def caught():
        team = {"us": NetworkPlayer(trainer.policy, best=True)}
        return 1 - escape_rate("random", ("us",) * 5, 500, seed=10**6, networks=team)
    before = caught()
    for _ in range(12):
        trainer.iterate()
    assert caught() > before + 0.1


def test_both_sides_take_turns_and_a_restart_repeats_nothing(tmp_path, monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(rivals, "log", lambda text: None)
    for name in ("mr-x-search", "mr-x-0", "officers-1"):
        torch.save({"policy": Policy().state_dict()}, tmp_path / f"{name}.pt")
    plan = dict(folder=tmp_path, device="cpu", rounds=2, minutes=0.03, police_share=1, check_games=20,
                options=dict(games=16, steps=8, batch=64))
    rivals.alternate(**plan)
    files = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    assert {"police-1.pt", "rival-1.pt", "police-2.pt", "rival-2.pt"} <= set(files)
    rivals.alternate(**plan)
    assert files == {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    said = []
    monkeypatch.setattr(rivals, "log", said.append)
    rivals.final_exam(tmp_path, rounds=2, games=20, bot_games=1)
    assert sum("Exam:" in line for line in said) == 6
