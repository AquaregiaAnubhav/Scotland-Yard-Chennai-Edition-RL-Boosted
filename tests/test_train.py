"""Training must play the real game, reward only results, and actually learn."""
import numpy as np
import pytest
import torch

from bots import FUGITIVE_BOTS, POLICE_BOTS, core as bot_core
from engine import (FUGITIVE, FUGITIVE_WINS, ONGOING, game_from, legal_actions, new_game, play)
from engine.rng import below, seeded
from sim import simulate
from train.core import FEATURES, advantages, observe, sample
from train.games import Games
from train.model import Policy, batch_from, log_probabilities
from train.imitate import Officers, Recorder, fit, load_records
from train.ppo import Trainer

torch.set_num_threads(2)


def look(*games):
    return observe(np.stack([g.state for g in games]))


def test_training_games_match_ordinary_games():
    """With Ghost choosing for Mr. X, results must equal the simulator's."""
    n = 60
    games = Games(n, [("net",) * 5], seed=500)
    first = np.zeros(n)
    while not first.all():
        actions = np.array([bot_core.choose(games.states[i], FUGITIVE_BOTS["ghost"], games.rngs[i])
                            for i in range(n)])
        reward, done, _ = games.step(actions)
        assert set(np.unique(reward[done == 0])) <= {0.0}   # nothing until a game ends
        assert set(np.unique(reward[done == 1])) <= {-1.0, 1.0}
        first = np.where(first == 0, reward, first)
    expected = simulate(n, "net", "ghost", seed=500).winners
    assert np.array_equal(first == 1, expected == FUGITIVE_WINS)


def test_a_finished_game_is_replaced_by_a_new_one():
    games = Games(50, [("net",) * 5], seed=0)
    rng = seeded(1)
    for _ in range(60):
        view = games.observe()
        picks = [view.actions[view.starts[i] + below(rng, view.starts[i + 1] - view.starts[i])]
                 for i in range(50)]
        games.step(np.array(picks))
        assert (games.states[:, 29] == ONGOING).all() and (games.states[:, 27] == FUGITIVE).all()


def test_opponents_follow_the_requested_mixture():
    teams = [("net",) * 5, ("random",) * 5]
    games = Games(4000, teams, seed=0, weights=[3, 1])
    assert 0.70 < (games.team == 0).mean() < 0.80


def test_choices_offered_are_exactly_the_legal_moves():
    rng = seeded(2)
    for seed in range(60):
        game = new_game(seed)
        while game.winner == ONGOING:
            view = look(game)
            assert view.actions.tolist() == [a for a in legal_actions(game)]
            assert view.features.shape == (len(view.actions), FEATURES)
            assert np.isfinite(view.features).all() and np.isfinite(view.numbers).all()
            options = legal_actions(game)
            game = play(game, options[below(rng, len(options))])


def test_an_officer_is_never_shown_the_fugitive():
    police = (1, 50, 90, 150, 199)
    a, b = (look(game_from(f, police, turn=2, possible={60, 100})) for f in (60, 100))
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_probabilities_add_up_and_ignore_the_rest_of_the_batch():
    torch.manual_seed(0)
    policy = Policy()
    games = [new_game(seed) for seed in range(12)]
    together = batch_from(look(*games))
    logits, value = policy(together)
    logp, _ = log_probabilities(logits, together)
    total = torch.zeros(12).index_add(0, together.owner[:together.real], logp[:together.real].exp())
    assert torch.allclose(total, torch.ones(12), atol=1e-5)
    alone_batch = batch_from(look(games[5]))
    alone, alone_value = policy(alone_batch)
    start, stop = together.starts[5], together.starts[6]
    assert torch.allclose(logits[start:stop], alone[:alone_batch.real], atol=1e-5)
    assert torch.allclose(value[5], alone_value[0], atol=1e-5)


def test_sampling_follows_the_probabilities():
    n, starts = 40_000, np.arange(0, 40_000 * 3 + 1, 3)
    logits = np.tile(np.log([0.6, 0.3, 0.1]).astype(np.float32), n)
    picks, logp = sample(logits, starts, np.stack([seeded(i) for i in range(n)]))
    share = np.bincount(picks - starts[:-1], minlength=3) / n
    assert np.allclose(share, [0.6, 0.3, 0.1], atol=0.01)
    assert np.allclose(np.exp(logp), np.array([0.6, 0.3, 0.1])[picks - starts[:-1]], atol=1e-5)


def test_advantages_on_a_worked_example():
    # Two steps, then a win. Values 0.2 and 0.5; no credit crosses into the next game.
    reward = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)
    done = np.array([[0], [1], [0]], dtype=np.int8)
    value = np.array([[0.2], [0.5], [0.1]], dtype=np.float32)
    got = advantages(reward, done, value, np.array([0.3], dtype=np.float32), 0.5)
    assert np.allclose(got[:, 0], [0.3 + 0.5 * 0.5, 0.5, 0.2])


def small_trainer(**options):
    torch.manual_seed(0)
    return Trainer([("chaser",) * 5], seed=0, games=256, steps=16, batch=1024, device="cpu",
                   **options)


def test_it_learns():
    trainer = small_trainer()
    trainer.games.set_teams([("random",) * 5])
    before = trainer.evaluate(("random",) * 5, 1000, seed=10**6)
    for _ in range(12):
        trainer.iterate()
    after = trainer.evaluate(("random",) * 5, 1000, seed=10**6)
    assert after > before + 0.15


def test_evaluation_equals_playing_each_game_once():
    trainer = small_trainer()
    n = 200
    table = Games(n, [("net",) * 5], seed=900)
    result = np.zeros(n)
    while not result.all():
        view = table.observe()
        pick, _ = sample(trainer.think(view)[0], view.starts, table.rngs)
        reward, _, _ = table.step(view.actions[pick])
        result = np.where(result == 0, reward, result)
    assert trainer.evaluate(("net",) * 5, n, seed=900) == (result == 1).mean()


def record(tmp_path, games=24, simulations=200):
    recorder = Recorder(small_trainer().policy, seed=0, games=games, simulations=simulations)
    recorder.run(tmp_path / "part.npz", rounds=6)
    return recorder, load_records([tmp_path / "part.npz"])


def test_recordings_hide_the_fugitive_and_match_the_legal_moves(tmp_path):
    _, (states, shares) = record(tmp_path)
    assert len(states) > 100
    assert (states[:, 0] == 0).all() and (states[:, 27] != FUGITIVE).all()
    view = observe(states)
    for i in range(len(states)):
        n = view.starts[i + 1] - view.starts[i]
        assert n > 1 and shares[i, :n].sum() == pytest.approx(1) and not shares[i, n:].any()


def test_recorded_preferences_are_those_of_the_search(tmp_path):
    # An officer beside a certain Mr. X should put nearly everything on the capture.
    game = game_from(fugitive=8, police=(18, 190, 191, 192, 193), turn=1, possible={8})
    recorder = Recorder(small_trainer().policy, seed=0, games=1, simulations=2000)
    recorder.table.states[0] = game.state
    states, shares = recorder.police_turns()
    view = observe(states[:1])
    assert view.actions[shares[0].argmax()] // 8 + 1 == 8


def test_imitation_learns_from_recordings(tmp_path):
    record(tmp_path, games=60)
    torch.manual_seed(0)
    policy, before, after = fit([tmp_path / "part.npz"], epochs=30, batch=64, device="cpu")
    assert after["loss"] < before["loss"] - 0.05
    assert after["agreement"] > before["agreement"]


def test_games_against_the_imitation_are_real_games():
    officers = Officers(Policy(), "cpu")
    table = Games(64, [("imitation",) * 5, ("imitation", "net", "net", "imitation", "random")],
                  seed=0, officers=officers)
    rng, ended = seeded(1), 0
    for _ in range(40):
        view = table.observe()
        assert (table.states[:, 27] == FUGITIVE).all() and (table.states[:, 29] == ONGOING).all()
        picks = [view.actions[view.starts[i] + below(rng, view.starts[i + 1] - view.starts[i])]
                 for i in range(64)]
        reward, done, _ = table.step(np.array(picks))
        assert ((reward != 0) == (done == 1)).all()
        ended += done.sum()
    assert ended > 64


def test_training_can_be_stopped_and_resumed_exactly(tmp_path):
    a = small_trainer()
    a.iterate()
    a.save(tmp_path / "x.pt")
    b = small_trainer()
    b.load(tmp_path / "x.pt")
    assert b.games_played == a.games_played
    a.iterate(), b.iterate()
    for x, y in zip(a.policy.parameters(), b.policy.parameters()):
        assert torch.equal(x, y)
