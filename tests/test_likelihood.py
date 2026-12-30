"""How likely each hiding place is, judged only from what the police have seen."""
import json

import numpy as np
import pytest
import torch

from board import BUS, TAXI, neighbours
from engine import FUGITIVE, ONGOING, action, game_from, legal_actions, new_game, play
from engine.rng import below, seeded
from sim import simulate
from train.core import likelihood, observe
from train.model import Policy, batch_from, load_weights

torch.set_num_threads(2)
FAR = (190, 191, 192, 193, 194)


def test_likelihood_covers_exactly_the_possible_places():
    rng = seeded(1)
    for seed in range(60):
        game = new_game(seed)
        while game.winner == ONGOING:
            chance = likelihood(game.state)
            assert set(np.flatnonzero(chance)) == game.possible
            assert chance.sum() == pytest.approx(1)
            options = legal_actions(game)
            game = play(game, options[below(rng, len(options))])


def test_places_reached_by_more_routes_are_likelier():
    game = play(game_from(fugitive=1, police=FAR, round=2), action(8, TAXI))   # seen on 8
    game = play(game_from(fugitive=8, police=FAR, round=3, possible={8}, start=game), action(18, TAXI))
    chance = likelihood(game.state)
    assert all(chance[s] == pytest.approx(1 / 3) for s in neighbours(8, TAXI))
    game = play(game_from(fugitive=18, police=FAR, round=4, possible=game.possible, start=game),
                action(8, TAXI))
    chance = likelihood(game.state)
    # 1 and 19 share neighbours 8 and 9, so those collect more than places with one way in.
    assert chance[8] > chance[31] and chance[9] > chance[32]


def test_likelihood_ignores_the_real_position():
    a, b = (game_from(f, FAR, turn=2, possible={60, 100}) for f in (60, 100))
    assert np.array_equal(likelihood(a.state), likelihood(b.state))


def test_recent_tickets_are_visible():
    def after(ticket, station):
        return play(game_from(fugitive=1, police=FAR, possible={1}), action(station, ticket))
    taxi, bus = observe(after(TAXI, 8).state[None]), observe(after(BUS, 46).state[None])
    assert not np.array_equal(taxi.numbers[0, 32:], bus.numbers[0, 32:])


def test_older_networks_play_exactly_as_before():
    """Results recorded before the new inputs existed."""
    for line in json.loads(open("tests/older_networks.json").read()):
        result = simulate(100, line["police"], line["fugitive"], seed=4242)
        assert result.rounds.tolist() == line["rounds"]
        assert result.winners.tolist() == line["winners"]


def test_new_inputs_can_be_learned_from():
    torch.manual_seed(0)
    policy = Policy()
    load_weights(policy, torch.load("models/police.pt", weights_only=True)["policy"])
    batch = batch_from(observe(np.stack([new_game(s).state for s in range(30)])))
    logits, value = policy(batch)
    (logits.square().sum() + value.sum()).backward()
    assert policy.trunk[0].weight.grad[:, 544:].abs().sum() > 0
    assert policy.score[0].weight.grad[:, 218:].abs().sum() > 0
