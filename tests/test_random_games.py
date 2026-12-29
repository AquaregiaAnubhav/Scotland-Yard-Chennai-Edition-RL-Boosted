"""Play thousands of random games and check nothing impossible ever happens."""
import random

import numpy as np
import pytest

from board import START_STATIONS, neighbours
from engine import (FUGITIVE_WINS, ONGOING, PASS, POLICE_WIN, REVEAL_ROUNDS, decode,
                    legal_actions, new_game, play)

GAMES = 2000
BLOCK = 250  # blocks run side by side


@pytest.mark.parametrize("first", range(0, GAMES, BLOCK))
def test_random_games_never_reach_an_impossible_state(first):
    winners = set()
    for seed in range(first, first + BLOCK):
        choose = random.Random(seed)
        game = new_game(seed)
        while game.winner == ONGOING:
            options = legal_actions(game)
            assert options, "a running game always offers a move"
            assert len(options) == len(set(options))
            chosen = choose.choice(options)
            before, game = game, play(game, chosen)
            mover = before.turn

            if chosen != PASS:
                station, ticket, _ = decode(chosen)
                assert game.positions[mover] == station
                kinds = range(4) if ticket == 3 else (ticket,)
                assert any(station in neighbours(before.positions[mover], k) for k in kinds)
            assert len(set(game.positions[1:])) == 5
            caught = game.positions[0] in game.positions[1:]
            assert caught <= (game.winner == POLICE_WIN)
            assert game.positions[0] in game.possible
            assert game.round <= 24 and len(game.log) == game.round
            assert min(game.fugitive_tickets.values()) >= 0
            assert all(min(t.values()) >= 0 for t in game.police_tickets)
            if mover == 0 and game.round in REVEAL_ROUNDS:
                assert game.possible == {game.positions[0]}
                assert game.last_seen == (game.positions[0], game.round)
        winners.add(game.winner)
        assert legal_actions(game) == []
    assert winners == {FUGITIVE_WINS, POLICE_WIN}


def test_a_replayed_game_is_identical():
    def run():
        choose, game = random.Random(5), new_game(5)
        while game.winner == ONGOING:
            game = play(game, choose.choice(legal_actions(game)))
        return game.state
    assert np.array_equal(run(), run())
