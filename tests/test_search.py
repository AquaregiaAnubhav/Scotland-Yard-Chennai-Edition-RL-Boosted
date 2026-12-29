"""Tree search: it should see things the simple bots miss."""
import numpy as np
import pytest

from bots import choose
from bots.search import playout_wins
from engine import (BLACK, DOUBLE, FUGITIVE, ONGOING, decode, game_from, legal_actions,
                    new_game, play)
from engine import core
from engine.rng import below, seeded
from sim import simulate

FAR = (190, 191, 192, 193, 194)


def test_fast_rules_agree_with_the_full_rules():
    """Search skips tracking possible places. Nothing else may differ."""
    for seed in range(200):
        game, rng = new_game(seed), seeded(seed)
        fast = game.state[:core.POSSIBLE].copy()
        while game.winner == ONGOING:
            options = legal_actions(game)
            chosen = options[below(rng, len(options))]
            game = play(game, chosen)
            core.apply_fast(fast, chosen)
            assert np.array_equal(fast, game.state[:core.POSSIBLE])


def test_playouts_favour_the_side_that_is_winning():
    surrounded = game_from(fugitive=2, police=(9, 11, 33, 21, 34), turn=1)
    far_away = game_from(fugitive=7, police=FAR, turn=1, round=22)
    assert playout_wins(surrounded.state, 400, seeded(0)) > 360   # police wins out of 400
    assert playout_wins(far_away.state, 400, seeded(0)) == 0


def test_officer_takes_the_last_exit_instead_of_chasing():
    # Mr. X is known to be on 2, whose exits are 10 and 20. Officer 4 holds 10. Officer 5,
    # on 33, moves last: stepping onto 20 traps Mr. X and wins at once.
    game = game_from(fugitive=2, police=FAR[:3] + (10, 33), turn=5, possible={2})
    station, _, _ = decode(choose(game, "search-light", seeded(0)))
    assert station == 20


def test_fugitive_does_not_walk_into_a_dead_end():
    # From 10 every way on is out of reach this turn, but 2 only leads on to 20, beside
    # officers on 9 and 33 who would shut it.
    game = game_from(fugitive=10, police=(9, 33, 32, 190, 191), possible={10},
                     fugitive_tickets={DOUBLE: 0, BLACK: 0})
    assert 2 in {decode(a)[0] for a in legal_actions(game)}
    for seed in range(10):
        assert decode(choose(game, "search-light", seeded(seed)))[0] != 2


def test_fugitive_keeps_black_tickets_when_they_hide_nothing():
    for round_ in (0, 1, 2, 7):   # rounds 1 and 2, then reveals in rounds 3 and 8
        game = game_from(fugitive=100, police=FAR, round=round_, possible={100, 60, 76})
        for seed in range(5):
            assert decode(choose(game, "search-light", seeded(seed)))[1] != BLACK


def test_search_is_repeatable():
    game = game_from(fugitive=100, police=(1, 50, 90, 150, 199), turn=1, possible={60, 76, 100})
    assert len({choose(game, "search-light", seeded(8)) for _ in range(5)}) == 1


@pytest.mark.parametrize("bot", ["search-medium", "search-heavy"])
def test_stronger_searches_also_play(bot):
    hunted = game_from(fugitive=100, police=(1, 50, 90, 150, 199), turn=1, possible={60, 100})
    fleeing = game_from(fugitive=100, police=(1, 50, 90, 150, 199))
    for game in (hunted, fleeing):
        assert choose(game, bot, seeded(0)) in legal_actions(game)


def test_search_police_beat_the_best_simple_police():
    # Measured over 300 games: about 54% against 24%.
    search = simulate(100, "search-light", "search-light").police_wins
    assert search > simulate(100, "blocker", "search-light").police_wins + 8


def test_search_fugitive_beats_the_best_simple_fugitive():
    search = simulate(100, "blocker", "search-light").fugitive_wins
    assert search > simulate(100, "blocker", "ghost").fugitive_wins
