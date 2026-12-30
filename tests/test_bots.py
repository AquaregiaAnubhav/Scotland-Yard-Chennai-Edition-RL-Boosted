"""What each strategy should do in positions where the right idea is clear."""
import numpy as np
import pytest

from board import BUS, DISTANCE, TAXI, UNDERGROUND, neighbours
from bots import FUGITIVE_BOTS, POLICE_BOTS, choose
from engine import (BLACK, DOUBLE, FUGITIVE, ONGOING, action, decode, game_from,
                    legal_actions, new_game, play)
from engine.rng import seeded

FAR = (190, 191, 192, 193, 194)
# The three search strengths share one implementation, so the lightest stands in for all.
HEAVIER = ("search-medium", "search-heavy")
POLICE = [name for name in POLICE_BOTS if name not in HEAVIER and "learned" not in name]
FUGITIVES = [name for name in FUGITIVE_BOTS if name not in HEAVIER and "learned" not in name]
THINKING_POLICE = [name for name in POLICE if name != "random"]


def closest(station, police):
    return min(DISTANCE[station, p] for p in police)


@pytest.mark.parametrize("police", POLICE)
@pytest.mark.parametrize("fugitive", FUGITIVES)
def test_every_bot_always_plays_a_legal_move(police, fugitive):
    for seed in range(2 if "search-light" in (police, fugitive) else 15):
        game, rng = new_game(seed), seeded(seed)
        while game.winner == ONGOING:
            game = play(game, choose(game, fugitive if game.turn == FUGITIVE else police, rng))


@pytest.mark.parametrize("bot", POLICE)
def test_police_cannot_tell_where_the_fugitive_really_is(bot):
    places = {60, 76, 100, 128, 140}
    for seed in range(20):
        picks = {choose(game_from(fugitive=f, police=(1, 50, 90, 150, 199), turn=1 + seed % 5,
                                  possible=places), bot, seeded(seed)) for f in places}
        assert len(picks) == 1


def test_choosing_leaves_the_game_unchanged():
    game = game_from(fugitive=60, police=FAR, turn=1, possible={60, 61})
    before = game.state.copy()
    choose(game, "net", seeded(0))
    assert np.array_equal(before, game.state)


@pytest.mark.parametrize("bot", THINKING_POLICE)
def test_police_take_a_certain_capture(bot):
    game = game_from(fugitive=8, police=(18,) + FAR[1:], turn=1, possible={8})
    assert choose(game, bot, seeded(0)) == action(8, TAXI)


@pytest.mark.parametrize("bot", ["chaser", "net"])
def test_police_close_in_on_a_known_location(bot):
    for start in (1, 30, 91, 162, 199):
        game = game_from(fugitive=100, police=(start,) + FAR[1:], turn=1, possible={100})
        station, _, _ = decode(choose(game, bot, seeded(start)))
        assert DISTANCE[station, 100] == DISTANCE[start, 100] - 1


def test_net_minimises_total_distance():
    places = [60, 76, 100, 128]
    game = game_from(fugitive=60, police=(89,) + FAR[1:], turn=1, possible=set(places))
    total = lambda s: sum(int(DISTANCE[s, p]) for p in places)
    best = min(total(decode(a)[0]) for a in legal_actions(game))
    assert total(decode(choose(game, "net", seeded(1)))[0]) == best


def test_blocker_covers_what_teammates_leave_open():
    # Officer 2 on 140 already watches the crowd around it. Station 1 is a lone possibility
    # that nobody is near. Officer 1, on 23, can help with either.
    crowd = {n for t in (TAXI, BUS, UNDERGROUND) for n in neighbours(140, t)}
    game = game_from(fugitive=1, police=(23, 140, 190, 136, 173), turn=1, possible=crowd | {1})
    after = {bot: decode(choose(game, bot, seeded(0)))[0] for bot in ("blocker", "net")}
    assert DISTANCE[after["blocker"], 1] < DISTANCE[23, 1]
    assert DISTANCE[after["net"], 1] >= DISTANCE[23, 1]  # net joins the crowd instead


def test_runner_keeps_the_closest_officer_as_far_away_as_possible():
    police = (1, 46, 58, 13, 89)
    game = game_from(fugitive=100, police=police)
    singles = [decode(a) for a in legal_actions(game) if not decode(a)[2]]
    station, _, double = decode(choose(game, "runner", seeded(0)))
    assert not double
    assert closest(station, police) == max(closest(s, police) for s, _, _ in singles)


# Station 2 leads only to 10 and 20. Officers on 11 and 9 threaten both.
CORNERED = dict(fugitive=2, police=(11, 9) + FAR[2:])


@pytest.mark.parametrize("bot", ["runner", "ghost", "search-light"])
def test_fugitive_saves_doubles_for_emergencies(bot):
    assert not decode(choose(game_from(fugitive=100, police=FAR), bot, seeded(0)))[2]
    assert decode(choose(game_from(**CORNERED), bot, seeded(0)))[2]


@pytest.mark.parametrize("bot", ["runner", "ghost", "search-light"])
def test_double_move_ends_somewhere_safe(bot):
    game, rng = game_from(**CORNERED), seeded(0)
    game = play(game, choose(game, bot, rng))
    game = play(game, choose(game, bot, rng))
    assert closest(game.positions[0], CORNERED["police"]) >= 2


def test_ghost_never_steps_next_to_an_officer_when_it_can_avoid_it():
    for seed in range(100):
        game, rng = new_game(seed), seeded(seed)
        while game.winner == ONGOING:
            bot = "ghost" if game.turn == FUGITIVE else "net"
            chosen = choose(game, bot, rng)
            if bot == "ghost":
                police = game.positions[1:]
                options = [decode(a) for a in legal_actions(game)]
                if any(closest(s, police) >= 2 for s, _, d in options if not d):
                    station, _, double = decode(chosen)
                    assert double or closest(station, police) >= 2
            game = play(game, chosen)


def test_ghost_picks_the_ticket_that_hides_it_best():
    # From 1 or 2 a taxi leaves 4 places open; a bus or underground pins it to station 1's links.
    game = game_from(fugitive=1, police=FAR, round=3, possible={1, 2},
                     fugitive_tickets={BLACK: 0, DOUBLE: 0})
    assert decode(choose(game, "ghost", seeded(0)))[1] == TAXI


def test_ghost_does_not_waste_black_tickets():
    wide = game_from(fugitive=100, police=FAR, possible={100, 60, 76})
    assert decode(choose(wide, "ghost", seeded(0)))[1] != BLACK          # round 1
    reveal = game_from(fugitive=100, police=FAR, round=7, possible={100, 60, 76})
    assert decode(choose(reveal, "ghost", seeded(0)))[1] != BLACK        # shown in round 8


def test_unknown_or_wrong_side_strategies_are_refused():
    with pytest.raises(ValueError, match="nonsense"):
        choose(new_game(0), "nonsense", seeded(0))
    with pytest.raises(ValueError, match="net"):
        choose(new_game(0), "net", seeded(0))
