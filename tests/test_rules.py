"""One test per rule in plan.md (A1). Stations are real; see board/connections.txt.

Handy facts: 1 -taxi- 8, 9 | 1 -bus- 46, 58 | 1 -underground- 46
             2 -taxi- 10, 20 | 30 -taxi- 17, 42 | 115 -boat- 108, 157
"""
import numpy as np
import pytest

from board import BOAT, BUS, START_STATIONS, TAXI, UNDERGROUND
from engine import (BLACK, DOUBLE, FUGITIVE, FUGITIVE_WINS, ONGOING, PASS, POLICE_WIN,
                    REVEAL_ROUNDS, action, decode, game_from, legal_actions, new_game,
                    play, police_view)

FAR = (190, 191, 192, 193, 194)  # police parked well away from low-numbered stations


def moves(game):
    return {decode(a) for a in legal_actions(game)}


def police_pass_round(game):
    """Every officer takes their first legal move."""
    while game.turn != FUGITIVE and game.winner == ONGOING:
        game = play(game, legal_actions(game)[0])
    return game


# --- setup ---------------------------------------------------------------

def test_players_start_on_different_start_stations():
    for seed in range(200):
        positions = new_game(seed).positions
        assert len(set(positions)) == 6
        assert set(positions) <= set(START_STATIONS)


def test_every_start_station_is_used_by_the_fugitive():
    assert {new_game(seed).positions[0] for seed in range(500)} == set(START_STATIONS)


def test_same_seed_gives_the_same_start():
    assert new_game(7).positions == new_game(7).positions


def test_starting_tickets():
    game = new_game(0)
    assert game.fugitive_tickets == {TAXI: 4, BUS: 3, UNDERGROUND: 3, BLACK: 5, DOUBLE: 2}
    assert game.police_tickets == [{TAXI: 10, BUS: 8, UNDERGROUND: 4}] * 5


def test_reveal_rounds():
    assert REVEAL_ROUNDS == (3, 8, 13, 18, 24)


# --- fugitive moves ------------------------------------------------------

def test_fugitive_moves_first_then_officers_in_order():
    game = game_from(fugitive=1, police=FAR)
    order = [game.turn]
    game = play(game, action(8, TAXI))
    while game.turn != FUGITIVE:
        order.append(game.turn)
        game = play(game, legal_actions(game)[0])
    assert order == [0, 1, 2, 3, 4, 5]


def test_fugitive_options_match_links_and_tickets():
    game = game_from(fugitive=1, police=FAR, fugitive_tickets={DOUBLE: 0, BLACK: 0})
    assert moves(game) == {(8, TAXI, False), (9, TAXI, False), (46, BUS, False),
                           (58, BUS, False), (46, UNDERGROUND, False)}


def test_black_ticket_covers_every_link_once():
    game = game_from(fugitive=1, police=FAR,
                     fugitive_tickets={TAXI: 0, BUS: 0, UNDERGROUND: 0, DOUBLE: 0})
    found = [decode(a) for a in legal_actions(game)]
    assert sorted(found) == [(8, BLACK, False), (9, BLACK, False),
                             (46, BLACK, False), (58, BLACK, False)]


def test_boats_need_a_black_ticket():
    with_black = game_from(fugitive=115, police=FAR[:4] + (199,), fugitive_tickets={DOUBLE: 0})
    without = game_from(fugitive=115, police=FAR[:4] + (199,),
                        fugitive_tickets={DOUBLE: 0, BLACK: 0})
    assert (157, BLACK, False) in moves(with_black)
    assert not {157, 108} & {station for station, _, _ in moves(without)}


def test_fugitive_cannot_enter_an_officers_station():
    game = game_from(fugitive=1, police=(8,) + FAR[1:], fugitive_tickets={DOUBLE: 0})
    assert 8 not in {station for station, _, _ in moves(game)}


def test_fugitive_ticket_leaves_the_game():
    game = play(game_from(fugitive=1, police=FAR), action(8, TAXI))
    assert game.fugitive_tickets[TAXI] == 3
    assert all(t == {TAXI: 10, BUS: 8, UNDERGROUND: 4} for t in game.police_tickets)


def test_illegal_move_is_refused():
    game = game_from(fugitive=1, police=FAR)
    with pytest.raises(ValueError):
        play(game, action(100, TAXI))


def test_play_does_not_change_the_earlier_position():
    game = game_from(fugitive=1, police=FAR)
    play(game, action(8, TAXI))
    assert game.positions[0] == 1 and game.turn == FUGITIVE


# --- double moves --------------------------------------------------------

def test_double_move_gives_two_moves_and_uses_two_rounds():
    game = play(game_from(fugitive=1, police=FAR), action(8, TAXI, double=True))
    assert (game.turn, game.round) == (FUGITIVE, 1)
    assert game.fugitive_tickets[DOUBLE] == 1
    game = play(game, action(18, TAXI))
    assert (game.turn, game.round) == (1, 2)
    assert game.fugitive_tickets[TAXI] == 2


def test_second_half_cannot_start_another_double():
    game = play(game_from(fugitive=1, police=FAR), action(8, TAXI, double=True))
    assert not any(double for _, _, double in moves(game))


def test_no_double_without_a_double_ticket():
    game = game_from(fugitive=1, police=FAR, fugitive_tickets={DOUBLE: 0})
    assert not any(double for _, _, double in moves(game))


def test_no_double_when_only_one_round_is_left():
    assert any(d for _, _, d in moves(game_from(fugitive=1, police=FAR, round=22)))
    assert not any(d for _, _, d in moves(game_from(fugitive=1, police=FAR, round=23)))


def test_no_double_when_the_second_move_would_be_impossible():
    game = game_from(fugitive=1, police=FAR, fugitive_tickets={TAXI: 1, BUS: 0, UNDERGROUND: 0,
                                                               BLACK: 0})
    assert moves(game) == {(8, TAXI, False), (9, TAXI, False)}


def test_double_across_a_reveal_round_shows_the_first_stop():
    game = play(game_from(fugitive=1, police=FAR, round=2), action(8, TAXI, double=True))
    assert game.last_seen == (8, 3)
    game = play(game, action(18, TAXI))
    assert game.last_seen == (8, 3)
    assert game.positions[0] == 18


# --- police moves --------------------------------------------------------

def test_officer_ticket_goes_to_the_fugitive():
    game = play(game_from(fugitive=30, police=(1,) + FAR[1:]), action(17, TAXI))
    game = play(game, action(46, BUS))
    assert game.police_tickets[0] == {TAXI: 10, BUS: 7, UNDERGROUND: 4}
    assert game.fugitive_tickets[BUS] == 4


def test_officers_cannot_share_a_station():
    game = play(game_from(fugitive=30, police=(1, 8) + FAR[2:]), action(17, TAXI))
    assert 8 not in {station for station, _, _ in moves(game)}


def test_officers_cannot_use_boats():
    game = play(game_from(fugitive=30, police=(115,) + FAR[1:]), action(17, TAXI))
    assert not {108, 157} & {station for station, _, _ in moves(game)}


def test_officer_without_a_usable_ticket_passes():
    game = game_from(fugitive=30, police=(2,) + FAR[1:],
                     police_tickets=[{TAXI: 0}] + [{}] * 4)
    game = play(game, action(17, TAXI))
    assert legal_actions(game) == [PASS]
    after = play(game, PASS)
    assert after.turn == 2 and after.positions[1] == 2


def test_officer_who_can_move_may_not_pass():
    game = play(game_from(fugitive=30, police=FAR), action(17, TAXI))
    assert PASS not in legal_actions(game)


# --- how games end -------------------------------------------------------

def test_capture_wins_for_the_police():
    game = play(game_from(fugitive=1, police=(18,) + FAR[1:]), action(8, TAXI))
    game = play(game, action(8, TAXI))
    assert game.winner == POLICE_WIN
    assert legal_actions(game) == []


def test_fugitive_wins_after_the_police_finish_round_24():
    game = play(game_from(fugitive=1, police=FAR, round=23), action(8, TAXI))
    assert game.round == 24 and game.winner == ONGOING
    assert police_pass_round(game).winner == FUGITIVE_WINS


def test_officer_can_still_capture_in_round_24():
    game = play(game_from(fugitive=1, police=(18,) + FAR[1:], round=23), action(8, TAXI))
    assert play(game, action(8, TAXI)).winner == POLICE_WIN


def test_fugitive_wins_when_no_officer_can_move():
    broke = [{TAXI: 0, BUS: 0, UNDERGROUND: 0}] * 5
    game = play(game_from(fugitive=1, police=FAR, police_tickets=broke), action(8, TAXI))
    assert game.winner == FUGITIVE_WINS


def test_trapped_fugitive_loses():
    # Station 2 only leads to 10 and 20, and officers hold both.
    game = game_from(fugitive=2, police=(20, 10) + FAR[2:], turn=5)
    assert police_pass_round(game).winner == POLICE_WIN


# --- hidden information --------------------------------------------------

def test_possible_places_start_as_the_unused_start_stations():
    game = new_game(3)
    assert game.possible == set(START_STATIONS) - set(game.positions[1:])


def test_possible_places_follow_the_ticket_shown():
    game = play(game_from(fugitive=1, police=FAR, possible={1, 2}), action(8, TAXI))
    assert game.possible == {8, 9, 10, 20}


def test_black_ticket_spreads_possible_places_over_every_link():
    game = play(game_from(fugitive=1, police=FAR, possible={1, 115}), action(8, BLACK))
    assert game.possible == {8, 9, 46, 58, 102, 114, 126, 127, 108, 157}


def test_reveal_pins_the_fugitive_down():
    game = play(game_from(fugitive=1, police=FAR, round=2, possible={1, 2}), action(8, TAXI))
    assert game.possible == {8}
    assert game.last_seen == (8, 3)


def test_officer_arriving_rules_a_station_out():
    game = play(game_from(fugitive=1, police=(2,) + FAR[1:], possible={1, 2}), action(8, TAXI))
    assert 20 in game.possible
    assert 20 not in play(game, action(20, TAXI)).possible


def test_ticket_log_records_what_the_police_saw():
    game = play(game_from(fugitive=1, police=FAR), action(8, BLACK, double=True))
    game = play(game, action(18, TAXI))
    assert game.log == [(BLACK, True), (TAXI, False)]


def test_police_view_hides_the_fugitive():
    a = play(game_from(fugitive=1, police=FAR, possible={1, 2}), action(8, TAXI))
    b = play(game_from(fugitive=2, police=FAR, possible={1, 2}), action(10, TAXI))
    assert police_view(a).positions[0] == 0
    assert np.array_equal(police_view(a).state, police_view(b).state)
    assert a.positions[0] == 8  # the real game is untouched
