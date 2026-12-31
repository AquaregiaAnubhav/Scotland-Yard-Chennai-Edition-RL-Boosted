"""A person playing either side."""
import json

import pytest
import torch

from engine import legal_actions, new_game
from viewer.match import Match, NotYourMove
from tests.test_viewer import ask, site, status  # noqa: F401 (site is a fixture)

torch.set_num_threads(2)
BOTS = ["net"] * 5
US = ["you"] * 5


def advance(match, index, show=True):
    """Move on until the person must choose or the game is over."""
    frame = match.frame(index, show)
    while not frame["over"] and not frame["yourTurn"]:
        index += 1
        frame = match.frame(index, show)
    return frame


def play_through(match, show=True, pick=0):
    frame, seen = advance(match, 0, show), []
    while not frame["over"]:
        seen.append(frame)
        match.move(frame["index"], frame["choices"][pick % len(frame["choices"])]["action"])
        frame = advance(match, frame["index"] + 1, show)
    return seen, frame


def test_the_game_waits_for_the_person():
    match = Match(BOTS, "you", 1)
    first = match.frame(0, True)
    assert first["yourTurn"] and first["turn"] == 0
    with pytest.raises(NotYourMove):
        match.frame(1, True)


def test_choices_are_the_legal_moves():
    match = Match(BOTS, "you", 1)
    assert [c["action"] for c in match.frame(0, True)["choices"]] == legal_actions(new_game(1))


def test_whole_games_can_be_played_on_either_side():
    for seed in range(5):
        seen, end = play_through(Match(BOTS, "you", seed), pick=seed)
        assert end["over"] and all(f["turn"] == 0 for f in seen)
        seen, end = play_through(Match(US, "ghost", seed), show=False, pick=seed)
        assert end["over"] and {f["turn"] for f in seen} == {1, 2, 3, 4, 5}


def test_a_person_can_play_just_some_officers():
    seen, _ = play_through(Match(["net", "you", "net", "you", "net"], "ghost", 3))
    assert {f["turn"] for f in seen} == {2, 4}


def test_police_players_are_never_shown_the_fugitive_even_if_they_ask():
    for seed in range(6):
        match = Match(["you", "net", "net", "net", "net"], "ghost", seed)
        seen, end = play_through(match, show=True, pick=seed)
        for frame in seen:
            assert frame["positions"][0] is None and frame["trail"] is None and frame["why"] is None
            assert frame["secret"]
        assert end["positions"][0] is not None
        assert match.frame(1, True)["positions"][0] is not None   # open to study afterwards


def test_moves_can_be_taken_back():
    match = Match(BOTS, "you", 2)
    start = match.frame(0, True)
    one, other = start["choices"][0], next(c for c in start["choices"]
                                          if c["station"] != start["choices"][0]["station"])
    match.move(0, one["action"])
    advance(match, 1)
    match.move(0, other["action"])
    assert match.frame(1, True)["positions"][0] == other["station"]


def test_wrong_moves_are_refused():
    match = Match(BOTS, "you", 2)
    with pytest.raises(ValueError):
        match.move(0, 1591 if 1591 not in legal_actions(new_game(2)) else 0)
    match.move(0, match.frame(0, True)["choices"][0]["action"])
    with pytest.raises(NotYourMove):
        match.move(1, 0)       # an officer's turn
    with pytest.raises(IndexError):
        match.move(50, 0)


def test_one_person_cannot_play_both_sides():
    with pytest.raises(ValueError, match="one side"):
        Match(["you"] + ["net"] * 4, "you", 1)


def test_the_coach_comments_on_the_last_move_of_either_side():
    match = Match(US, "ghost", 4)
    frame = advance(match, 0)
    assert frame["coach"] is None
    chosen = frame["choices"][-1]
    match.move(frame["index"], chosen["action"])
    coach = match.frame(frame["index"] + 1, True)["coach"]
    assert coach["player"] == frame["turn"]
    assert [o["station"] for o in coach["options"] if o["played"]] == [chosen["station"]]
    match = Match(BOTS, "you", 4)
    match.move(0, match.frame(0, True)["choices"][0]["action"])
    assert match.frame(1, True)["coach"]["player"] == 0


def test_hints_do_not_depend_on_where_the_fugitive_is():
    from engine import game_from
    police = (1, 50, 90, 150, 199)
    a, b = (Match(US, "ghost", 0, start=game_from(f, police, turn=1, possible={60, 100}))
            for f in (60, 100))
    assert a.hint(0) == b.hint(0) and a.hint(0)["options"]
    assert a.frame(0, True) == b.frame(0, True)


def test_playing_over_the_network(site):  # noqa: F811
    game = ask(site + "/api/games", {"police": BOTS, "fugitive": "you", "seed": 5})
    where = f"{site}/api/games/{game['id']}"
    frame = ask(where + "/frames/0?show=0")
    assert frame["yourTurn"] and frame["positions"][0] is not None   # it is your own piece
    assert ask(where + "/hints/0")["options"]
    assert ask(where + "/moves", {"index": 0, "action": frame["choices"][0]["action"]}) == {"index": 1}
    assert ask(where + "/frames/1?show=1")["positions"][0] == frame["choices"][0]["station"]
    assert status(where + "/moves", {"index": 1, "action": 0}) == 409
    assert status(where + "/moves", {"index": 0, "action": -5}) == 400
    assert status(where + "/moves", {"index": 0}) == 400
    assert status(where + "/hints/1") == 409
    assert status(site + "/api/simulate", {"police": US, "fugitive": "ghost", "games": 5}) == 400
