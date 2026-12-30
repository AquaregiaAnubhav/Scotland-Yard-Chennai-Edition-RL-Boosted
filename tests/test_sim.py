"""Batch games: repeatable, faithful to single games, and correctly summarised."""
import json

import numpy as np
import pytest

from bots import choose
from engine import FUGITIVE, FUGITIVE_WINS, ONGOING, POLICE_WIN, new_game, play
from engine.rng import seeded
from sim import ENDINGS, Cancelled, margin, simulate, tournament
from sim.__main__ import main

MIXED = ["net", "chaser", "blocker", "random", "net"]


def replay(seed, police, fugitive):
    """The slow, checked way to play the batch's game number `seed`."""
    game, rng = new_game(seed), seeded(seed, stream=1)
    while game.winner == ONGOING:
        bot = fugitive if game.turn == FUGITIVE else police[game.turn - 1]
        game = play(game, choose(game, bot, rng))
    return game


def test_batch_games_match_the_same_games_played_one_step_at_a_time():
    result = simulate(60, police=MIXED, fugitive="ghost", seed=100)
    seen = set()
    for i in range(60):
        game = replay(100 + i, MIXED, "ghost")
        assert (result.winners[i], result.rounds[i]) == (game.winner, game.round)
        if game.winner == POLICE_WIN:
            caught = game.positions[0] in game.positions[1:]
            ending = "captured" if caught else "trapped"
        else:
            ending = "survived" if game.round == 24 else "police stuck"
        assert ENDINGS[result.ending_codes[i]] == ending
        seen.add(ending)
    assert {"captured", "trapped", "survived"} <= seen


def test_results_do_not_depend_on_how_many_cores_are_used():
    one = simulate(400, "net", "runner", seed=5, threads=1)
    four = simulate(400, "net", "runner", seed=5, threads=4)
    assert np.array_equal(one.winners, four.winners)
    assert np.array_equal(one.rounds, four.rounds)


def test_different_seeds_give_different_games():
    a, b = (simulate(400, "net", "runner", seed=s) for s in (0, 1000))
    assert not np.array_equal(a.rounds, b.rounds)


def test_one_name_means_the_whole_team():
    a = simulate(200, "net", "runner")
    b = simulate(200, ["net"] * 5, "runner")
    assert np.array_equal(a.rounds, b.rounds)


def test_every_game_is_counted_once():
    r = simulate(1000, "net", "random")
    assert r.police_wins + r.fugitive_wins == 1000
    assert sum(r.endings.values()) == 1000
    assert r.police_wins == r.endings["captured"] + r.endings["trapped"]
    assert set(np.unique(r.winners)) <= {FUGITIVE_WINS, POLICE_WIN}
    assert 1 <= r.average_capture_round <= 24


@pytest.mark.parametrize("bot", ["chaser", "net", "blocker"])
def test_thinking_police_beat_random_police(bot):
    assert simulate(1000, bot, "runner").police_wins > simulate(1000, "random", "runner").police_wins + 200


@pytest.mark.parametrize("bot", ["runner", "ghost"])
def test_thinking_fugitives_beat_a_random_fugitive(bot):
    assert simulate(1000, "net", bot).fugitive_wins > simulate(1000, "net", "random").fugitive_wins + 50


def test_margin_of_error():
    low, high = margin(500, 1000)
    assert (round(low, 3), round(high, 3)) == (0.469, 0.531)
    assert margin(0, 100)[0] == 0 and 0.03 < margin(0, 100)[1] < 0.04


@pytest.mark.parametrize("police", [["net"] * 4, "nonsense", ["net"] * 4 + ["runner"]])
def test_bad_line_ups_are_refused(police):
    with pytest.raises(ValueError):
        simulate(10, police, "runner")


def test_command_line(capsys):
    main(["--games", "100", "--police", ",".join(MIXED), "--fugitive", "ghost"])
    out = capsys.readouterr().out
    assert "Police won" in out and "Fugitive won" in out and "100 games" in out


def test_progress_reaches_the_end_and_changes_nothing():
    seen = []
    watched = simulate(5000, "net", "ghost", seed=3, on_progress=lambda done: seen.append(done) or True)
    plain = simulate(5000, "net", "ghost", seed=3)
    assert seen == sorted(seen) and seen[-1] == 5000 and len(seen) > 1
    assert np.array_equal(watched.winners, plain.winners)
    assert np.array_equal(watched.rounds, plain.rounds)


def test_a_run_can_be_cancelled():
    with pytest.raises(Cancelled):
        simulate(10**6, "net", "ghost", on_progress=lambda done: False)


def test_tournament_is_saved_and_can_be_resumed(tmp_path):
    path, played = tmp_path / "t.json", []
    games = lambda police, fugitive: 50
    pairs = dict(police=["net", "blocker"], fugitives=["runner", "ghost"])
    tournament.run(path, games=games, on_pair=lambda p, f, _: played.append((p, f)), **pairs)
    assert len(played) == 4
    saved = tournament.load(path)
    expected = simulate(50, "net", "ghost", tournament.SEED).police_wins
    assert saved["net"]["ghost"] == {"games": 50, "police": expected}
    tournament.run(path, games=games, on_pair=lambda p, f, _: played.append((p, f)), **pairs)
    assert len(played) == 4                                   # nothing was played again


def test_missing_pairings_can_be_added_to_older_results(tmp_path):
    path = tmp_path / "t.json"
    old = {"games": 7, "police": 3}
    path.write_text(json.dumps({"code": "old", "results": {"net": {"ghost": old}}}))
    results = tournament.run(path, police=["net"], fugitives=["ghost", "runner"],
                             games=lambda p, f: 50, keep_older=True)
    assert results["net"]["ghost"] == old and results["net"]["runner"]["games"] == 50


def test_tournament_forgets_results_from_older_code(tmp_path):
    path = tmp_path / "t.json"
    path.write_text('{"code": "old", "results": {"net": {"ghost": {"games": 1, "police": 1}}}}')
    assert tournament.load(path, current_only=True) == {}


def test_toughest_police_are_judged_by_their_worst_match_up():
    results = {"a": {"x": {"games": 100, "police": 95}, "y": {"games": 100, "police": 40}},
               "b": {"x": {"games": 100, "police": 80}, "y": {"games": 100, "police": 60}}}
    assert tournament.toughest(results) == ("b", "y")


def test_command_line_table_covers_every_pairing(capsys):
    main(["--games", "20", "--table"])
    out = capsys.readouterr().out
    for name in ("random", "chaser", "net", "blocker", "runner", "ghost"):
        assert name in out
