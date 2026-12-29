"""The viewer must show the real game, and must not leak what it says is hidden."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from engine import FUGITIVE_WINS, REVEAL_ROUNDS, game_from
from sim import simulate
from viewer.match import Match
from viewer.server import make_server

TEAM = ["net", "chaser", "blocker", "random", "net"]


def all_frames(match, show):
    frames = [match.frame(0, show)]
    while not frames[-1]["over"]:
        frames.append(match.frame(len(frames), show))
    return frames


def test_watched_game_is_the_same_as_the_simulated_one():
    result = simulate(12, TEAM, "ghost", seed=40)
    for i in range(12):
        end = all_frames(Match(TEAM, "ghost", 40 + i), True)[-1]
        assert (end["winner"] == "fugitive") == (result.winners[i] == FUGITIVE_WINS)
        assert end["round"] == result.rounds[i]


def test_one_player_moves_per_frame():
    frames = all_frames(Match(TEAM, "ghost", 1), True)
    for before, after in zip(frames, frames[1:]):
        moved = [p for p in range(6) if before["positions"][p] != after["positions"][p]]
        assert moved in ([], [after["move"]["player"]])
        if moved:
            assert after["move"]["from"] == before["positions"][moved[0]]
            assert after["move"]["to"] == after["positions"][moved[0]]


def test_earlier_frames_can_be_shown_again():
    match = Match(TEAM, "ghost", 2)
    first = [match.frame(i, True) for i in range(10)]
    assert [match.frame(i, True) for i in range(10)] == first


def test_frames_cannot_be_skipped():
    with pytest.raises(IndexError):
        Match(TEAM, "ghost", 2).frame(5, True)


def test_hidden_fugitive_is_absent_until_the_game_is_over():
    for seed in range(20):
        for frame in all_frames(Match(TEAM, "ghost", seed), False):
            if not frame["over"]:
                assert frame["positions"][0] is None
                assert frame["trail"] is None
                if frame["move"] and frame["move"]["player"] == 0:
                    assert frame["move"]["from"] is None and frame["move"]["to"] is None


def test_hidden_frames_do_not_depend_on_where_the_fugitive_is():
    police = (1, 50, 90, 150, 199)
    a, b = (Match(TEAM, "ghost", 0, start=game_from(f, police, possible={100, 128}))
            for f in (100, 128))
    assert a.frame(0, False) == b.frame(0, False)
    assert a.frame(0, True) != b.frame(0, True)


def test_reveals_are_public():
    for frame in all_frames(Match("net", "runner", 3), False):
        for number, entry in enumerate(frame["log"], start=1):
            assert (entry["seen"] is not None) == (number in REVEAL_ROUNDS)


def test_trail_is_every_stop_so_far():
    frames = all_frames(Match(TEAM, "ghost", 4), True)
    assert len(frames[-1]["trail"]) == frames[-1]["round"] + 1
    assert frames[-1]["trail"][-1] == frames[-1]["positions"][0]


# --- over the network ----------------------------------------------------

@pytest.fixture(scope="module")
def site():
    server = make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def ask(url, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request) as reply:
        return json.load(reply)


def status(url, body=None, headers=None):
    with pytest.raises(urllib.error.HTTPError) as problem:
        ask(url, body, headers)
    return problem.value.code


def test_page_and_its_files_are_served(site):
    for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"), ("/style.css", "text/css")):
        with urllib.request.urlopen(site + path) as reply:
            assert reply.headers["Content-Type"].startswith(kind) and reply.read()


def test_board_description(site):
    board = ask(site + "/api/board")
    assert len(board["stations"]) == 199 and len(board["links"]) == 467
    assert board["police"] == ["random", "chaser", "net", "blocker"]
    assert board["fugitive"] == ["random", "runner", "ghost"]


def test_playing_a_game_over_the_network(site):
    game = ask(site + "/api/games", {"police": TEAM, "fugitive": "ghost", "seed": 9})
    assert game["seed"] == 9
    hidden = ask(f"{site}/api/games/{game['id']}/frames/0?show=0")
    shown = ask(f"{site}/api/games/{game['id']}/frames/0?show=1")
    assert hidden["positions"][0] is None and shown["positions"][0] is not None


def test_a_seed_is_chosen_when_none_is_given(site):
    line_up = {"police": TEAM, "fugitive": "ghost"}
    assert ask(site + "/api/games", line_up)["seed"] != ask(site + "/api/games", line_up)["seed"]


def test_simulation_offers_games_to_watch(site):
    r = ask(site + "/api/simulate", {"police": ["net"] * 5, "fugitive": "ghost", "games": 1000})
    assert r["police"]["wins"] + r["fugitive"]["wins"] == r["games"] == 1000
    for side in ("police", "fugitive"):
        assert r[side]["low"] < r[side]["wins"] / 1000 < r[side]["high"]
        end = all_frames(Match(["net"] * 5, "ghost", r[side]["example"]), True)[-1]
        assert end["winner"] == side


def test_simulations_at_the_same_time_do_not_clash(site):
    body = {"police": ["net"] * 5, "fugitive": "ghost", "games": 3000, "seed": 1}
    results = []
    threads = [threading.Thread(target=lambda: results.append(ask(site + "/api/simulate", body)))
               for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(results) == 6 and all(r == results[0] for r in results)


@pytest.mark.parametrize("path, body, code", [
    ("/api/games", {"police": ["net"] * 4, "fugitive": "ghost"}, 400),
    ("/api/games", {"police": ["nonsense"] * 5, "fugitive": "ghost"}, 400),
    ("/api/games", {"police": ["net"] * 5}, 400),
    ("/api/games", {"police": ["net"] * 5, "fugitive": "ghost", "seed": -1}, 400),
    ("/api/simulate", {"police": ["net"] * 5, "fugitive": "ghost", "games": 0}, 400),
    ("/api/simulate", {"police": ["net"] * 5, "fugitive": "ghost", "games": 10**9}, 400),
    ("/api/games/999999/frames/0", None, 404),
    ("/../plan.md", None, 404),
])
def test_bad_requests_are_refused(site, path, body, code):
    assert status(site + path, body) == code


def test_other_websites_cannot_use_the_server(site):
    assert status(site + "/api/board", headers={"Host": "evil.example"}) == 403
    body = {"police": TEAM, "fugitive": "ghost"}
    assert status(site + "/api/games", body, {"Content-Type": "text/plain"}) == 415


def test_a_second_viewer_cannot_share_the_port(site):
    with pytest.raises(OSError):
        make_server(int(site.rsplit(":", 1)[1])).server_close()
